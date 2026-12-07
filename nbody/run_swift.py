"""Fill nbody/params_template.yml for one resolution, build the output selection, and run SWIFT.

Usage: .venv/bin/python nbody/run_swift.py --res recal --t-end-gyr 5 --dt-snap-myr 25 [--adiabatic] [--threads 8]
  --adiabatic : hydro + self-gravity only (no cooling/SF/feedback); this is the equilibrium test of the ICs.
"""
import argparse, json, pathlib, subprocess, sys, re

ROOT = pathlib.Path(__file__).resolve().parents[1]
NB = ROOT / "nbody"
SWIFT = NB / "codes" / "swiftsim" / "swift"
TU_GYR = 3.08567758e16 / 3.15576e16          # internal time unit (kpc / (km/s)) in Gyr = 0.97779

RECAL = dict(nH0=0.25, n_n=0.4343)            # Schaye+2015 Table 3 (Recal): 0.25 cm^-3, 1/ln10
REF = dict(nH0=0.67, n_n=0.8686)              # Schaye+2015 Table 3 (Ref): 0.67 cm^-3, 2/ln10

# fields kept in snapshots (everything else off); positions/velocities/masses for all, plus gas thermodynamics
KEEP = {"Coordinates", "Velocities", "Masses", "ParticleIDs", "Densities", "Temperatures", "SmoothingLengths",
        "BirthTimes", "MetalMassFractions", "StarFormationRates", "InitialMasses", "BirthDensities",
        "InternalEnergies"}
LOSSY = {"Velocities": "FMantissa9", "Densities": "FMantissa9", "Temperatures": "FMantissa9",
         "SmoothingLengths": "FMantissa9", "MetalMassFractions": "FMantissa9", "StarFormationRates": "FMantissa9",
         "InternalEnergies": "FMantissa9", "BirthDensities": "FMantissa9"}


def apply_no_conduction(t):
    """Diagnostic only. Switch off SPHENIX artificial conduction (Borrow+22) in a filled parameter file by setting
    SPH:diffusion_alpha = diffusion_alpha_max = diffusion_beta = 0 (names from SWIFT
    src/hydro/SPHENIX/hydro_parameters.h). With alpha_min = 0 (SWIFT default), the diffusion alpha then stays 0."""
    assert t.count("\nSPH:\n") == 1 and "diffusion_" not in t
    return t.replace("\nSPH:\n", "\nSPH:\n  diffusion_alpha:     0.  # diagnostic: conduction off (--no-conduction)\n"
                     "  diffusion_alpha_max: 0.\n  diffusion_beta:      0.\n", 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="recal")
    ap.add_argument("--t-end-gyr", type=float, default=5.0)
    ap.add_argument("--dt-snap-myr", type=float, default=25.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--adiabatic", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-conduction", action="store_true",
                    help="Diagnostic only: switch off SPHENIX artificial conduction (Borrow+22; parameters from SWIFT src/hydro/SPHENIX/hydro_parameters.h) by setting "
                         "diffusion_alpha = alpha_max = beta = 0; isolates its effect in the IC equilibrium test")
    ap.add_argument("--name", default=None, help="run dir under nbody/run (default: --res)")
    a = ap.parse_args()
    if a.no_conduction and not a.adiabatic:
        ap.error("--no-conduction is a diagnostic of the adiabatic IC test only")
    rdir = NB / "run" / (a.name or a.res)
    meta = json.loads((rdir / "ics_metadata.json").read_text())
    name = ("adiabatic" if a.adiabatic else "full") + a.tag
    wdir = rdir / name
    (wdir / "snaps").mkdir(parents=True, exist_ok=True)
    sub = RECAL if a.res == "recal" else REF
    t = (NB / "params_template.yml").read_text()
    fill = dict(eps=meta["eps_kpc"], t_end=f"{a.t_end_gyr / TU_GYR:.6f}", dt_snap=f"{a.dt_snap_myr / 1e3 / TU_GYR:.6f}",
                snapdir="snaps", select="select_output.yml", ics=str(rdir / "ics.hdf5"),
                tables=str(NB / "tables"), **sub)
    for k, v in fill.items():
        t = t.replace("{" + k + "}", str(v))
    assert "{" not in re.sub(r"#.*", "", t), "unfilled placeholder"
    if a.no_conduction:
        t = apply_no_conduction(t)
    (wdir / "params.yml").write_text(t)
    flags = ["--self-gravity", "--hydro", "--limiter", "--sync"]
    if a.adiabatic:
        flags += ["--temperature"]          # EAGLE tracers need T; no cooling, SF or feedback
    else:
        flags += ["--cooling", "--star-formation", "--stars", "--feedback"]
    # full list of output fields, then keep only KEEP
    subprocess.run([str(SWIFT), "-o", "output_all.yml", *flags, "params.yml"], cwd=wdir, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    lines = []
    for ln in (wdir / "output_all.yml").read_text().splitlines():
        m = re.match(r"^(\s+)(\w+?)_(Gas|DM|Stars|BH|Sink|DMBackground|Neutrino)\s*:\s*(\S+)", ln)
        if m:
            field = m.group(2)
            val = (LOSSY.get(field, "on") if field in KEEP else "off")
            lines.append(f"{m.group(1)}{field}_{m.group(3)}: {val}")
        else:
            lines.append(ln)
    (wdir / "select_output.yml").write_text("\n".join(lines) + "\n")
    cmd = [str(SWIFT), f"--threads={a.threads}", *flags, "params.yml"]
    (wdir / "command.txt").write_text(" ".join(cmd) + "\n")
    print("running in", wdir, "\n", " ".join(cmd), flush=True)
    with open(wdir / "swift.log", "w") as log:
        r = subprocess.run(cmd, cwd=wdir, stdout=log, stderr=subprocess.STDOUT)
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
