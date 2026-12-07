"""Equilibrium test of the initial conditions: adiabatic run (self-gravity + SPH, no cooling/SF/feedback).

If the ICs are in equilibrium (Eddington DF for the DM, hydrostatic gas), the spherically averaged
profiles should stay put. Criterion (stated before looking at the result): for 4 eps < r < R200, the enclosed
DM and gas mass change by < 5%, and the gas temperature profile by < 10%, over the run.
Also reports the drift of the DM Lagrangian radii (10, 50, 90% of M(<R200)).
Writes outputs/nbody/equilibrium_<res>[_<sub>].md and fig_n0_equilibrium_<res>[_<sub>].pdf/.png (MNRAS style).
Figure: thin lines are every snapshot, the thick line the last one; grey band = the ±5% criterion.
"""
import sys, json, pathlib
import numpy as np
import h5py
import matplotlib.pyplot as plt
import mnras_style as S          # MNRAS conventions (sets rcParams)

ROOT = pathlib.Path(__file__).resolve().parents[1]
TU_GYR = 3.08567758e16 / 3.15576e16
C_DM, C_GAS = S.BLUE, S.GREEN


def prof(fn, rb):
    with h5py.File(fn, "r") as f:
        box = np.asarray(f["Header"].attrs["BoxSize"]).ravel()[0]
        t = float(np.ravel(f["Header"].attrs["Time"])[0]) * TU_GYR
        xd = f["PartType1/Coordinates"][:] - box / 2; md = f["PartType1/Masses"][:] * 1e10
        xg = f["PartType0/Coordinates"][:] - box / 2; mg = f["PartType0/Masses"][:] * 1e10
        Tg = f["PartType0/Temperatures"][:]
    c = np.average(xd[np.linalg.norm(xd, axis=1) < 50], axis=0, weights=md[np.linalg.norm(xd, axis=1) < 50])
    rd, rg = np.linalg.norm(xd - c, axis=1), np.linalg.norm(xg - c, axis=1)
    Md = np.array([md[rd < r].sum() for r in rb]); Mg = np.array([mg[rg < r].sum() for r in rb])
    T = np.array([np.average(Tg[(rg > a) & (rg < b)], weights=mg[(rg > a) & (rg < b)]) if ((rg > a) & (rg < b)).sum() > 20 else np.nan
                  for a, b in zip(rb[:-1], rb[1:])])
    return t, Md, Mg, T, rd, md


def main(res="ref", sub="adiabatic"):
    meta = json.loads((ROOT / "nbody" / "run" / res / "ics_metadata.json").read_text())
    snaps = sorted((ROOT / "nbody" / "run" / res / sub / "snaps").glob("snap_*.hdf5"))
    eps, R200 = meta["eps_kpc"], meta["R200c"]
    rb = np.logspace(np.log10(4 * eps), np.log10(R200), 25)
    P = [prof(s, rb) for s in snaps]
    t0, Md0, Mg0, T0, rd0, md0 = P[0]
    fig, axs = plt.subplots(1, 3, figsize=(S.DOUBLE, 0.36 * S.DOUBLE))
    md = ["# IC equilibrium test: adiabatic run (" + res + ")\n",
          "SWIFT self-gravity + SPHENIX, with no cooling, star formation or feedback. Criterion (fixed in advance): "
          "|ΔM_DM|, |ΔM_gas| < 5% and |ΔT| < 10% for 4ε < r < R200.\n",
          "| t [Gyr] | max abs ΔM_DM/M | max abs ΔM_gas/M | max abs ΔT/T | DM r10, r50, r90 [kpc] | pass |", "|---|---|---|---|---|---|"]
    ok_all = True
    shades = plt.cm.Greys(np.linspace(0.35, 1, len(P)))
    show = set(np.unique(np.linspace(0, len(P) - 1, 5).round().astype(int)))   # T legend: 5 epochs
    for i, ((t, Md, Mg, T, rd, mdm), sh) in enumerate(zip(P, shades)):
        dM, dG = np.max(np.abs(Md / Md0 - 1)), np.max(np.abs(Mg / Mg0 - 1))
        dT = np.nanmax(np.abs(T / T0 - 1))
        o = np.argsort(rd); cm = np.cumsum(mdm[o]); Mtot = mdm[rd < R200].sum()
        lag = [np.interp(q * Mtot, cm, rd[o]) for q in (0.1, 0.5, 0.9)]
        ok = dM < 0.05 and dG < 0.05 and dT < 0.10
        ok_all &= ok
        md.append(f"| {t:.2f} | {dM:.3f} | {dG:.3f} | {dT:.3f} | {lag[0]:.1f}, {lag[1]:.1f}, {lag[2]:.1f} | {'yes' if ok else '**no**'} |")
        last = i == len(P) - 1
        axs[0].plot(rb, Md / Md0 - 1, color=C_DM, alpha=1 if last else 0.25, lw=1.2 if last else 0.5)
        axs[1].plot(rb, Mg / Mg0 - 1, color=C_GAS, alpha=1 if last else 0.25, lw=1.2 if last else 0.5)
        if i in show:
            axs[2].plot(np.sqrt(rb[1:] * rb[:-1]), T, color=sh, lw=1.0, label=rf"$t={t:.1f}$ Gyr")
    for ax, lab in zip(axs[:2], [r"$\Delta M_\mathrm{DM}(<r)/M_\mathrm{DM}(<r)$", r"$\Delta M_\mathrm{gas}(<r)/M_\mathrm{gas}(<r)$"]):
        ax.axhspan(-0.05, 0.05, color="0.9", zorder=0, lw=0, label=r"$\pm5$ per cent criterion")
        ax.axhline(0, color="k", lw=0.4); ax.set_xscale("log"); ax.set_xlabel(r"$r$ [kpc]"); ax.set_ylabel(lab)
        ax.set_ylim(-0.15, 0.15); ax.set_xlim(rb[0], rb[-1])
    axs[0].legend(loc="lower right")
    axs[2].set_xscale("log"); axs[2].set_yscale("log"); axs[2].set_xlabel(r"$r$ [kpc]")
    axs[2].set_ylabel(r"mass-weighted gas $T$ [K]"); axs[2].set_xlim(rb[0], rb[-1]); axs[2].legend(loc="lower left", fontsize=6)
    S.panel_labels(axs)
    fig.tight_layout(w_pad=1.0)
    out = ROOT / "outputs" / "nbody"; out.mkdir(parents=True, exist_ok=True)
    S.save(fig, out, f"fig_n0_equilibrium_{res}{'' if sub == 'adiabatic' else '_' + sub}")
    md.append(f"\n**Overall: {'PASS' if ok_all else 'FAIL'}**")
    (out / f"equilibrium_{res}{'' if sub == 'adiabatic' else '_' + sub}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ref", sys.argv[2] if len(sys.argv) > 2 else "adiabatic")
