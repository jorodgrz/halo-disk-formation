"""Controlled experiment: which disc properties are robust to the numerics?

Runs (all isolated M200c = 1.1e12 halo, EAGLE physics):
  ref, ref_s2, ref_s3  EAGLE Ref (Schaye+15 Table 2), IC seeds 1, 2, 3 -> stochastic (run-to-run) scatter
  ref_dm4              Ref, seed 1, DM supersampled x4 (COLIBRE choice; Schaye+26). Spurious collisional heating
                       is set by the DM particle mass (Ludlow+21) -> tests its effect
  recal                EAGLE Recal (Table 2 resolution, Table 3 subgrid), seed 1 -> 'weak convergence' (S15 Sec. 2.2):
                       resolution and recalibrated subgrid parameters change together, by design

Rules (fixed in advance, before the new runs were analysed, 2026-12-05):
  - Each quantity is measured identically in every run (nbody/analyze.py) on a common time grid,
    t = 9.0, 9.1, ..., 10.0 Gyr (11 points; matched to the nearest snapshot within 12.5 Myr). The value of a run
    is the mean over that grid (V_c: over the snapshots that have V_c in the last 1 Gyr).
  - Stochastic scatter sigma_seed = sample standard deviation (ddof = 1) of the 3 Ref seeds. With N = 3 its own
    fractional uncertainty is ~50 per cent (1/sqrt(2(N-1))); stated, not hidden.
  - A variant's difference from the seed mean, D = x_var - mean_seed, is compared with
    sigma_D = sigma_seed sqrt(1 + 1/3) (variant single realization, seed mean of 3).
    |D| <= 2 sigma_D: 'consistent'; otherwise 'differs'. Recal has one realization; its stochastic scatter is
    assumed equal to Ref's (an assumption, stated in the report).
  - Classification: robust = consistent for both ref_dm4 and recal; 'heating-sensitive' if ref_dm4 differs;
    'resolution-dependent' if recal differs; 'unresolved' if the value is below the force softening in that run
    (scale heights h < eps), which overrides the others.
Outputs: outputs/nbody/robustness.md, fig_n6_robustness.pdf/.png.
"""
import sys, json, pathlib, argparse
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "nbody"))
import make_nbody_figures as NF
import mnras_style as S
import matplotlib.pyplot as plt

SEEDS = ("ref", "ref_s2", "ref_s3")
VARIANTS = ("ref_dm4", "recal")
LABEL = {"ref": "Ref, seed 1", "ref_s2": "Ref, seed 2", "ref_s3": "Ref, seed 3",
         "ref_dm4": r"Ref, DM $\times4$", "recal": "Recal"}
GRID_T = np.round(np.arange(9.0, 10.0001, 0.1), 3)
T_TOL = 0.0125            # Gyr
K_SIGMA = 2.0
from analyze import R0, VC_R          # same R0 (BHG16) and V_c radii as the measurements
MD_LABEL = {"M_star": "M★ [10¹⁰ M☉]", "SFR_gas": "SFR [M☉ yr⁻¹]", "M_cold_R200": "M_cold(<R200c) [10¹⁰ M☉]",
            "M_hot_R200": "M_hot(<R200c) [10¹⁰ M☉]", "Vc_R0": "V_c(R0) [km s⁻¹]", "Rd_star": "R_d, stars [kpc]",
            "r_half_star": "r_1/2, stars [kpc]", "h_thin": "h_thin at R0 [pc]", "h_thick": "h_thick at R0 [pc]",
            "sigz_R0": "σ_z, stars at R0 [km s⁻¹]"}
# key, label, scale to display units, unit, is a scale height (compare with eps)
METRICS = [("M_star", r"$M_\star$", 1e-10, r"$10^{10}$ M$_\odot$", False),
           ("SFR_gas", "SFR", 1.0, r"M$_\odot$ yr$^{-1}$", False),
           ("M_cold_R200", r"$M_\mathrm{cold}(<R_{200c})$", 1e-10, r"$10^{10}$ M$_\odot$", False),
           ("M_hot_R200", r"$M_\mathrm{hot}(<R_{200c})$", 1e-10, r"$10^{10}$ M$_\odot$", False),
           ("Vc_R0", r"$V_\mathrm{c}(R_0)$", 1.0, r"km s$^{-1}$", False),
           ("Rd_star", r"$R_\mathrm{d}$", 1.0, "kpc", False),
           ("r_half_star", r"$r_{1/2}$", 1.0, "kpc", False),
           ("h_thin", r"$h_\mathrm{thin}$", 1e3, "pc", True),
           ("h_thick", r"$h_\mathrm{thick}$", 1e3, "pc", True),
           ("sigz_R0", r"$\sigma_z(R_0)$", 1.0, r"km s$^{-1}$", False)]


def run_value(R, key):
    """Mean and standard deviation of a quantity over the common last-Gyr grid (see the module rules)."""
    t = NF.series(R, "t")
    if key == "Vc_R0":
        v = np.array([float(np.interp(R0, VC_R, r["Vc"])) for r in R["rows"] if "Vc" in r and float(r["t"]) > 9.0 - T_TOL])
        return (np.mean(v), np.std(v), len(v)) if len(v) else (np.nan, np.nan, 0)
    v = NF.series(R, key)
    if key in NF.FIT_BOUNDS:
        v = NF.fit_ok(v, key)
    idx = [int(np.argmin(np.abs(t - g))) for g in GRID_T if np.min(np.abs(t - g)) <= T_TOL]
    w = v[idx]; w = w[np.isfinite(w)]
    return (np.mean(w), np.std(w), len(w)) if len(w) else (np.nan, np.nan, 0)


def seed_stats(x):
    """Mean and sample standard deviation (ddof = 1) of the seed values; nan if fewer than 2."""
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if len(x) < 2:
        return np.nan, np.nan, len(x)
    return float(np.mean(x)), float(np.std(x, ddof=1)), len(x)


def compare(x_var, mean_seed, sig_seed, n_seed, k=K_SIGMA):
    """Difference of one variant realization from the seed mean, in units of its expected stochastic scatter."""
    if not (np.isfinite(x_var) and np.isfinite(mean_seed) and np.isfinite(sig_seed)) or sig_seed <= 0:
        return np.nan, np.nan, "n/a"
    sd = sig_seed * np.sqrt(1 + 1 / n_seed)
    z = (x_var - mean_seed) / sd
    return x_var - mean_seed, z, ("consistent" if abs(z) <= k else "differs")


def classify(dm4, recal, unresolved):
    """Combine the two comparisons (strings from compare) into one label; see the module rules."""
    if unresolved:
        return "unresolved"
    if "n/a" in (dm4, recal):
        return "pending"
    tags = [t for t, c in (("heating-sensitive", dm4), ("resolution-dependent", recal)) if c == "differs"]
    return "robust" if not tags else " + ".join(tags)


def main():
    ap = argparse.ArgumentParser(); ap.parse_args()
    runs = {n: NF.load_run(n) for n in SEEDS + VARIANTS}
    eps = {n: R["meta"]["eps_kpc"] for n, R in runs.items() if R}
    have = {n: R is not None and abs(float(NF.series(R, "t")[-1]) - 10.0) < T_TOL for n, R in runs.items()}
    vals = {}
    for key, *_ in METRICS:
        vals[key] = {n: (run_value(runs[n], key) if have[n] else (np.nan, np.nan, 0)) for n in runs}

    md = ["# Robustness of the disc properties (generated by nbody/robustness.py; do not edit)\n",
          NF.CAPTION_NOTE + "\n",
          "Runs: " + ", ".join(f"`{n}` ({LABEL[n].replace('$', '').replace(chr(92) + 'times', 'x')}): "
                               f"{'complete' if have[n] else 'missing or incomplete'}" for n in runs) + ".\n",
          f"Each value is the mean over t = 9.0-10.0 Gyr on a 0.1-Gyr grid (11 snapshots; V_c from the snapshots that "
          f"carry it). σ_seed is the sample standard deviation (ddof = 1) of the three Ref seeds. A variant is "
          f"'consistent' if |x − mean_seed| ≤ {K_SIGMA:.0f} σ_seed √(1 + 1/3). With 3 seeds, σ_seed is itself uncertain "
          f"by ~50 per cent. Recal is one realization; its stochastic scatter is assumed equal to Ref's. "
          f"Going from Ref to Recal is EAGLE 'weak convergence': resolution and subgrid parameters change together (S15 Tables 2 and 3). "
          f"Scale heights below the softening ε (Ref {eps.get('ref', 0.7)} kpc, Recal 0.35 kpc) are 'unresolved'.\n",
          "| Quantity | Ref seeds (1, 2, 3) | mean ± σ_seed | Ref DM×4 (z) | Recal (z) | Class |", "|---|---|---|---|---|---|"]
    summary = {}
    for key, lab, sc, unit, is_h in METRICS:
        v = vals[key]
        xs = [v[n][0] for n in SEEDS]
        m, s, ns = seed_stats(xs)
        dm = compare(v["ref_dm4"][0], m, s, max(ns, 1)); rc = compare(v["recal"][0], m, s, max(ns, 1))
        unres = is_h and any(np.isfinite(v[n][0]) and v[n][0] < eps[n] for n in runs if runs[n] and have[n])
        cls = classify(dm[2], rc[2], unres)
        summary[key] = dict(seeds=xs, mean=m, sigma=s, dm4=v["ref_dm4"][0], recal=v["recal"][0],
                            z_dm4=dm[1], z_recal=rc[1], cls=cls)
        f = lambda x: "n/a" if not np.isfinite(x) else f"{x * sc:.3g}"
        fz = lambda c: "n/a" if not np.isfinite(c[1]) else f"{c[1]:+.1f}"
        md.append(f"| {MD_LABEL[key]} | {', '.join(f(x) for x in xs)} | "
                  f"{f(m)} ± {f(s)} | {f(v['ref_dm4'][0])} ({fz(dm)}) | {f(v['recal'][0])} ({fz(rc)}) | {cls} |")
    md += ["", "z = (x − mean_seed) / (σ_seed √(4/3)).",
           "Interpretation guide: 'robust' quantities can be compared with observations using σ_seed as the "
           "(numerical) uncertainty; 'heating-sensitive' ones are biased by spurious energy transfer from DM to stars at the EAGLE "
           "particle-mass ratio (Ludlow+21); 'resolution-dependent' ones change between Ref and Recal by more than the "
           "stochastic scatter; 'unresolved' ones are below the force softening and must not be interpreted."]
    out = NF.OUT
    (out / "robustness.md").write_text("\n".join(md) + "\n")
    (ROOT / "nbody" / "run" / "robustness_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("\n".join(md))
    figure(runs, have, vals, summary, out)


def figure(runs, have, vals, summary, out):
    """(a) each quantity relative to the seed mean, with the 2-sigma stochastic band; (b) R_d(t) for every run."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(S.DOUBLE, 0.42 * S.DOUBLE), gridspec_kw=dict(width_ratios=[1.25, 1]))
    sty = {"ref": (S.BLACK, "o"), "ref_s2": (S.GREY, "o"), "ref_s3": (S.GREY, "D"),
           "ref_dm4": (S.VERMILION, "s"), "recal": (S.BLUE, "^")}
    ls = {"ref": "-", "ref_s2": "-", "ref_s3": "-.", "ref_dm4": "--", "recal": ":"}
    y = np.arange(len(METRICS))[::-1]
    for yi, (key, lab, *_ ) in zip(y, METRICS):
        sm = summary[key]
        if np.isfinite(sm["mean"]) and sm["mean"] != 0:
            band = K_SIGMA * sm["sigma"] * np.sqrt(4 / 3) / abs(sm["mean"])
            a.fill_betweenx([yi - 0.35, yi + 0.35], 1 - band, 1 + band, color="0.88", lw=0)
            for k, n in enumerate(runs):
                x = vals[key][n][0]
                if have[n] and np.isfinite(x):
                    c, mk = sty[n]
                    a.plot(x / sm["mean"], yi + (k - 2) * 0.12, mk, color=c, mfc="none" if n == "ref_s3" else c, ms=3.5,
                           label=LABEL[n] if yi == y[0] else None)
    a.axvline(1, color="k", lw=0.5)
    a.set_yticks(y); a.set_yticklabels([m[1] for m in METRICS]); a.tick_params(axis="y", which="minor", left=False, right=False)
    a.set_xlabel(r"value / mean of Ref seeds"); a.set_ylim(-0.7, len(METRICS) - 0.3)
    a.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=6)
    for n, R in runs.items():
        if not (R and have[n]):
            continue
        t, rd = NF.series(R, "t"), NF.series(R, "Rd_star")
        b.plot(t, NF.running_median(t, rd), ls[n], color=sty[n][0], lw=1.0, label=LABEL[n])
    b.set_xlabel(r"$t$ [Gyr]"); b.set_ylabel(r"$R_\mathrm{d}$ (stars) [kpc]"); b.set_xlim(0, 10); b.set_ylim(0, None)
    b.legend(loc="lower right", fontsize=6)
    S.panel_labels([a, b], x=0.03, y=0.97)
    fig.tight_layout()
    S.save(fig, out, "fig_n6_robustness")
    cap = (f"**fig_n6_robustness.** Controlled numerical experiment. {NF.CAPTION_NOTE} (a) Each quantity, averaged over "
           f"t = 9-10 Gyr, divided by the mean of the three Ref seeds. Grey band: ±{K_SIGMA:.0f}σ expected stochastic "
           f"scatter of a single run, σ_seed √(4/3), with σ_seed from three seeds (itself uncertain by ~50 per cent). "
           "Black/grey: Ref seeds 1-3. Vermilion squares: DM supersampled ×4 (COLIBRE; tests spurious collisional "
           "heating, Ludlow et al. 2021). Blue triangles: Recal (EAGLE weak convergence). (b) Stellar disc scale "
           f"length versus time, running median over {NF.RUN_MED_GYR} Gyr; line styles as in the legend. Classification: outputs/nbody/robustness.md.")
    capf = out / "figure_captions.md"
    txt = capf.read_text() if capf.exists() else ""
    txt = txt.split("\n**fig_n6_robustness.**")[0].rstrip("\n") + "\n\n" + cap + "\n"
    capf.write_text(txt)


if __name__ == "__main__":
    main()
