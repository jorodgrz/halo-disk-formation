"""Publication figures (MNRAS style, nbody/mnras_style.py) for the isolated-halo N-body + SPH run, plus
outputs/nbody/validation_nbody.md and outputs/nbody/figure_captions.md.

fig_n1  baryon budget (with a mass-conservation check) and star-formation history
fig_n2  rotation curves from direct force summation, at four times
fig_n3  stellar and cold-gas surface-density profiles; disk scale length and half-mass radius vs time
fig_n4  stellar vertical scale heights at R0 vs time; age-velocity-dispersion relation at the final time
fig_n5  face-on / edge-on projected baryonic surface density at five times

Conventions. t is the time since the hot halo starts to cool. The run is an isolated halo, not cosmological, so
it has no redshift and none is shown. The figures carry no titles; the captions are written to figure_captions.md.
Seeds. Time series show the three Ref IC-seed realizations (SEED_RUNS): the bold line is the mean
of the seeds and the shaded band their full range (min-max). Per-snapshot values of every seed are drawn thin/faint;
bold lines of noisy quantities are running medians over RUN_MED_GYR (display smoothing, stated in the captions).
Profiles (fig_n3a) and images (fig_n5) show one realization (seed 1). Validation values are the seed mean ±
sigma_seed (sample std, ddof = 1) of the per-seed means over t = 9-10 Gyr, the same window and grid as
nbody/robustness.py; sigma_seed is the stochastic scatter of one realization (an isolated halo samples no cosmic
variance). sigma_z uses bootstrap 16-84 per cent intervals per seed.

Usage: .venv/bin/python nbody/make_nbody_figures.py [--seeds ref ref_s2 ref_s3]
"""
import sys, json, pathlib, argparse, warnings
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "nbody"))
import mnras_style as S
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from nbcore import fits as F
from nbcore.fits import moster13_mstar

OUT = ROOT / "outputs" / "nbody"; OUT.mkdir(parents=True, exist_ok=True)
RUN_MED_GYR = 0.25                    # running-median window for time series (display smoothing)
R0 = 8.2                              # kpc, Bland-Hawthorn & Gerhard 2016
MW = dict(theta0=(238.0, 15.0), Rd=(2.6, 0.5), mstar=(5e10, 1e10), h_thin=(300.0, 50.0), h_thick=(900.0, 180.0),
          sigz_thin=(25.0, 5.0), sigz_thick=(50.0, 5.0))          # BHG16 (literature/claims.json bhg16_*)
KRAVTSOV = (0.015, 0.20)              # r_1/2 / R200c and scatter in dex (Kravtsov 2013 Sec. IV.1)
FIT_BOUNDS = dict(h_thin=(0.02, 1.0), h_thick=(0.1, 5.0))   # kpc, bounds of nbcore.fits.two_exponential_fit
GRID = F.RadialGrid(0.05, 40.0, 120)  # the radial grid used by nbody/analyze.py
SEED_RUNS = ("ref", "ref_s2", "ref_s3")   # Ref IC seeds 1-3
SEED_MK = ("o", "s", "D")              # marker per seed (seed 3 open), as in fig_n6
CAPTION_NOTE = ("SWIFT N-body + SPH (SPHENIX) run with EAGLE subgrid physics (Schaye et al. 2015) of an isolated "
                "M200c = 1.1 × 10¹² M☉ halo (not a cosmological simulation; no accretion, mergers or AGN). "
                "t is the time since the hot gas halo starts to cool; the run has no redshift.")


def load_run(res, run="full"):
    red = ROOT / "nbody" / "run" / res / run / "reduced"
    files = sorted(red.glob("q_*.npz"))
    if not files:
        return None
    rows = [dict(np.load(f, allow_pickle=True)) for f in files]
    meta = json.loads((ROOT / "nbody" / "run" / res / "ics_metadata.json").read_text())
    return dict(rows=rows, meta=meta, idx=[int(f.stem[2:]) for f in files], red=red, res=res)


def series(run, key):
    return np.array([float(r[key]) if key in r else np.nan for r in run["rows"]])


def running_median(t, y, width=RUN_MED_GYR):
    out = np.full_like(y, np.nan)
    for i, ti in enumerate(t):
        w = y[np.abs(t - ti) <= width / 2]
        w = w[np.isfinite(w)]
        if len(w) >= 3:
            out[i] = np.median(w)
    return out


def fit_ok(v, key):
    """Two-exponential fits that ended on a bound are failed fits; they are masked, not plotted."""
    lo, hi = FIT_BOUNDS[key]
    v = np.asarray(v, float)
    return np.where((v > lo * 1.02) & (v < hi * 0.98), v, np.nan)


def final_snapshot_particles(R):
    """Final snapshot in the disk frame of nbody/analyze.py (its centre and L_dir, and the mass-weighted velocity
    within 10 kpc). Returns the star and gas dictionaries."""
    import analyze as A
    i = R["idx"][-1]
    s = A.load(R["red"].parent / "snaps" / f"snap_{i:04d}.hdf5")
    q = R["rows"][-1]
    c = np.asarray(q["centre"], float)
    Rm = A.rotation_to_z(np.asarray(q["L_dir"], float))
    parts = [s[k] for k in ("gas", "dm", "star") if s[k] is not None]
    x = np.concatenate([p["x"] for p in parts]) - c
    m = np.concatenate([p["m"] for p in parts]); v = np.concatenate([p["v"] for p in parts])
    sel = np.linalg.norm(x, axis=1) < 10
    vc0 = np.average(v[sel], axis=0, weights=m[sel])
    for k in ("gas", "star"):
        s[k]["x"] = (s[k]["x"] - c) @ Rm.T
        s[k]["v"] = (s[k]["v"] - vc0) @ Rm.T
    with __import__("h5py").File(R["red"].parent / "snaps" / f"snap_{i:04d}.hdf5", "r") as f:
        s["star"]["m_init"] = f["PartType4/InitialMasses"][:].astype(float) * 1e10
    return s


def bootstrap_std(x, n=2000, seed=1):
    rng = np.random.default_rng(seed)
    b = np.std(x[rng.integers(0, len(x), (n, len(x)))], axis=1)
    return np.std(x), np.percentile(b, 16), np.percentile(b, 84)


def stack(Rs, key, fitkey=None):
    """(n_seed, n_snap) array of a quantity for the seed runs (identical 25-Myr time grids, asserted in main)."""
    Y = np.array([series(R, key) for R in Rs])
    return fit_ok(Y, fitkey) if fitkey else Y


def seed_band(ax, t, Y, color, ls, label, smooth=False, raw=False, scale=1.0):
    """Bold: mean over seeds (of the running medians if smooth). Band: min-max over seeds. Raw: faint per-snapshot."""
    Y = np.asarray(Y, float) * scale
    if raw:
        for y in Y:
            ax.plot(t, y, ".", color=color, ms=0.8, alpha=0.25, mew=0, rasterized=True)
    Z = np.array([running_median(t, y) for y in Y]) if smooth else Y
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-nan columns (masked fits) stay nan
        mean, lo, hi = np.nanmean(Z, 0), np.nanmin(Z, 0), np.nanmax(Z, 0)
    if len(Y) > 1:
        ax.fill_between(t, lo, hi, color=color, alpha=0.2, lw=0)
    ax.plot(t, mean, color=color, ls=ls, lw=1.3, label=label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", default=list(SEED_RUNS))
    a = ap.parse_args()
    Rs = [load_run(n) for n in a.seeds]
    assert all(Rs), "missing reduced data for a seed run; run nbody/analyze.py first"
    R = Rs[0]                                                     # seed 1: profiles, images
    meta = R["meta"]; eps = meta["eps_kpc"]; R200 = meta["R200c"]; m_g = meta["m_gas"]
    t = series(R, "t")
    for Q in Rs[1:]:
        assert len(series(Q, "t")) == len(t) and np.allclose(series(Q, "t"), t), "seed runs must share the time grid"
        for k in ("m_gas", "eps_kpc", "R200c", "N_gas", "box_kpc"):
            assert Q["meta"][k] == meta[k], k
    NS = len(Rs)
    seeds_txt = (f"Bold lines: mean of the {NS} Ref IC-seed realizations; shaded bands: their full range (min to max)"
                 if NS > 1 else "One realization")
    M_b0 = meta["N_gas"] * m_g                                   # initial baryon mass (all gas at t = 0)
    caps = {}
    Ps = [final_snapshot_particles(Q) for Q in Rs]

    # ---- fig_n1: baryon budget + star-formation history ---------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(S.DOUBLE, 0.36 * S.DOUBLE))
    hot, cold, star = stack(Rs, "M_hot_R200"), stack(Rs, "M_cold_R200"), np.nan_to_num(stack(Rs, "M_star"))
    gas_tot = stack(Rs, "M_gas_total")
    outer = gas_tot - hot - cold
    for Y, col, ls, lab in [(hot, S.GREY, "-", r"hot gas ($T \geq 10^5$ K), $r<R_{200\mathrm{c}}$"),
                            (cold, S.BLUE, "--", r"cold gas ($T<10^5$ K), $r<R_{200\mathrm{c}}$"),
                            (star, S.VERMILION, "-", "stars"),
                            (outer, S.GREEN, ":", r"gas at $r>R_{200\mathrm{c}}$")]:
        seed_band(ax1, t, Y, col, ls, lab)
    ax1.plot(t, np.mean(gas_tot + star, 0), color=S.BLACK, ls="-.", lw=0.8, label="total baryons in box")
    ax1.axhline(M_b0, color=S.BLACK, lw=0.4)
    ax1.set_yscale("log"); ax1.set_ylim(1e8, 1.5e12); ax1.set_xlim(0, t[-1])
    ax1.set_xlabel(r"$t$ [Gyr]"); ax1.set_ylabel(r"$M$ [M$_\odot$]")
    ax1.legend(loc="lower right", ncol=1)
    # SFR: (i) 100-Myr bins of star-particle birth times x initial masses (complete: star particles never leave
    # the box), per seed; (ii) the instantaneous SFR of gas particles in each snapshot
    edges = np.arange(0, t[-1] + 1e-9, 0.1)
    sfh = np.array([np.histogram(P["star"]["tb"], bins=edges, weights=P["star"]["m_init"])[0] for P in Ps])
    sfh = sfh / (np.diff(edges) * 1e9)
    sfr_gas = stack(Rs, "SFR_gas")
    for y in sfr_gas:
        ax2.plot(t, y, color=S.ORANGE, lw=0.3, alpha=0.5)
    ax2.plot([], [], color=S.ORANGE, lw=0.5, label=r"instantaneous (gas, per snapshot, each seed)")
    if NS > 1:
        ax2.fill_between(edges, np.r_[sfh.min(0), sfh.min(0)[-1]], np.r_[sfh.max(0), sfh.max(0)[-1]], step="post",
                         color=S.VERMILION, alpha=0.2, lw=0)
    ax2.stairs(sfh.mean(0), edges, color=S.VERMILION, lw=1.1, label=r"from stellar birth times (100 Myr bins)")
    ax2.set_xlim(0, t[-1]); ax2.set_ylim(0, 1.3 * np.nanmax(sfr_gas))
    ax2.set_xlabel(r"$t$ [Gyr]"); ax2.set_ylabel(r"SFR [M$_\odot$ yr$^{-1}$]")
    ax2.legend(loc="upper right")
    S.panel_labels([ax1, ax2])
    S.save(fig, OUT, "fig_n1_budget")
    lost = M_b0 - gas_tot[:, -1] - star[:, -1]
    n_lost = [Q["meta"]["N_gas"] - len(P["gas"]["m"]) - len(P["star"]["m"]) for Q, P in zip(Rs, Ps)]
    caps["fig_n1_budget"] = (
        f"(a) Baryon budget. Mass in hot (T ≥ 10⁵ K) and cold (T < 10⁵ K) gas inside R200c = {R200:.0f} kpc, in stars, "
        f"and in gas beyond R200c. {seeds_txt}. The dash-dotted line is the total baryonic mass in the simulation box "
        f"(seed mean); the thin horizontal line is the initial value, {M_b0:.3e} M☉. By t = {t[-1]:.1f} Gyr, "
        f"{', '.join(map(str, n_lost))} of {meta['N_gas']} baryon particles (seeds {', '.join(str(i + 1) for i in range(NS))}) "
        f"have left the {meta['box_kpc'] / 1e3:.0f}-Mpc box (largest relative mass deficit {np.max(np.abs(lost)) / M_b0:.1e}). "
        f"(b) Star-formation rate: instantaneous SFR of the gas particles in each 25-Myr snapshot for each seed (thin), "
        f"and the star-formation history from the birth times and initial masses of the star particles at "
        f"t = {t[-1]:.1f} Gyr in 100-Myr bins (bold: seed mean; band: seed range).")

    # ---- fig_n2: rotation curves ---------------------------------------------------------------
    from analyze import VC_R
    vrows = [[r for r in Q["rows"] if "Vc" in r] for Q in Rs]
    assert len({len(v) for v in vrows}) == 1
    tsel = np.unique(np.linspace(0, len(vrows[0]) - 1, 4).astype(int))
    fig, axs = plt.subplots(2, 2, figsize=(S.DOUBLE, 0.62 * S.DOUBLE), sharex=True, sharey=True)
    axs = axs.ravel()
    for ax, k in zip(axs, tsel):
        rs = [v[k] for v in vrows]
        assert max(abs(float(r["t"]) - float(rs[0]["t"])) for r in rs) < 1e-6
        ax.axvspan(0.3, 4 * eps, color="0.9", lw=0, zorder=0, label=r"$R<4\epsilon$ (softened)")
        tot = np.array([r["Vc"] for r in rs], float)
        if NS > 1:
            ax.fill_between(VC_R, tot.min(0), tot.max(0), color=S.BLACK, alpha=0.2, lw=0)
        ax.plot(VC_R, tot.mean(0), color=S.BLACK, lw=1.3, label="total")
        for key, col, ls, lab in [("Vc_dm", S.BLUE, "--", "dark matter"), ("Vc_star", S.VERMILION, "-", "stars"),
                                  ("Vc_gas", S.GREEN, ":", "gas")]:
            if all(key in r for r in rs):
                ax.plot(VC_R, np.mean([r[key] for r in rs], 0), color=col, ls=ls, label=lab)
        ax.errorbar([R0], [MW["theta0"][0]], yerr=[MW["theta0"][1]], fmt="s", color=S.BLACK, mfc="white", ms=3.5,
                    capsize=2, elinewidth=0.7, label=r"MW $\Theta_0$ (BHG16)")
        ax.text(0.96, 0.94, rf"$t={float(rs[0]['t']):.1f}$ Gyr", transform=ax.transAxes, ha="right", va="top")
        ax.set_xscale("log"); ax.set_xlim(0.5, 200); ax.set_ylim(0, 300)
    for ax in axs[2:]:
        ax.set_xlabel(r"$R$ [kpc]")
    for ax in axs[::2]:
        ax.set_ylabel(r"$V_\mathrm{c}$ [km s$^{-1}$]")
    h, l = axs[-1].get_legend_handles_labels()                 # last panel has every component
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.925), ncol=6, fontsize=7)
    S.panel_labels(axs)
    fig.subplots_adjust(hspace=0.06, wspace=0.06, top=0.92)
    S.save(fig, OUT, "fig_n2_rotation")
    caps["fig_n2_rotation"] = (
        f"Midplane circular velocity V_c = (R ∂Φ/∂R)^½ from direct summation of the softened (Plummer-equivalent "
        f"ε = {eps} kpc) gravitational forces of all particles, averaged over 8 azimuths, at four times. Lines are the "
        f"mean of the {NS} Ref IC seeds; the shaded band is the seed range of the total. Components add in "
        f"quadrature. The grey band (R < 4ε) is affected by force softening. The square is the Milky Way Θ0 = 238 ± 15 km/s "
        f"at R0 = 8.2 kpc (Bland-Hawthorn & Gerhard 2016).")

    # ---- fig_n3: profiles (seed 1) and sizes (all seeds) -----------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(S.DOUBLE, 0.38 * S.DOUBLE))
    rows = R["rows"]
    ksel = [int(np.argmin(np.abs(t - tt))) for tt in (1.0, 4.0, 7.0, t[-1])]
    lss = [":", "-.", "--", "-"]
    for k, ls in zip(ksel, lss):
        r = rows[k]
        sig = np.asarray(r["Sigma_star"], float)
        ok = sig * GRID.area >= 10 * m_g                          # >= 10 particles per annulus (conservative)
        ax1.plot(GRID.r[ok], sig[ok] / 1e6, color=S.VERMILION, ls=ls, label=rf"stars, $t={float(r['t']):.0f}$ Gyr")
    rl = rows[ksel[-1]]
    sg = np.asarray(rl["Sigma_cold"], float); ok = sg * GRID.area >= 10 * m_g
    ax1.plot(GRID.r[ok], sg[ok] / 1e6, color=S.BLUE, ls="-", lw=0.7, label=rf"cold gas, $t={float(rl['t']):.0f}$ Gyr")
    Rd = float(rl["Rd_star"]); sig = np.asarray(rl["Sigma_star"], float)
    w = (GRID.r > Rd) & (GRID.r < 3 * Rd) & (sig > 0)
    lnS0 = np.mean(np.log(sig[w]) + GRID.r[w] / Rd)
    rr = np.linspace(Rd, 3 * Rd, 20)
    ax1.plot(rr, np.exp(lnS0 - rr / Rd) / 1e6, color=S.BLACK, lw=2.2, alpha=0.35, label=rf"exp. fit, $R_\mathrm{{d}}={Rd:.1f}$ kpc")
    ax1.set_yscale("log"); ax1.set_xlim(0, 25); ax1.set_ylim(0.1, 3e3)
    ax1.set_xlabel(r"$R$ [kpc]"); ax1.set_ylabel(r"$\Sigma$ [M$_\odot$ pc$^{-2}$]")
    ax1.legend(loc="upper right")
    lo, hi = KRAVTSOV[0] * R200 * 10 ** -KRAVTSOV[1], KRAVTSOV[0] * R200 * 10 ** KRAVTSOV[1]
    ax2.axhspan(lo, hi, facecolor="none", edgecolor=S.GREY, hatch="////", lw=0, label=r"$r_{1/2}$: Kravtsov (2013), $\pm0.2$ dex")
    ax2.axhspan(MW["Rd"][0] - MW["Rd"][1], MW["Rd"][0] + MW["Rd"][1], color=S.ORANGE, alpha=0.25, lw=0,
                label=r"$R_\mathrm{d}$: MW thin disc (BHG16)")
    seed_band(ax2, t, stack(Rs, "Rd_star"), S.VERMILION, "-", r"$R_\mathrm{d}$ (stars)", smooth=True, raw=True)
    seed_band(ax2, t, stack(Rs, "r_half_star"), S.BLACK, "--", r"$r_{1/2}$ (stars, 3D)", smooth=True, raw=True)
    ax2.set_xlim(0, t[-1]); ax2.set_ylim(0, 12)
    ax2.set_xlabel(r"$t$ [Gyr]"); ax2.set_ylabel("radius [kpc]")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.12, 1.0))
    S.panel_labels([ax1, ax2])
    S.save(fig, OUT, "fig_n3_profiles")
    caps["fig_n3_profiles"] = (
        "(a) Face-on surface density of stars at four times and of cold gas (T < 10⁵ K) at the final time, within "
        "|z| < 3 kpc, in logarithmic annuli, for one realization (Ref, IC seed 1); annuli with fewer than 10 particles "
        "are omitted. The grey line is the exponential fitted over [1, 3] R_d. (b) Stellar disc scale length R_d "
        "(log-linear fit of Σ over [1, 3] R_d, iterated) and 3D stellar half-mass radius within 30 kpc. Dots are "
        f"per-snapshot values of every seed; bold lines are the mean over the {NS} seeds of their {RUN_MED_GYR:.2f}-Gyr "
        f"running medians, and the shaded bands the seed range of those medians. The orange band is the Milky Way thin "
        f"disc R_d = 2.6 ± 0.5 kpc (Bland-Hawthorn & Gerhard 2016). The hatched band is r_1/2 = 0.015 R200c = "
        f"{KRAVTSOV[0] * R200:.2f} kpc ± 0.2 dex (Kravtsov 2013).")

    # ---- fig_n4: vertical structure --------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(S.DOUBLE, 0.38 * S.DOUBLE))
    HT, HK = stack(Rs, "h_thin", "h_thin") * 1e3, stack(Rs, "h_thick", "h_thick") * 1e3
    nfit = np.isfinite(stack(Rs, "h_thin")).sum()
    ok_frac = (np.isfinite(HT) & np.isfinite(HK)).sum() / max(nfit, 1)
    ax1.axhspan(0, eps * 1e3, color="0.9", lw=0, label=r"$h<\epsilon$ (below softening)")
    ax1.axhspan(MW["h_thin"][0] - MW["h_thin"][1], MW["h_thin"][0] + MW["h_thin"][1], color=S.ORANGE, alpha=0.3, lw=0,
                label="MW thin disc (BHG16)")
    ax1.axhspan(MW["h_thick"][0] - MW["h_thick"][1], MW["h_thick"][0] + MW["h_thick"][1], color=S.SKY, alpha=0.3, lw=0,
                label="MW thick disc (BHG16)")
    seed_band(ax1, t, HT, S.VERMILION, "-", r"$h_\mathrm{thin}$", smooth=True, raw=True)
    seed_band(ax1, t, HK, S.BLUE, "--", r"$h_\mathrm{thick}$", smooth=True, raw=True)
    ax1.set_xlim(0, t[-1]); ax1.set_ylim(0, 5000)             # holds every per-snapshot fit (max ~4.7 kpc)
    ax1.set_xlabel(r"$t$ [Gyr]"); ax1.set_ylabel(r"scale height at $R_0$ [pc]")
    ax1.legend(loc="upper right", ncol=2, fontsize=6)
    bins = [(0, 0.5), (0.5, 1), (1, 2), (2, 3), (3, 5), (5, 7.5), (7.5, 10)]
    sigz_old = []
    for j, P in enumerate(Ps):
        st = P["star"]
        Rc = np.hypot(st["x"][:, 0], st["x"][:, 1]); ring = (Rc > R0 - 1) & (Rc < R0 + 1)
        age = t[-1] - st["tb"][ring]; vz = st["v"][ring, 2]
        sigz_old.append((np.std(vz[age > 2]), int((age > 2).sum())))
        sz = []
        for a0, a1 in bins:
            sel = (age >= a0) & (age < a1)
            if sel.sum() >= 30:
                s_, l_, h_ = bootstrap_std(vz[sel])
                sz.append((0.5 * (a0 + a1), s_, l_, h_))
        sz = np.array(sz); dx = (j - (NS - 1) / 2) * 0.15
        ax2.errorbar(sz[:, 0] + dx, sz[:, 1], yerr=[sz[:, 1] - sz[:, 2], sz[:, 3] - sz[:, 1]], fmt=SEED_MK[j % 3],
                     color=S.VERMILION, mfc="none" if j == 2 else S.VERMILION, ms=3, capsize=1.2, elinewidth=0.6,
                     label=f"seed {j + 1}")
    ax2.axhspan(MW["sigz_thin"][0] - MW["sigz_thin"][1], MW["sigz_thin"][0] + MW["sigz_thin"][1], color=S.ORANGE,
                alpha=0.3, lw=0, label=r"MW old thin disc (BHG16)")
    ax2.axhspan(MW["sigz_thick"][0] - MW["sigz_thick"][1], MW["sigz_thick"][0] + MW["sigz_thick"][1], color=S.SKY,
                alpha=0.3, lw=0, label=r"MW thick disc (BHG16)")
    for xb in [b[1] for b in bins[:-1]]:
        ax2.axvline(xb, color="0.85", lw=0.4, zorder=0)
    ax2.set_xlim(0, 10); ax2.set_ylim(0, 70)
    ax2.set_xlabel("stellar age [Gyr]"); ax2.set_ylabel(r"$\sigma_z$ [km s$^{-1}$]")
    h, l = ax2.get_legend_handles_labels()
    order = [i for i, x in enumerate(l) if x.startswith("seed")] + [i for i, x in enumerate(l) if not x.startswith("seed")]
    ax2.legend([h[i] for i in order], [l[i] for i in order], loc="lower right", ncol=2, fontsize=6.5)
    S.panel_labels([ax1, ax2])
    S.save(fig, OUT, "fig_n4_vertical")
    caps["fig_n4_vertical"] = (
        f"(a) Thin- and thick-disc exponential scale heights of the stars at R = 8.2 ± 1 kpc, from a two-exponential "
        f"least-squares fit to ρ(|z|) over 0.2 < |z| < 3 kpc. Fits that ended on a parameter bound are discarded "
        f"({100 * (1 - ok_frac):.0f} per cent of snapshots, all seeds). Dots are per-snapshot fits of every seed; bold "
        f"lines are the mean over the {NS} seeds of their {RUN_MED_GYR:.2f}-Gyr running medians, and the shaded bands "
        f"the seed range. The grey band marks h < ε = {eps * 1e3:.0f} pc: heights there are below the gravitational "
        f"softening and are not resolved. Bands: Milky Way thin (300 ± 50 pc) and thick (900 ± 180 pc) discs "
        f"(Bland-Hawthorn & Gerhard 2016). (b) Vertical velocity dispersion of stars at R = 8.2 ± 1 kpc versus age at "
        f"t = {t[-1]:.0f} Gyr, for each seed (markers, offset horizontally for clarity; thin vertical lines are the age-bin "
        f"edges). Vertical bars are bootstrap 16-84 per cent intervals; bins with fewer than 30 star particles are "
        f"omitted. Bands: Milky Way old thin disc (25 ± 5 km/s) and thick disc (50 ± 5 km/s) (Bland-Hawthorn & Gerhard "
        f"2016). Ages here are times since formation in the run, which spans only {t[-1]:.0f} Gyr, so the oldest bins "
        f"are not comparable to the MW's oldest stars.")

    # ---- fig_n5: images (seed 1) -------------------------------------------------------------------
    import make_nbody_movie as MV
    from matplotlib.colors import ListedColormap
    cam = MV.camera(R["red"].parent)
    cm = ListedColormap(MV.LUT / 255.0)
    tpick = [0.0, 2.5, 5.0, 7.5, t[-1]]
    hw, npx = MV.HALF, 480
    fig, axs = plt.subplots(2, 5, figsize=(S.DOUBLE, 0.43 * S.DOUBLE), sharex=True, sharey=True)
    for j, tt in enumerate(tpick):
        k = int(np.argmin(np.abs(t - tt)))
        B = MV.load_baryons(R["red"].parent / "snaps" / f"snap_{R['idx'][k]:04d}.hdf5")
        xr = (B["x"] - cam[1][k]) @ cam[3](cam[2][k]).T
        for row, (u, v) in enumerate([(0, 1), (0, 2)]):
            ax = axs[row, j]
            sig = MV.splat(xr[:, u], xr[:, v], B["m"], B["H"], half=hw, npix=npx)
            im = ax.imshow(np.log10(np.maximum(sig, 1e-30)), origin="lower", extent=[-hw, hw, -hw, hw], cmap=cm,
                           vmin=MV.LOG_LO, vmax=MV.LOG_HI, interpolation="nearest")
            ax.tick_params(colors="white", which="both", labelcolor="black")
        axs[0, j].text(0.1, 0.9, rf"$t={B['t']:.1f}$ Gyr", transform=axs[0, j].transAxes, color="white", ha="left", va="top", fontsize=6.5)
    axs[0, 0].add_artist(AnchoredSizeBar(axs[0, 0].transData, 10, "10 kpc", "lower left", pad=0.4, color="white",
                                         frameon=False, size_vertical=0.4, fontproperties={"size": 6.5}))
    for ax in axs[1]:
        ax.set_xlabel(r"$x$ [kpc]")
    axs[0, 0].set_ylabel(r"$y$ [kpc]"); axs[1, 0].set_ylabel(r"$z$ [kpc]")
    for ax in axs.ravel():
        ax.set_xticks([-20, 0, 20]); ax.set_yticks([-20, 0, 20])
    fig.subplots_adjust(wspace=0.04, hspace=0.04, right=0.9)
    pos = axs[0, -1].get_position(); pos2 = axs[1, -1].get_position()
    cax = fig.add_axes([0.905, pos2.y0, 0.012, pos.y1 - pos2.y0])
    cb = fig.colorbar(im, cax=cax); cb.set_label(r"$\log_{10}\,\Sigma_\mathrm{gas+stars}$ [M$_\odot$ kpc$^{-2}$]")
    cb.ax.tick_params(direction="in")
    S.save(fig, OUT, "fig_n5_images")
    caps["fig_n5_images"] = (
        f"Projected baryonic (gas + stars) surface density, face-on (top) and edge-on (bottom), at five times, for one "
        f"realization (Ref, IC seed 1; the movie shows the same run). Each "
        f"particle is smoothed with the projected Wendland C2 kernel at its SWIFT smoothing length (support H = 1.936492 h; "
        f"Dehnen & Aly 2012). The images are centred on the baryonic density peak, with z along the angular momentum of "
        f"stars and cold gas within 20 kpc. The colour scale is the same in all panels and in the movie.")

    # ---- validation table: seed mean ± sigma_seed over t = 9-10 Gyr (same rules as robustness.py) ------------
    import robustness as RB
    def seedval(key, scale=1.0):
        per = [RB.run_value(Q, key)[0] * scale for Q in Rs]
        m, sd, n = RB.seed_stats(per)
        return m, sd, per
    def cell(m, sd, per, fmt):
        return f"{m:{fmt}} ± {sd:{fmt}} ({', '.join(format(x, fmt) for x in per)})"
    def dev(m, sd, ref):
        return (m - ref[0]) / np.hypot(ref[1], sd)
    ms = seedval("M_star"); vc = seedval("Vc_R0"); rd = seedval("Rd_star"); rh = seedval("r_half_star")
    ht = seedval("h_thin", 1e3); hk = seedval("h_thick", 1e3)
    sz_m, sz_s, _ = RB.seed_stats([x for x, _ in sigz_old])
    shmr = moster13_mstar(meta["M200c"], 0)
    rh_dex = np.log10(rh[0] / (KRAVTSOV[0] * R200)) / np.hypot(KRAVTSOV[1], rh[1] / rh[0] / np.log(10))
    md = ["# N-body validation (generated by nbody/make_nbody_figures.py)\n", CAPTION_NOTE + "\n",
          f"Runs: {', '.join(a.seeds)} (Ref, IC seeds 1-{NS}); m_gas = {m_g:.3g} M☉, ε = {eps} kpc, box = {meta['box_kpc']:.0f} kpc, "
          f"t_end = {t[-1]:.2f} Gyr. Nothing was tuned to these targets (all EAGLE parameters are from Schaye+15).\n",
          f"Value: mean ± σ_seed over the {NS} seeds (σ_seed = sample standard deviation, ddof = 1, the stochastic scatter of "
          f"one realization) of each seed's mean over t = 9.0-10.0 Gyr (0.1-Gyr grid, as in nbody/robustness.py); "
          f"the individual seed values follow in brackets. With {NS} seeds σ_seed is itself uncertain by ~50 per cent. "
          f"Δ = (value − target) / √(σ_target² + σ_seed²): the MW is one galaxy, so it is compared with the spread of single "
          f"realizations. Numerical robustness of each quantity (DM×4, Ref vs Recal): outputs/nbody/robustness.md.\n",
          "| Quantity | N-body (seed mean ± σ_seed) | Target | Δ | Notes |", "|---|---|---|---|---|",
          f"| M★ [10¹⁰ M☉] | {cell(ms[0] / 1e10, ms[1] / 1e10, [x / 1e10 for x in ms[2]], '.2f')} | {MW['mstar'][0] / 1e10:.0f} ± {MW['mstar'][1] / 1e10:.0f} (MW, BHG16) | {dev(ms[0], ms[1], MW['mstar']):+.1f}σ | Moster+13 SHMR at M200c: {shmr / 1e10:.2f} (ratio {ms[0] / shmr:.2f}); resolution-dependent (robustness.md) |",
          f"| V_c(R0 = 8.2 kpc) [km s⁻¹] | {cell(*vc, '.0f')} | {MW['theta0'][0]:.0f} ± {MW['theta0'][1]:.0f} (BHG16) | {dev(vc[0], vc[1], MW['theta0']):+.1f}σ | direct force sum |",
          f"| Stellar R_d [kpc] | {cell(*rd, '.2f')} | {MW['Rd'][0]} ± {MW['Rd'][1]} (BHG16) | {dev(rd[0], rd[1], MW['Rd']):+.1f}σ | fit over [1, 3] R_d |",
          f"| Stellar r_1/2 [kpc] | {cell(*rh, '.2f')} | {KRAVTSOV[0] * R200:.2f} (Kravtsov 2013, 0.2 dex) | {rh_dex:+.1f}σ | Δ in dex, σ = 0.2 dex ⊕ σ_seed |",
          f"| h_thin at R0 [pc] | {cell(*ht, '.0f')} | {MW['h_thin'][0]:.0f} ± {MW['h_thin'][1]:.0f} (BHG16) | n/a | unresolved: h < ε = {eps * 1e3:.0f} pc; not compared |",
          f"| h_thick at R0 [pc] | {cell(*hk, '.0f')} | {MW['h_thick'][0]:.0f} ± {MW['h_thick'][1]:.0f} (BHG16) | {dev(hk[0], hk[1], MW['h_thick']):+.1f}σ | heating-sensitive: DM×4 gives {RB.run_value(load_run('ref_dm4'), 'h_thick')[0] * 1e3:.0f} pc (robustness.md) |" if load_run("ref_dm4") else
          f"| h_thick at R0 [pc] | {cell(*hk, '.0f')} | {MW['h_thick'][0]:.0f} ± {MW['h_thick'][1]:.0f} (BHG16) | {dev(hk[0], hk[1], MW['h_thick']):+.1f}σ | biased high by numerical heating of stars by DM particles |",
          f"| σ_z, stars older than 2 Gyr at R0, t = {t[-1]:.0f} Gyr [km s⁻¹] | {sz_m:.1f} ± {sz_s:.1f} ({', '.join(f'{x:.1f}' for x, _ in sigz_old)}; N = {', '.join(str(n) for _, n in sigz_old)}) | 25 ± 5 (old thin) / 50 ± 5 (thick) (BHG16) | n/a | see fig_n4(b) |",
          f"| Baryon particles that left the box | {', '.join(map(str, n_lost))} of {meta['N_gas']} (largest mass deficit {np.max(np.abs(lost)) / M_b0:.1e}) | 0 | n/a | "
          f"box = {meta['box_kpc'] / 1e3:.1f} Mpc; a deficit ≲ 1e-5 with no particle lost is float32 round-off of stored masses |",
          "", "The movie, fig_n3(a) and fig_n5 show seed 1 only."]
    (OUT / "validation_nbody.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    cap_md = ["# Figure captions (generated by nbody/make_nbody_figures.py)\n",
              "Every caption below also carries this statement: " + CAPTION_NOTE + "\n"]
    for k, v in caps.items():
        cap_md.append(f"**{k}.** {v} {CAPTION_NOTE}\n")
    (OUT / "figure_captions.md").write_text("\n".join(cap_md))


if __name__ == "__main__":
    main()
