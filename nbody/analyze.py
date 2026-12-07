"""Reduce SWIFT snapshots of the isolated-halo run to diagnostics and projected maps.

For each snapshot the script computes the following (all physical units: kpc, km/s, Msun, Gyr):
  - The centre, from shrinking spheres (Power et al. 2003 Sec. 2.2.2 style) on all particles. The disk frame
    has z along the angular momentum of stars + cold gas inside 20 kpc.
  - The mass budget: M_star, M_cold (T < 1e5 K) and M_hot (T >= 1e5 K) gas inside R200 and 30 kpc, and M_DM(<R200).
  - The stellar Sigma(R), with R_d from a [1, 3] R_d log-linear fit (nbcore.fits.disk_scale_length_fit),
    and the 3D stellar half-mass radius inside 30 kpc.
  - The midplane circular velocity V_c^2 = R dPhi/dR, from direct summation of the softened (Plummer-equivalent eps)
    gravitational acceleration of every particle at 8 azimuths per radius. This is the N-body
    rotation curve with no spherical or thin-disk approximation (only on every --vc-every-th snapshot).
  - Vertical structure at R0 = 8.2 kpc: stellar rho(z) two-exponential fit (nbcore.fits.two_exponential_fit) and
    sigma_z of stars by age.
  - Projected surface-density maps (log10 Msun/kpc^2) of DM, hot gas, cold gas and stars, face-on and edge-on
    (+-30 kpc), plus a halo-scale (+-300 kpc) face-on view. Particle masses are binned into pixels and smoothed
    by a Gaussian of 1 pixel. This is a display choice, stated on the frames.

Usage: .venv/bin/python nbody/analyze.py --res ref [--run full] [--watch --keep-every 10]
  --watch: process snapshots while SWIFT runs and delete all but every keep-every-th (disk-space budget).
"""
import sys, json, argparse, pathlib, time, re, os
import numpy as np
import h5py
from scipy.ndimage import gaussian_filter

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "nbody"))
from nbcore import fits as F
from nbcore.params import G_KPC

TU_GYR = 3.08567758e16 / 3.15576e16
UM = 1e10
T_COLD = 1e5          # K, cold/hot gas split (display and budget convention)
R0 = 8.2              # kpc, Bland-Hawthorn & Gerhard 2016
NPIX, NPIX_EZ, BOX_D, BOX_EZ, BOX_H = 400, 160, 30.0, 12.0, 300.0
VC_R = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8.2, 10, 12, 15, 20, 25, 30, 40, 60, 100, 150, 200])


def load(fn):
    out = {}
    with h5py.File(fn, "r") as f:
        out["t"] = float(f["Header"].attrs["Time"][0] if np.ndim(f["Header"].attrs["Time"]) else f["Header"].attrs["Time"]) * TU_GYR
        box = np.asarray(f["Header"].attrs["BoxSize"]).ravel()[0]
        for key, pt in [("gas", "PartType0"), ("dm", "PartType1"), ("star", "PartType4")]:
            if pt not in f or f[pt]["Masses"].shape[0] == 0:
                out[key] = None
                continue
            g = f[pt]
            d = dict(x=g["Coordinates"][:] - box / 2, v=g["Velocities"][:].astype(np.float64), m=g["Masses"][:].astype(np.float64) * UM)
            if key == "gas":
                d["T"] = g["Temperatures"][:].astype(np.float64)
                d["sfr"] = g["StarFormationRates"][:].astype(np.float64) if "StarFormationRates" in g else None
            if key == "star":
                d["tb"] = g["BirthTimes"][:].astype(np.float64) * TU_GYR
            out[key] = d
    return out


def centre(parts):
    x = np.concatenate([p["x"] for p in parts if p is not None])
    m = np.concatenate([p["m"] for p in parts if p is not None])
    c, r = np.average(x, axis=0, weights=m), 100.0
    while r > 1.0:
        sel = np.sum((x - c) ** 2, axis=1) < r * r
        if sel.sum() < 500:
            break
        c = np.average(x[sel], axis=0, weights=m[sel])
        r *= 0.85
    return c


def rotation_to_z(L):
    z = L / np.linalg.norm(L)
    a = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    xax = np.cross(a, z); xax /= np.linalg.norm(xax)
    yax = np.cross(z, xax)
    return np.stack([xax, yax, z])          # rows: new axes


def vc_direct(all_x, all_m, eps, radii=VC_R, naz=8):
    """V_c^2(R) = -R <g_R> in the plane z = 0 (disk frame), by direct summation with Plummer softening."""
    vc = []
    for R in radii:
        ph = np.arange(naz) * 2 * np.pi / naz
        pts = np.stack([R * np.cos(ph), R * np.sin(ph), np.zeros(naz)], axis=1)
        gR = []
        for p in pts:
            d = all_x - p
            r2 = np.sum(d * d, axis=1) + eps**2
            acc = G_KPC * np.sum((all_m / r2 ** 1.5)[:, None] * d, axis=0)
            gR.append(-np.dot(acc, p / R))      # inward component (d points from the field point to the sources)
        vc.append(np.sqrt(max(R * np.mean(gR), 0.0)))
    return np.array(vc)


def maps(px, pm, box, npix, axes=(0, 1), ny=None, ybox=None, sigma_px=1.0):
    ny = ny or npix; ybox = ybox or box
    H, _, _ = np.histogram2d(px[:, axes[0]], px[:, axes[1]], bins=[npix, ny], range=[[-box, box], [-ybox, ybox]], weights=pm)
    area = (2 * box / npix) * (2 * ybox / ny)
    return gaussian_filter(H.T / area, sigma_px)


def process(fn, eps, R200, do_vc):
    s = load(fn)
    c = centre([s["dm"], s["gas"], s["star"]])
    for k in ("gas", "dm", "star"):
        if s[k] is not None:
            s[k]["x"] = s[k]["x"] - c
    r_all = np.linalg.norm(np.concatenate([s[k]["x"] for k in ("gas", "dm", "star") if s[k] is not None]), axis=1)
    m_all = np.concatenate([s[k]["m"] for k in ("gas", "dm", "star") if s[k] is not None])
    v_all = np.concatenate([s[k]["v"] for k in ("gas", "dm", "star") if s[k] is not None])
    vc0 = np.average(v_all[r_all < 10], axis=0, weights=m_all[r_all < 10])
    g = s["gas"]
    cold = g["T"] < T_COLD
    # disk frame: angular momentum of stars + cold gas within 20 kpc (fallback: all gas within 50 kpc)
    xs, vs, ms = [g["x"][cold]], [g["v"][cold]], [g["m"][cold]]
    if s["star"] is not None:
        xs.append(s["star"]["x"]); vs.append(s["star"]["v"]); ms.append(s["star"]["m"])
    xs, vs, ms = np.concatenate(xs), np.concatenate(vs) - vc0, np.concatenate(ms)
    sel = np.linalg.norm(xs, axis=1) < 20
    if ms[sel].sum() < 50 * g["m"][0]:
        xs, vs, ms = g["x"], g["v"] - vc0, g["m"]; sel = np.linalg.norm(xs, axis=1) < 50
    L = np.sum(ms[sel, None] * np.cross(xs[sel], vs[sel]), axis=0)
    Rm = rotation_to_z(L)
    for k in ("gas", "dm", "star"):
        if s[k] is not None:
            s[k]["x"] = s[k]["x"] @ Rm.T
            s[k]["v"] = (s[k]["v"] - vc0) @ Rm.T
            s[k]["r"] = np.linalg.norm(s[k]["x"], axis=1)
    g = s["gas"]; st = s["star"]; dm = s["dm"]
    cold = g["T"] < T_COLD
    q = dict(t=s["t"], centre=c, L_dir=Rm[2])
    q["M_dm_R200"] = dm["m"][dm["r"] < R200].sum()
    q["M_cold_R200"] = g["m"][cold & (g["r"] < R200)].sum()
    q["M_hot_R200"] = g["m"][~cold & (g["r"] < R200)].sum()
    q["M_cold_30"] = g["m"][cold & (g["r"] < 30)].sum()
    q["M_gas_total"] = g["m"].sum()
    q["SFR_gas"] = g["sfr"][g["sfr"] > 0].sum() * UM / (TU_GYR * 1e9) if g["sfr"] is not None else np.nan  # Msun/yr
    grid = F.RadialGrid(0.05, 40.0, 120)
    if st is not None and len(st["m"]) > 100:
        Rcyl = np.hypot(st["x"][:, 0], st["x"][:, 1])
        q["M_star"] = st["m"].sum()
        q["M_star_30"] = st["m"][st["r"] < 30].sum()
        inz = np.abs(st["x"][:, 2]) < 3.0
        mR, _ = np.histogram(Rcyl[inz], bins=grid.edges, weights=st["m"][inz])
        sig = mR / grid.area
        q["Sigma_star"] = sig
        q["Rd_star"] = F.disk_scale_length_fit(grid, sig)
        o = np.argsort(st["r"][st["r"] < 30]); mm = np.cumsum(st["m"][st["r"] < 30][o])
        q["r_half_star"] = np.interp(0.5 * mm[-1], mm, st["r"][st["r"] < 30][o])
        ring = (Rcyl > R0 - 1) & (Rcyl < R0 + 1)
        if ring.sum() > 200:
            z = np.abs(st["x"][ring, 2]); zb = np.linspace(0, 3, 61)
            vol = np.pi * ((R0 + 1) ** 2 - (R0 - 1) ** 2) * 2 * np.diff(zb)
            rho, _ = np.histogram(z, bins=zb, weights=st["m"][ring]); rho = rho / vol
            zc = 0.5 * (zb[1:] + zb[:-1])
            try:
                q["h_thin"], q["h_thick"], q["f_thick"] = F.two_exponential_fit(zc, rho)
            except Exception:
                q["h_thin"] = q["h_thick"] = q["f_thick"] = np.nan
            q["sigz_R0"] = np.std(st["v"][ring, 2])
            age = s["t"] - st["tb"][ring]
            q["sigz_age"] = [(a0, a1, float(np.std(st["v"][ring, 2][(age >= a0) & (age < a1)])) if ((age >= a0) & (age < a1)).sum() > 30 else np.nan)
                             for a0, a1 in [(0, 0.5), (0.5, 1), (1, 2), (2, 3), (3, 5), (5, 7.5), (7.5, 10)]]
    gR = np.hypot(g["x"][cold, 0], g["x"][cold, 1]); gz = np.abs(g["x"][cold, 2]) < 3.0
    mR, _ = np.histogram(gR[gz], bins=grid.edges, weights=g["m"][cold][gz]); q["Sigma_cold"] = mR / grid.area
    q["R_grid"] = grid.r
    if do_vc:
        X = np.concatenate([s[k]["x"] for k in ("gas", "dm", "star") if s[k] is not None])
        M = np.concatenate([s[k]["m"] for k in ("gas", "dm", "star") if s[k] is not None])
        q["Vc"] = vc_direct(X, M, eps)
        # per-component contributions (squares add)
        for k in ("gas", "dm", "star"):
            if s[k] is not None:
                q["Vc_" + k] = vc_direct(s[k]["x"], s[k]["m"], eps)
    # maps
    mp = {}
    parts = {"dm": (dm["x"], dm["m"]), "hot": (g["x"][~cold], g["m"][~cold]), "gas": (g["x"][cold], g["m"][cold])}
    if st is not None:
        parts["star"] = (st["x"], st["m"])
    for k, (x, m) in parts.items():
        mp[f"face_{k}"] = maps(x, m, BOX_D, NPIX)
        mp[f"edge_{k}"] = maps(x, m, BOX_D, NPIX, axes=(0, 2), ny=NPIX_EZ, ybox=BOX_EZ)
        mp[f"halo_{k}"] = maps(x, m, BOX_H, NPIX, axes=(0, 2), sigma_px=1.5)
    mp = {k: np.log10(np.maximum(v, 1e-3)).astype(np.float16) for k, v in mp.items()}
    return q, mp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="ref")
    ap.add_argument("--run", default="full")
    ap.add_argument("--vc-every", type=int, default=8)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--keep-every", type=int, default=10)
    a = ap.parse_args()
    rdir = ROOT / "nbody" / "run" / a.res
    meta = json.loads((rdir / "ics_metadata.json").read_text())
    wdir = rdir / a.run
    snapdir = wdir / "snaps"
    red = wdir / "reduced"; red.mkdir(exist_ok=True)
    done = set(p.stem for p in red.glob("q_*.npz"))
    t0 = time.time()
    while True:
        snaps = sorted(snapdir.glob("snap_*.hdf5"))
        running = a.watch and not re.search(r"main: done", (wdir / "swift.log").read_text()[-2000:])
        todo = [p for p in snaps if f"q_{p.stem[5:]}" not in done]
        if running and todo:
            todo = todo[:-1]                    # the newest file may still be being written
        for p in todo:
            i = int(p.stem[5:])
            q, mp = process(p, meta["eps_kpc"], meta["R200c"], do_vc=(i % a.vc_every == 0))
            np.savez_compressed(red / f"q_{p.stem[5:]}.npz", **{k: np.asarray(v, dtype=object if k == "sigz_age" else None) for k, v in q.items()})
            np.savez_compressed(red / f"maps_{p.stem[5:]}.npz", **mp)
            done.add(f"q_{p.stem[5:]}")
            print(f"{p.name}: t = {q['t']:.3f} Gyr  M* = {q.get('M_star', 0):.3e}  Rd = {q.get('Rd_star', np.nan):.2f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
            if a.watch and i % a.keep_every != 0:
                os.remove(p)
        if not running:
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
