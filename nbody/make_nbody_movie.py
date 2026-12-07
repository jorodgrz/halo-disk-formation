"""Render the N-body + hydro disk movie: a 4K (3840x2160) MP4 with two panels, face-on (left) and edge-on
(right). The only overlays are the time t (Gyr since the start of cooling; the isolated run has no redshift) and a
10 kpc scale bar per panel. No axes, titles or graphs.

What is shown. Each pixel is the projected baryonic surface density Sigma = Sigma_gas + Sigma_star
[Msun kpc^-2] of the SWIFT particles, on one fixed logarithmic colour scale for every frame (LOG_LO to LOG_HI below).
Both panels span +-HALF kpc around the centre, at the same scale, so a pixel is 2*HALF/1920 kpc.
  - Smoothing. Each particle is spread with the projected Wendland C2 kernel (the kernel SWIFT's SPHENIX build uses).
    The support is H = gamma h, with gamma = 1.936492 (Dehnen & Aly 2012, Table 1, C2 in 3D), and h is the
    snapshot's SmoothingLengths for gas and for stars (SWIFT computes star h from 48 neighbours). Each stamp is
    normalised to the particle mass, so mass is conserved to round-off. Particles with H > 16 px are deposited on
    a coarser grid and upsampled. That changes only the sampling of features already smoother than 16 px.
  - Frame. The centre and disk axis come from nbody/analyze.py (shrinking spheres, and the angular momentum of
    stars + cold gas within 20 kpc). They are smoothed over GAUSS_SNAPS snapshots so that particle noise does not
    jitter the camera.
  - Time interpolation. Snapshots are 25 Myr apart. Between snapshots A and B each particle (matched by
    ParticleID, which SWIFT keeps when gas turns into a star) is placed by cubic Hermite interpolation of its
    simulated positions and velocities at A and B. This is a display interpolation, used only to show rotation
    smoothly. It is not a new simulation step. Every PER_SNAP-th frame is an actual snapshot.
What is not on the frame. The frame shows only t and a scale bar. The full caption ("isolated halo, not
cosmological", colour scale, method) is written next to the movie as
outputs/nbody/nbody_disk_<res>_caption.md, and the settings go into outputs/run_metadata.json under "nbody_movie".

Usage: .venv/bin/python nbody/make_nbody_movie.py --res ref [--per-snap 4 --fps 30 --workers 6] [--still 2.5 10]
"""
import sys, json, pathlib, argparse, subprocess, time, datetime
import numpy as np
import h5py
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter1d, zoom

ROOT = pathlib.Path(__file__).resolve().parents[1]
TU_GYR = 3.08567758e16 / 3.15576e16          # SWIFT internal time unit kpc/(km/s) in Gyr
UM = 1e10                                    # internal mass unit, Msun
GAMMA_C2 = 1.936492                          # Dehnen & Aly 2012 Table 1: H/h for Wendland C2, 3D
NPIX = 1920                                  # each panel is NPIX x NPIX
W, Hh = 3840, 2160                           # frame size (4K UHD)
HALF = 25.0                                  # kpc, half-width of each panel
LOG_LO, LOG_HI = 6.5, 9.2                    # log10 Sigma [Msun/kpc^2] mapped to black .. white (fixed, all frames)
GAUSS_SNAPS = 4.0                            # disk-axis smoothing (snapshots, 1 sigma = 100 Myr); centre uses 1 snapshot
MAXW = 16                                    # max stamp half-width in pixels at any grid level
MAXL = 7                                     # coarsest level: NPIX / 2^7 = 15 px (NPIX must divide by 2^MAXL)

# black -> deep red -> red -> orange -> pale yellow; luminance rises monotonically (checked in _cmap)
_STOPS = [(0.00, "#000000"), (0.18, "#2a0202"), (0.40, "#7a0a04"), (0.60, "#c42a0a"),
          (0.78, "#f0701c"), (0.92, "#ffc070"), (1.00, "#fff4e0")]


def _cmap():
    import matplotlib.colors as mc
    pos = np.array([p for p, _ in _STOPS]); rgb = np.array([mc.to_rgb(c) for _, c in _STOPS])
    x = np.linspace(0, 1, 1024)
    lut = np.stack([np.interp(x, pos, rgb[:, k]) for k in range(3)], axis=1)
    lum = lut @ np.array([0.2126, 0.7152, 0.0722])
    assert np.all(np.diff(lum) >= -1e-9), "colormap luminance must be monotonic"
    return (lut * 255 + 0.5).astype(np.uint8)


LUT = _cmap()


def _projected_c2(n=512):
    """F(q) = int W_C2(sqrt(q^2 + s^2)) ds, for H = 1 and q in [0, 1], normalised so that int F 2 pi q dq = 1."""
    q = np.linspace(0, 1, n)
    s = np.linspace(0, 1, 2001)
    r = np.sqrt(q[:, None] ** 2 + s[None, :] ** 2)
    w = np.where(r < 1, (1 - r) ** 4 * (1 + 4 * r), 0.0)
    F = 2 * np.trapezoid(w, s, axis=1)
    F /= np.trapezoid(F * 2 * np.pi * q, q)
    return q, F


KQ, KF = _projected_c2()


def splat(u, v, m, H, half=HALF, npix=NPIX):
    """Sigma map [Msun/kpc^2] on an npix^2 grid spanning [-half, half]^2, for particles at (u, v) with mass m
    and kernel support H (kpc). The result is indexed [v, u]."""
    dp = 2 * half / npix
    Hp = H / dp
    inside = (np.abs(u) < half + H) & (np.abs(v) < half + H)
    u, v, m, Hp = u[inside], v[inside], m[inside], Hp[inside]
    out = np.zeros((npix, npix))
    # point-like particles (H < 1 px): cloud-in-cell deposit
    pt = Hp < 1.0
    if pt.any():
        fx = (u[pt] + half) / dp - 0.5; fy = (v[pt] + half) / dp - 0.5
        ix = np.floor(fx).astype(int); iy = np.floor(fy).astype(int); dx = fx - ix; dy = fy - iy
        for ox, oy, wt in [(0, 0, (1 - dx) * (1 - dy)), (1, 0, dx * (1 - dy)), (0, 1, (1 - dx) * dy), (1, 1, dx * dy)]:
            jx, jy = ix + ox, iy + oy
            ok = (jx >= 0) & (jx < npix) & (jy >= 0) & (jy < npix)
            out += np.bincount((jy * npix + jx)[ok], weights=(m[pt] * wt)[ok], minlength=npix * npix).reshape(npix, npix)
        out /= dp * dp
    big = ~pt
    maxl = max(L for L in range(MAXL + 1) if npix % (1 << L) == 0)      # coarse grids must tile npix exactly
    level = np.clip(np.ceil(np.log2(np.maximum(Hp, 1) / MAXW)), 0, maxl).astype(int)
    for L in np.unique(level[big]):
        n = npix >> L; d = dp * (1 << L)
        grid = np.zeros(n * n)
        selL = big & (level == L)
        hp = Hp[selL] / (1 << L)
        wpx = np.ceil(hp).astype(int)
        for w in np.unique(wpx):
            s = np.flatnonzero(wpx == w)
            idx = np.flatnonzero(selL)[s]
            off = np.arange(-w, w + 1)
            for c0 in range(0, len(idx), max(1, 400000 // (2 * w + 1) ** 2)):
                ii = idx[c0:c0 + max(1, 400000 // (2 * w + 1) ** 2)]
                fx = (u[ii] + half) / d - 0.5; fy = (v[ii] + half) / d - 0.5
                cx = np.rint(fx).astype(int); cy = np.rint(fy).astype(int)
                px = cx[:, None, None] + off[None, None, :]; py = cy[:, None, None] + off[None, :, None]
                rr = np.hypot(px - fx[:, None, None], py - fy[:, None, None]) / (Hp[ii] / (1 << L))[:, None, None]
                wt = np.interp(rr, KQ, KF, right=0.0)
                norm = wt.sum(axis=(1, 2))
                good = norm > 0
                wt = wt[good] * (m[ii][good] / norm[good])[:, None, None]
                px, py = np.broadcast_to(px, rr.shape)[good], np.broadcast_to(py, rr.shape)[good]
                ok = (px >= 0) & (px < n) & (py >= 0) & (py < n)
                grid += np.bincount((py * n + px)[ok], weights=wt[ok], minlength=n * n)
        grid = grid.reshape(n, n) / (d * d)
        out += grid if L == 0 else zoom(grid, 1 << L, order=1, grid_mode=True, mode="nearest")
    return out


def load_baryons(fn):
    """IDs, positions [kpc, box frame], velocities [km/s], masses [Msun], kernel supports H [kpc] of gas + stars."""
    with h5py.File(fn, "r") as f:
        box = float(np.ravel(f["Header"].attrs["BoxSize"])[0])
        t = float(np.ravel(f["Header"].attrs["Time"])[0]) * TU_GYR
        parts = [f[pt] for pt in ("PartType0", "PartType4") if pt in f and f[pt]["Masses"].shape[0] > 0]
        cat = lambda k: np.concatenate([g[k][:] for g in parts])
        ids = cat("ParticleIDs")
        x = cat("Coordinates").astype(np.float64) - box / 2
        v = cat("Velocities").astype(np.float64)
        m = cat("Masses").astype(np.float64) * UM
        H = cat("SmoothingLengths").astype(np.float64) * GAMMA_C2
    o = np.argsort(ids)
    return dict(t=t, ids=ids[o], x=x[o], v=v[o], m=m[o], H=H[o])


def camera(run):
    """Per-snapshot centre (box frame) and disk axis, smoothed in time. The centre is the baryonic (gas + star)
    density peak, found by shrinking spheres from 10 kpc down to 0.5 kpc around analyze.py's all-particle centre.
    The axis is analyze.py's L_dir. The result is cached in reduced/camera.npz."""
    from analyze import rotation_to_z
    n = len(list((run / "reduced").glob("q_*.npz")))
    cache = run / "reduced" / "camera.npz"
    if cache.exists() and len(np.load(cache)["t"]) == n:
        z = np.load(cache); t, c, L = z["t"], z["c"], z["L"]
    else:
        q = [np.load(run / "reduced" / f"q_{i:04d}.npz", allow_pickle=True) for i in range(n)]
        t = np.array([float(r["t"]) for r in q])
        L = np.array([r["L_dir"] for r in q], dtype=float)
        c = np.array([r["centre"] for r in q], dtype=float)
        for i in range(n):
            B = load_baryons(run / "snaps" / f"snap_{i:04d}.hdf5")
            r = 10.0
            while r > 0.5:
                s = np.sum((B["x"] - c[i]) ** 2, axis=1) < r * r
                if s.sum() < 100:
                    break
                c[i] = np.average(B["x"][s], axis=0, weights=B["m"][s]); r *= 0.85
        np.savez(cache, t=t, c=c, L=L)
    L = L.copy()
    for i in range(1, len(L)):                                  # keep a consistent sense of rotation
        if np.dot(L[i], L[i - 1]) < 0:
            L[i] = -L[i]
    c = gaussian_filter1d(c, 1.0, axis=0, mode="nearest")      # 1 snapshot (25 Myr): removes jitter, no lag
    L = gaussian_filter1d(L, GAUSS_SNAPS, axis=0, mode="nearest")
    L /= np.linalg.norm(L, axis=1)[:, None]
    return t, c, L, rotation_to_z


def render_pair(args):
    """All frames between snapshots i and i+1 (w = k / per_snap, k = 0..per_snap-1), or the single snapshot i."""
    snapdir, i, ws, cam = args
    tc, cc, Lc, rot = cam
    A = load_baryons(snapdir / f"snap_{i:04d}.hdf5")
    B = load_baryons(snapdir / f"snap_{i + 1:04d}.hdf5") if any(w > 0 for w in ws) else A
    if not np.array_equal(A["ids"], B["ids"]):
        # SWIFT deletes particles that leave the non-periodic box (|x| > box/2 ~ 600 kpc): unbound EAGLE winds.
        # They are far outside the +-HALF kpc view, so only particles in both snapshots are used.
        _, ia, ib = np.intersect1d(A["ids"], B["ids"], assume_unique=True, return_indices=True)
        A = {k: (v[ia] if k != "t" else v) for k, v in A.items()}
        B = {k: (v[ib] if k != "t" else v) for k, v in B.items()}
    dt = (B["t"] - A["t"]) / TU_GYR                                     # internal time units (kpc / (km/s))
    frames = []
    for w in ws:
        h00, h10, h01, h11 = 2 * w**3 - 3 * w**2 + 1, w**3 - 2 * w**2 + w, -2 * w**3 + 3 * w**2, w**3 - w**2
        x = h00 * A["x"] + h10 * dt * A["v"] + h01 * B["x"] + h11 * dt * B["v"] if w > 0 else A["x"]
        m = (1 - w) * A["m"] + w * B["m"]; H = (1 - w) * A["H"] + w * B["H"]
        tn = A["t"] + w * (B["t"] - A["t"])
        c = np.array([np.interp(tn, tc, cc[:, k]) for k in range(3)])
        Ld = np.array([np.interp(tn, tc, Lc[:, k]) for k in range(3)])
        R = rot(Ld)
        xr = (x - c) @ R.T
        face = splat(xr[:, 0], xr[:, 1], m, H)
        edge = splat(xr[:, 0], xr[:, 2], m, H)
        frames.append(compose(face, edge, tn))
    return frames


def to_rgb(sig):
    s = np.clip((np.log10(np.maximum(sig, 1e-30)) - LOG_LO) / (LOG_HI - LOG_LO), 0, 1)
    return LUT[(s * (len(LUT) - 1)).astype(int)]


SCALEBAR_KPC = 10.0                          # length of the scale bar drawn on each panel
OVERLAY_RGB = (235, 235, 235)


def _font(px):
    from PIL import ImageFont
    import matplotlib.font_manager as fm
    return ImageFont.truetype(fm.findfont(fm.FontProperties(family="DejaVu Sans")), px)


def overlay(img, tn):
    """Time stamp (top-left, in the letterbox) and a SCALEBAR_KPC scale bar in the lower-left of each panel.
    t is the time since the hot halo starts to cool; the run has no redshift (isolated halo)."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(img); d = ImageDraw.Draw(im)
    y0 = (Hh - NPIX) // 2
    d.text((48, y0 // 2), f"t = {tn:.2f} Gyr", font=_font(64), fill=OVERLAY_RGB, anchor="lm")
    L = int(round(SCALEBAR_KPC / (2 * HALF) * NPIX)); th = 8; f = _font(46)
    for x0 in (0, NPIX):
        xb, yb = x0 + 72, y0 + NPIX - 80
        d.rectangle([xb, yb, xb + L, yb + th], fill=OVERLAY_RGB)
        d.text((xb + L / 2, yb - 14), f"{SCALEBAR_KPC:.0f} kpc", font=f, fill=OVERLAY_RGB, anchor="mb")
    return np.asarray(im)


def compose(face, edge, tn=None):
    img = np.zeros((Hh, W, 3), np.uint8)
    y0 = (Hh - NPIX) // 2
    img[y0:y0 + NPIX, 0:NPIX] = to_rgb(face)[::-1]               # [::-1]: +y up on screen
    img[y0:y0 + NPIX, NPIX:2 * NPIX] = to_rgb(edge)[::-1]
    return overlay(img, tn) if tn is not None else img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="ref")
    ap.add_argument("--run", default="full")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--per-snap", type=int, default=4)
    ap.add_argument("--hold", type=float, default=2.0, help="seconds to hold the last frame")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--still", type=float, nargs="*", default=[], help="write PNG stills at these t [Gyr] instead")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "nbody"))
    run = ROOT / "nbody" / "run" / a.res / a.run
    snapdir = run / "snaps"
    nsnap = len(list((run / "reduced").glob("q_*.npz")))
    for i in range(nsnap):
        assert (snapdir / f"snap_{i:04d}.hdf5").exists(), f"snapshot {i} missing (movie needs every snapshot)"
    cam = camera(run)
    t = cam[0]
    out = ROOT / "outputs" / "nbody"; out.mkdir(parents=True, exist_ok=True)
    if a.still:
        import matplotlib.pyplot as plt
        for s in a.still:
            i = int(np.argmin(np.abs(t - s)))
            img = render_pair((snapdir, i, [0.0], cam))[0]
            fn = out / f"nbody_disk_still_{a.res}_t{t[i]:.1f}.png"; plt.imsave(fn, img); print("wrote", fn)
        return
    mp4 = out / f"nbody_disk_{a.res}.mp4"
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{Hh}",
                             "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
                             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)], stdin=subprocess.PIPE)
    jobs = [(snapdir, i, [k / a.per_snap for k in range(a.per_snap)], cam) for i in range(nsnap - 1)]
    jobs.append((snapdir, nsnap - 1, [0.0], cam))
    t0, nf = time.time(), 0
    with Pool(a.workers) as pool:
        for frames in pool.imap(render_pair, jobs):
            for img in frames:
                proc.stdin.write(img.tobytes()); nf += 1
            if nf % 80 == 0:
                print(f"frame {nf}  ({time.time() - t0:.0f}s)", flush=True)
    for _ in range(int(a.hold * a.fps)):
        proc.stdin.write(img.tobytes()); nf += 1
    proc.stdin.close(); proc.wait()
    print("wrote", mp4, nf, "frames")
    settings = dict(file=str(mp4.relative_to(ROOT)), frame=f"{W}x{Hh}", fps=a.fps, per_snap=a.per_snap, frames=nf,
                    t_end_gyr=float(t[-1]), panel_half_width_kpc=HALF, pixel_kpc=2 * HALF / NPIX,
                    quantity="projected baryonic surface density, gas + stars [Msun/kpc^2]",
                    log10_sigma_range=[LOG_LO, LOG_HI], kernel="Wendland C2, H = 1.936492 h (Dehnen & Aly 2012 Table 1)",
                    interpolation="cubic Hermite in simulated x and v between 25-Myr snapshots (display only)",
                    camera_smoothing_snaps=GAUSS_SNAPS, rendered=datetime.datetime.now().isoformat(timespec="seconds"))
    md = ROOT / "outputs" / "run_metadata.json"
    meta = json.loads(md.read_text()) if md.exists() else {}
    meta["nbody_movie"] = settings
    md.write_text(json.dumps(meta, indent=1))
    (out / f"nbody_disk_{a.res}_caption.md").write_text(
        f"# {mp4.name}: caption (the frame shows only the time t and a {SCALEBAR_KPC:.0f} kpc scale bar per panel)\n\n"
        "SWIFT N-body + SPH (SPHENIX) run with EAGLE subgrid physics (Schaye+15). This is an isolated Milky-Way-mass halo "
        "(M200c = 1.1e12 Msun), not a cosmological simulation. t = 0 is when the rotating hot gas halo starts to cool. "
        "There is no AGN, no accretion and no mergers. The run has no redshift, so only t is shown.\n\n"
        f"Left: face-on. Right: edge-on. Each panel is {2 * HALF:.0f} x {2 * HALF:.0f} kpc. The movie runs from t = 0 to {t[-1]:.2f} Gyr, "
        f"at {a.per_snap} frames per 25 Myr snapshot.\n\n"
        f"Colour: log10 of the projected baryonic (gas + star) surface density, {LOG_LO} (black) to {LOG_HI} (white) "
        "in Msun/kpc^2. The scale is the same in every frame. Particles are smoothed with the projected Wendland C2 kernel at their SWIFT "
        "smoothing lengths. Frames between snapshots use cubic Hermite interpolation of the simulated positions and "
        "velocities (a display interpolation). The camera follows the centre and the disk spin axis, smoothed over "
        f"{GAUSS_SNAPS * 25:.0f} Myr.\n\nDiagnostics and validation: outputs/nbody/validation_nbody.md.\n")


if __name__ == "__main__":
    main()
