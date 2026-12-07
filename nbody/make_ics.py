"""Write SWIFT initial conditions for the isolated MW-mass halo + hot gas halo (see nbody/nbcore/isolated.py).

Halo: M200c = 1.1e12 Msun (params.py, Bland-Hawthorn & Gerhard 2016), z = 0 Planck18 R200c and V200c, and
c200c from Dutton & Maccio 2014. Gas: f_b = Omega_b/Omega_m, with spin lambda' = 0.035 (Bullock+01).
Resolution: EAGLE Table 2 of Schaye+2015, either 'recal' (L025N0752: m_g = 2.26e5, m_dm = 1.21e6 Msun,
eps = 0.35 pkpc) or 'ref' (L100N1504: m_g = 1.81e6, m_dm = 9.70e6, eps = 0.70 pkpc). Here m_dm is
set to m_g (1 - f_b)/f_b, so the DM:gas mass ratio is the Planck18 cosmic one, 5.324. EAGLE used the Planck 2013
cosmology (S15 Table 1: Omega_m = 0.307, Omega_b = 0.04825), so our m_dm is 0.67% (Ref) and 0.57% (Recal) below the
Table 2 values (computed 2026-12-05; corrects an earlier '0.2%' statement).

DM supersampling (--dm-supersample K, controlled numerical test; the default K = 1 is EAGLE):
the same DM halo is sampled with K times more particles of mass m_dm/K, with gas resolution unchanged.
Spurious collisional heating of stellar motions is "determined by the mass of dark matter halo particles" and
"largely insensitive to the stellar particle mass" (Ludlow et al. 2021, abstract), so lowering m_dm at fixed m_gas
isolates it. K = 4 is the COLIBRE choice: "dark matter is supersampled by a factor 4" (Schaye et al. 2026, abstract).
Note: the DM sample is drawn first from the same RNG stream, so K != 1 also changes the gas realization;
that part of the difference is measured by the seed-varied runs.

Usage: .venv/bin/python nbody/make_ics.py --res ref --dm-supersample 4 --name ref_dm4

Usage: .venv/bin/python nbody/make_ics.py --res recal
"""
import sys, json, argparse, pathlib
import numpy as np
import h5py

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "nbody"))
from nbcore import isolated as I, halo as H
from nbcore.params import M200C, SPIN_LAMBDA
from astropy.cosmology import Planck18

RES = {"recal": dict(m_gas=2.26e5, eps=0.35), "ref": dict(m_gas=1.81e6, eps=0.70),
       "test": dict(m_gas=1.45e7, eps=1.40)}   # 'test' = Ref with 8x mass and 2x eps (eps ∝ m^1/3), smoke tests only

UNIT_MASS = 1e10          # Msun (SWIFT internal unit, see params yml)
BOX_MIN_KPC = 10000.0     # kpc, minimum box side (see main)
COLIBRE_DM_SUPERSAMPLE = 4  # Schaye+2026 (COLIBRE) abstract: 'dark matter is supersampled by a factor 4'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="recal", choices=RES)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--name", default=None, help="output dir name under nbody/run (default: --res)")
    ap.add_argument("--dm-supersample", type=int, default=1,
                    help="K: K times more DM particles of mass m_dm/K (COLIBRE uses 4; Schaye+26). Default 1 = EAGLE")
    a = ap.parse_args()
    M200 = M200C
    R200 = float(H.r200c(M200, 0.0)); V200 = float(H.v200c(M200, 0.0)); c = float(H.c200c_dutton_maccio(M200, 0.0))
    f_b = float(Planck18.Ob0 / Planck18.Om0)
    assert a.dm_supersample >= 1
    m_gas = RES[a.res]["m_gas"]; m_dm = m_gas * (1 - f_b) / f_b / a.dm_supersample
    d = I.build(M200, R200, c, f_b, SPIN_LAMBDA, V200, m_gas, m_dm, seed=a.seed, eps_plummer=RES[a.res]["eps"])
    prof = d["prof"]
    # Non-periodic box: SWIFT deletes particles that leave it. Unbound EAGLE winds (200-500 km/s) travel 2-5 Mpc in
    # 10 Gyr, so a 2.2 r_max = 1.2 Mpc box lost 24% of the baryons in an earlier test run. [num] choice.
    box = max(2.2 * prof.r_max, BOX_MIN_KPC)
    out = ROOT / "nbody" / "run" / (a.name or a.res)
    out.mkdir(parents=True, exist_ok=True)
    ngas, ndm = len(d["m_gas"]), len(d["m_dm"])
    with h5py.File(out / "ics.hdf5", "w") as f:
        h = f.create_group("Header")
        h.attrs["BoxSize"] = [box] * 3
        h.attrs["NumPart_ThisFile"] = [ngas, ndm, 0, 0, 0, 0, 0]
        h.attrs["NumPart_Total"] = [ngas, ndm, 0, 0, 0, 0, 0]
        h.attrs["NumPart_Total_HighWord"] = [0] * 7
        h.attrs["MassTable"] = [0.0] * 7
        h.attrs["Flag_Entropy_ICs"] = 0
        h.attrs["NumFilesPerSnapshot"] = 1
        h.attrs["Dimension"] = 3
        h.attrs["Time"] = 0.0
        u = f.create_group("Units")
        u.attrs["Unit mass in cgs (U_M)"] = 1.98841e43
        u.attrs["Unit length in cgs (U_L)"] = 3.08567758e21
        u.attrs["Unit time in cgs (U_t)"] = 3.08567758e16
        u.attrs["Unit current in cgs (U_I)"] = 1.0
        u.attrs["Unit temperature in cgs (U_T)"] = 1.0
        g = f.create_group("PartType0")
        g["Coordinates"] = d["x_gas"] + box / 2
        g["Velocities"] = d["v_gas"].astype(np.float32)
        g["Masses"] = (d["m_gas"] / UNIT_MASS).astype(np.float32)
        g["ParticleIDs"] = np.arange(1, ngas + 1, dtype=np.int64)
        g["InternalEnergy"] = d["u_gas"].astype(np.float32)
        g["SmoothingLength"] = d["h_gas"].astype(np.float32)
        g = f.create_group("PartType1")
        g["Coordinates"] = d["x_dm"] + box / 2
        g["Velocities"] = d["v_dm"].astype(np.float32)
        g["Masses"] = (d["m_dm"] / UNIT_MASS).astype(np.float32)
        g["ParticleIDs"] = np.arange(ngas + 1, ngas + ndm + 1, dtype=np.int64)
    meta = dict(res=a.res, seed=a.seed, dm_supersample=a.dm_supersample, M200c=M200, R200c=R200, V200c=V200, c200c=c, f_b=f_b, spin=SPIN_LAMBDA,
                alpha_j=I.ALPHA_J, r_decay=prof.r_decay, r_max=prof.r_max, M_total=prof.M_total,
                m_gas=m_gas, m_dm=m_dm, N_gas=ngas, N_dm=ndm, eps_kpc=RES[a.res]["eps"], box_kpc=box,
                rotation_amplitude=d["A"], cosmology="Planck18 (astropy)", mass_definition="M200c")
    (out / "ics_metadata.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
