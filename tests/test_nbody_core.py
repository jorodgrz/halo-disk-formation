"""Tests of nbody/nbcore (cosmology, halo, SHMR) and of the literature verification. Run: .venv/bin/python -m pytest -q"""
import pathlib, subprocess, sys
import numpy as np
import pytest

from nbcore import cosmology as cosmo
from nbcore import halo as H
from nbcore.fits import moster13_mstar, disk_scale_length_fit, RadialGrid

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_HAVE_TEXT = (_ROOT / "literature/text/schaye2015.pdf.txt").exists()


def test_rho_crit_today():
    # rho_crit,0 = 2.775e11 h^2 Msun/Mpc^3 = 277.5 h^2 Msun/kpc^3
    assert cosmo.rho_crit(0.0) == pytest.approx(277.5366 * cosmo.h**2, rel=1e-4)


def test_dutton_maccio_values():
    # z=0: c = 10^0.905 at M = 1e12 h^-1 Msun
    assert H.c200c_dutton_maccio(1e12 / cosmo.h, 0.0) == pytest.approx(10**0.905, rel=1e-12)


def test_nfw_normalization():
    M, z = 1e12, 0.0
    R, c = H.r200c(M, z), 10.0
    assert H.nfw_mass(R, M, R, c) == pytest.approx(M, rel=1e-12)
    # mean density inside R200c is 200 rho_crit
    assert M / (4 / 3 * np.pi * R**3) == pytest.approx(200 * cosmo.rho_crit(z), rel=1e-10)


def test_moster_values():
    # z=0 at M = M1: m/M = 2N/2 = N
    assert moster13_mstar(10**11.59, 0) / 10**11.59 == pytest.approx(0.0351, rel=1e-12)


def test_scale_length_fit_recovers_exponential():
    g = RadialGrid(0.05, 40.0, 120)
    assert disk_scale_length_fit(g, 1e9 * np.exp(-g.r / 3.3)) == pytest.approx(3.3, rel=1e-6)


@pytest.mark.skipif(not _HAVE_TEXT, reason="run scripts/fetch_literature.py first")
def test_every_claim_verified_in_pdf_and_html():
    r = subprocess.run([sys.executable, str(_ROOT / "scripts/verify_literature.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:]


@pytest.mark.skipif(not _HAVE_TEXT, reason="no texts")
def test_verifier_rejects_wrong_values():
    sys.path.insert(0, str(_ROOT / "scripts"))
    import verify_literature as V
    assert not V.find(["0.520+(0.906-0.520)"], V.text("dutton_maccio2014", "pdf"), 600)[0]
    assert not V.find(["A=1.516×10-4"], V.text("schaye2015", "pdf"), 600)[0]
    assert V.find(["A=1.515×10-4"], V.text("schaye2015", "pdf"), 600)[0]
