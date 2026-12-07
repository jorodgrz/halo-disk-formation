"""Tests of the N-body initial conditions (nbody/nbcore/isolated.py) against analytic expectations."""
import numpy as np
import pytest
from nbcore import isolated as I, halo as H
from nbcore.params import G_KPC

M200 = 1.1e12
R200 = float(H.r200c(M200, 0.0)); V200 = float(H.v200c(M200, 0.0)); C = float(H.c200c_dutton_maccio(M200, 0.0))
FB = 0.1581


@pytest.fixture(scope="module")
def ics():
    m_gas = 2e6
    return I.build(M200, R200, C, FB, 0.035, V200, m_gas, m_gas * (1 - FB) / FB, seed=3)


@pytest.mark.parametrize("c", [5.0, 8.28, 12.0])
def test_eddington_df_positive_and_reproduces_density(c):
    p = I.Profile(M200, R200, c, FB)
    E, f = p.eddington()
    assert f.min() >= 0
    rr = np.logspace(np.log10(1e-3 * p.rs), np.log10(p.R200), 15)
    rec = p.density_from_df(E, f, rr)
    assert np.max(np.abs(rec / ((1 - FB) * p.rho_total(rr)) - 1)) < 1e-3


def test_truncation_continuous_slope():
    """Kazantzidis+04 Eq. 3: rho and d ln rho / d ln r are continuous at R200."""
    p = I.Profile(M200, R200, C, FB)
    r = R200 * np.array([1 - 1e-6, 1 + 1e-6])
    rho = p.rho_total(r)
    assert abs(rho[1] / rho[0] - 1) < 1e-4
    lr = np.log(R200 * np.array([0.999, 1.0, 1.001]))
    s = np.gradient(np.log(p.rho_total(np.exp(lr))), lr)
    assert abs(s[0] - s[2]) < 2e-2


def test_mass_normalization():
    p = I.Profile(M200, R200, C, FB)
    assert abs(np.interp(R200, p.r, p.M) / M200 - 1) < 1e-6


def test_hydrostatic_equilibrium():
    """Kaufmann+07 Eq. 1 <=> dP/dr = -rho_g G M/r^2."""
    p = I.Profile(M200, R200, C, FB)
    rho_g = FB * p.rho
    P = (2 / 3) * rho_g * p.gas_u()
    sel = (p.r > 0.01 * p.rs) & (p.r < p.R200)
    ratio = np.gradient(P, p.r)[sel] / (-rho_g[sel] * G_KPC * p.M[sel] / p.r[sel] ** 2)
    assert np.max(np.abs(ratio - 1)) < 2e-3


def test_sampled_dm_matches_isotropic_jeans(ics):
    """Sampled DM radial dispersion = isotropic Jeans sigma^2 = (1/rho) int rho G M/r^2 dr (within noise)."""
    p = ics["prof"]
    x, v = ics["x_dm"], ics["v_dm"]
    r = np.linalg.norm(x, axis=1)
    vr = np.sum(x * v, axis=1) / r
    # isotropic Jeans: sigma_r^2 = (2/3) u (same integral as the gas)
    s2 = (2 / 3) * p.gas_u()
    edges = np.logspace(np.log10(2.0), np.log10(R200), 9)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (r > lo) & (r < hi)
        n = m.sum()
        assert n > 200
        model = np.interp(np.sqrt(lo * hi), p.r, s2)
        meas = np.mean(vr[m] ** 2)
        assert abs(meas / model - 1) < 4 * np.sqrt(2 / n) + 0.03, (lo, hi, meas, model)
    # isotropy: <v_t^2> = 2 <v_r^2>
    m = (r > 5) & (r < 100)
    vt2 = np.sum(v[m] ** 2, axis=1) - vr[m] ** 2
    assert abs(np.mean(vt2) / (2 * np.mean(vr[m] ** 2)) - 1) < 0.03


def test_sampled_mass_profile(ics):
    r = np.linalg.norm(ics["x_dm"], axis=1)
    M_in = np.sum(ics["m_dm"][r < R200]) + np.sum(ics["m_gas"][np.linalg.norm(ics["x_gas"], axis=1) < R200])
    assert abs(M_in / M200 - 1) < 0.01


def test_gas_spin_normalization(ics):
    """<j_z> of gas inside R200 = sqrt2 lambda' V200 R200 (Bullock+01 Eq. 5)."""
    x, v = ics["x_gas"], ics["v_gas"]
    r = np.linalg.norm(x, axis=1)
    m = r < R200
    jz = x[m, 0] * v[m, 1] - x[m, 1] * v[m, 0]
    assert abs(np.mean(jz) / (np.sqrt(2) * 0.035 * V200 * R200) - 1) < 0.03


def test_hydrostatic_with_rotation():
    """dP/dr = -rho_g [G M/r^2 - (2/3) Omega^2 r] for the rotating gas actually used in the ICs."""
    p = I.Profile(M200, R200, C, FB)
    A = p.rotation_amplitude(0.035, V200)
    rho_g = FB * p.rho
    P = (2 / 3) * rho_g * p.gas_u(A)
    Om = I.omega(A, p.r)
    geff = G_KPC * p.M / p.r**2 - (2 / 3) * Om**2 * p.r
    sel = (p.r > 0.01 * p.rs) & (p.r < p.R200)
    assert np.max(np.abs(np.gradient(P, p.r)[sel] / (-rho_g[sel] * geff[sel]) - 1)) < 2e-3
    # the correction lowers T by the order of (v_phi/V_c)^2 (a few per cent)
    d = 1 - p.gas_u(A) / p.gas_u()
    sel2 = (p.r > 3) & (p.r < p.R200)
    assert 0.005 < np.median(d[sel2]) < 0.06


def test_rotation_small_vs_pressure_support(ics):
    """The hydrostatic T neglects rotation. (v_phi,max/V_c)^2 < 5% beyond 3 kpc, rising to about 10% at 1 kpc
    (0.4% of the gas mass). The gas-mass-weighted mean is < 3%."""
    p = ics["prof"]
    r = np.logspace(np.log10(3.0), np.log10(R200), 30)
    ratio = lambda rr: (I.omega(ics["A"], rr) * rr) ** 2 / (G_KPC * np.interp(rr, p.r, p.M) / rr)
    assert np.max(ratio(r)) < 0.05
    rg = np.linalg.norm(ics["x_gas"], axis=1)
    rg = rg[rg < R200]
    assert np.mean(ratio(rg)) < 0.03
    assert np.mean(rg < 3.0) < 0.006


def test_softened_mass():
    """SWIFT's Wendland-C2 softening (Schaller+24): kernel normalized; softened M(<r) -> Newtonian for r >> H;
    reduced in the centre."""
    q = np.linspace(0, 2.1, 20001)
    assert abs(np.trapezoid(4 * np.pi * q**2 * I.wendland_c2(q, 2.1), q) - 1) < 1e-6
    p = I.Profile(M200, R200, C, FB)
    Ms = p.softened_mass(0.7)
    big = (p.r > 20) & (p.r < 50)
    assert np.max(np.abs(Ms[big] / p.M[big] - 1)) < 2e-3
    assert np.interp(1.0, p.r, Ms) < np.interp(1.0, p.r, p.M)
