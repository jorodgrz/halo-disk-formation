"""Tests for the controlled-experiment machinery: DM supersampling (make_ics --dm-supersample), the diagnostic
no-conduction switch (run_swift --no-conduction) and the robustness classification (nbody/robustness.py)."""
import sys
import numpy as np
import pytest
from astropy.cosmology import Planck18

from nbcore import isolated as I, halo as H
from nbcore.params import M200C, SPIN_LAMBDA
import make_ics as MI
import run_swift as RS

M = M200C
R200 = float(H.r200c(M, 0.0)); V200 = float(H.v200c(M, 0.0)); C = float(H.c200c_dutton_maccio(M, 0.0))
FB = float(Planck18.Ob0 / Planck18.Om0)
MG = 1.45e7                     # 'test' resolution of make_ics (Ref with 8x mass): fast
MD = MG * (1 - FB) / FB


@pytest.fixture(scope="module")
def ics():
    return {k: I.build(M, R200, C, FB, SPIN_LAMBDA, V200, MG, MD / k, seed=7, eps_plummer=1.4) for k in (1, 4)}


def test_supersample_mass_and_count(ics):
    d1, d4 = ics[1], ics[4]
    assert abs(d4["m_dm"].sum() / d1["m_dm"].sum() - 1) < 1e-4          # same total DM mass
    assert abs(len(d4["m_dm"]) - 4 * len(d1["m_dm"])) <= 2               # 4x the particles (rounding)
    assert np.allclose(d4["m_dm"], MD / 4)
    assert len(d4["m_gas"]) == len(d1["m_gas"]) and np.allclose(d4["m_gas"], d1["m_gas"])   # gas resolution unchanged


def test_supersample_same_halo(ics):
    """Both samples are drawn from the same NFW + Eddington DF: enclosed mass and velocity dispersion agree
    within 4 sigma of the combined Poisson noise at every radius."""
    d1, d4 = ics[1], ics[4]
    r1, r4 = np.linalg.norm(d1["x_dm"], axis=1), np.linalg.norm(d4["x_dm"], axis=1)
    for r in (10.0, 20.0, 50.0, 100.0, R200):
        n1, n4 = (r1 < r).sum(), (r4 < r).sum()
        m1, m4 = n1 * MD, n4 * MD / 4
        sig = np.sqrt(n1 * MD ** 2 + n4 * (MD / 4) ** 2)
        assert abs(m1 - m4) < 4 * sig, r
    for lo, hi in ((5, 20), (20, 60), (60, 200)):
        s1 = np.std(d1["v_dm"][(r1 > lo) & (r1 < hi)])
        s4 = np.std(d4["v_dm"][(r4 > lo) & (r4 < hi)])
        n = ((r1 > lo) & (r1 < hi)).sum()
        assert abs(s1 / s4 - 1) < 4 / np.sqrt(2 * n), (lo, hi)


def test_colibre_factor():
    assert MI.COLIBRE_DM_SUPERSAMPLE == 4


def test_no_conduction_switch():
    t = (RS.NB / "params_template.yml").read_text()
    out = RS.apply_no_conduction(t)
    blk = out.split("\nSPH:\n", 1)[1].split("\n\n", 1)[0]
    for k in ("diffusion_alpha:", "diffusion_alpha_max:", "diffusion_beta:"):
        line = [ln for ln in blk.splitlines() if ln.strip().startswith(k)]
        assert len(line) == 1 and float(line[0].split(":")[1].split("#")[0]) == 0.0
    removed = "\n".join(ln for ln in out.splitlines() if "diffusion_" not in ln)
    assert removed == t.rstrip("\n") or removed + "\n" == t                 # nothing else changed
    with pytest.raises(AssertionError):
        RS.apply_no_conduction(out)                                         # refuses to apply twice


def test_no_conduction_refused_outside_adiabatic(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_swift.py", "--res", "ref", "--no-conduction", "--name", "_nonexistent"])
    with pytest.raises(SystemExit):
        RS.main()


# ---- robustness classification (nbody/robustness.py) -------------------------------------------------------
import robustness as RB


def test_seed_stats_uses_sample_std():
    m, s, n = RB.seed_stats([1.0, 2.0, 3.0])
    assert m == 2.0 and n == 3 and abs(s - 1.0) < 1e-12          # ddof = 1: std of (1,2,3) is exactly 1
    assert np.isnan(RB.seed_stats([1.0, np.nan])[1])              # fewer than 2 finite seeds -> no scatter


def test_compare_threshold():
    # sigma_D = 1 * sqrt(1 + 1/3) = 1.1547; 2 sigma_D = 2.309
    d, z, c = RB.compare(2.0 + 2.30, 2.0, 1.0, 3)
    assert c == "consistent" and abs(z - 2.30 / np.sqrt(4 / 3)) < 1e-12
    assert RB.compare(2.0 + 2.32, 2.0, 1.0, 3)[2] == "differs"
    assert RB.compare(2.0 - 2.32, 2.0, 1.0, 3)[2] == "differs"    # symmetric
    assert RB.compare(np.nan, 2.0, 1.0, 3)[2] == "n/a"


def test_classify():
    assert RB.classify("consistent", "consistent", False) == "robust"
    assert RB.classify("differs", "consistent", False) == "heating-sensitive"
    assert RB.classify("consistent", "differs", False) == "resolution-dependent"
    assert RB.classify("differs", "differs", False) == "heating-sensitive + resolution-dependent"
    assert RB.classify("consistent", "n/a", False) == "pending"
    assert RB.classify("consistent", "consistent", True) == "unresolved"   # unresolved overrides


def test_run_value_uses_common_grid():
    """A run sampled every 25 Myr and one sampled every 100 Myr give the same value for the same underlying signal."""
    def fake(dt):
        t = np.round(np.arange(0, 10.0 + 1e-9, dt), 4)
        return dict(rows=[dict(t=ti, Rd_star=1.0 + 0.1 * ti + (0.5 if (round(ti / 0.025) % 4) else 0.0)) for ti in t])
    v25, _, n25 = RB.run_value(fake(0.025), "Rd_star")
    v100, _, n100 = RB.run_value(fake(0.1), "Rd_star")
    assert n25 == n100 == 11 and abs(v25 - v100) < 1e-12
