"""Dark-matter halo: NFW structure and concentration.

Halo mass definition throughout: M200c (mean density 200 rho_crit(z)).
"""
import warnings
import numpy as np

from . import cosmology as cosmo
from .params import G_KPC


# --------------------------------------------------------------------------
# Spherical-overdensity quantities
# --------------------------------------------------------------------------
def r200c(M, z):
    """R200c in kpc (physical)."""
    return (3.0 * M / (4.0 * np.pi * 200.0 * cosmo.rho_crit(z))) ** (1.0 / 3.0)


def v200c(M, z):
    return np.sqrt(G_KPC * M / r200c(M, z))


# --------------------------------------------------------------------------
# Concentration: Dutton & Maccio (2014), MNRAS 441, 3359, Eqs. 10-11 (NFW, Delta = 200c, Planck)
#   log10 c200 = a + b log10(M200 / [1e12 h^-1 Msun])
#   b = -0.101 + 0.026 z ;  a = 0.520 + (0.905 - 0.520) exp(-0.617 z^1.21)
# Valid for 0 <= z <= 5.
# --------------------------------------------------------------------------
def c200c_dutton_maccio(M, z):
    if np.any(np.asarray(z) > 5.0 + 1e-9):
        warnings.warn("Dutton & Maccio (2014) c(M,z) extrapolated beyond z = 5")
    b = -0.101 + 0.026 * z
    a = 0.520 + (0.905 - 0.520) * np.exp(-0.617 * z**1.21)
    return 10 ** (a + b * np.log10(M * cosmo.h / 1e12))


# --------------------------------------------------------------------------
# NFW profile (Navarro, Frenk & White 1996, 1997)
# --------------------------------------------------------------------------
def _mu(x):
    return np.log1p(x) - x / (1.0 + x)


def nfw_mass(r, M200, R200, c):
    """Enclosed mass M(<r) of an NFW halo normalized to M(<R200) = M200 (extends beyond R200)."""
    x = np.asarray(r) / (R200 / c)
    return M200 * _mu(x) / _mu(c)


def nfw_vcirc(r, M200, R200, c):
    return np.sqrt(G_KPC * nfw_mass(r, M200, R200, c) / np.asarray(r))


def nfw_sample_radii(q, R200, c):
    """Inverse-CDF sampling: radius enclosing mass fraction q of M(<R200)."""

    q = np.atleast_1d(q)
    target = q * _mu(c)
    xg = np.logspace(-4, np.log10(c), 4000)
    mug = _mu(xg)
    x = np.interp(target, mug, xg)
    return x * R200 / c
