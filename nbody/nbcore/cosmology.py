"""Background cosmology: Planck 2018 (Planck Collaboration 2020, A&A 641, A6),
via astropy.cosmology.Planck18.  Internal units: Msun, kpc, Gyr, km/s.
"""
import numpy as np
from astropy.cosmology import Planck18 as COSMO
import astropy.units as u

from .params import G_KPC

H0_KMS_KPC = COSMO.H0.to(u.km / u.s / u.kpc).value
h = COSMO.h
OMEGA_M0 = COSMO.Om0
OMEGA_B0 = COSMO.Ob0
F_BARYON = OMEGA_B0 / OMEGA_M0   # cosmic baryon fraction


def E(z):
    """H(z)/H0 including radiation, as astropy computes it."""
    return COSMO.efunc(z)


def rho_crit(z):
    """Critical density in Msun / kpc^3: 3 H(z)^2 / (8 pi G)."""
    H = H0_KMS_KPC * E(z)
    return 3.0 * H**2 / (8.0 * np.pi * G_KPC)
