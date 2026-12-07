"""Fits used by the particle diagnostics (nbody/analyze.py) and the SHMR target (nbody/make_nbody_figures.py)."""
import numpy as np


class RadialGrid:
    def __init__(self, r_min, r_max, n):
        self.edges = np.concatenate([[0.0], np.logspace(np.log10(r_min), np.log10(r_max), n)])
        self.r = 0.5 * (self.edges[1:] + self.edges[:-1])            # annulus centers
        self.area = np.pi * (self.edges[1:] ** 2 - self.edges[:-1] ** 2)  # kpc^2
        self.n = n


def disk_scale_length_fit(grid, sigma, r_lo_frac=1.0, r_hi_frac=3.0, Rd_guess=3.0):
    """Exponential scale length from a log-linear fit of Sigma(R) between r_lo and r_hi.
    Iterated so the fit window is [1, 3] R_d."""
    Rd = Rd_guess
    for _ in range(30):
        sel = (grid.r > r_lo_frac * Rd) & (grid.r < r_hi_frac * Rd) & (sigma > 0)
        if sel.sum() < 5:
            return np.nan
        slope = np.polyfit(grid.r[sel], np.log(sigma[sel]), 1)[0]
        new = -1.0 / slope
        if abs(new / Rd - 1) < 1e-6:
            break
        Rd = new
    return Rd


def moster13_mstar(M, z):
    """Moster, Naab & White (2013) SHMR, published z-dependence X = X10 + X11 z/(z+1). M200c in Msun, Chabrier."""
    a = z / (1.0 + z)
    logM1 = 11.590 + 1.195 * a
    N = 0.0351 - 0.0247 * a
    beta = 1.376 - 0.826 * a
    gamma = 0.608 + 0.329 * a
    x = M / 10**logM1
    return M * 2 * N / (x ** (-beta) + x**gamma)


def two_exponential_fit(z, rho, zmin=0.2, zmax=3.0):
    """Fit rho(z) = rho_t exp(-z/h_t) + rho_T exp(-z/h_T) for zmin < z < zmax by least squares in log rho.
    Returns h_t, h_T (kpc) and f_Sigma = Sigma_T / Sigma_t."""
    from scipy.optimize import least_squares
    sel = (z > zmin) & (z < zmax) & (rho > 0)
    zz, lr = z[sel], np.log(rho[sel])

    def model(p):
        lt, ht, lT, hT = p
        return np.logaddexp(lt - zz / ht, lT - zz / hT)

    p0 = [lr[0] + 0.5, 0.3, lr[0] - 2, 1.0]
    res = least_squares(lambda p: model(p) - lr, p0, bounds=([-np.inf, 0.02, -np.inf, 0.1], [np.inf, 1.0, np.inf, 5.0]))
    lt, ht, lT, hT = res.x
    if ht > hT:
        lt, ht, lT, hT = lT, hT, lt, ht
    fS = np.exp(lT) * hT / (np.exp(lt) * ht)
    return ht, hT, fS
