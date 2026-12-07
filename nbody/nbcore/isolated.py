"""Equilibrium initial conditions for the N-body + SPH run: a live NFW dark-matter halo and a rotating,
hydrostatic hot gas halo, both in M200c units with the same mass profile (Kaufmann et al. 2007, Sec. 2).

Every ingredient and its source (each is checked in literature/claims.json):

1. Density. NFW (Navarro, Frenk & White 1997, Eq. 1), c200c from Dutton & Maccio (2014). Beyond R200 the profile
   is truncated exponentially (Kazantzidis, Magorrian & Moore 2004, Eq. 2):
       rho(r > R200) = rho(R200) (r/R200)^eps exp[-(r - R200)/r_decay],
       eps = (-gamma - beta c^alpha)/(1 + c^alpha) + R200/r_decay      (their Eq. 3; NFW: alpha=1, beta=3, gamma=1)
   so that rho and its logarithmic slope are continuous at R200. r_decay = 0.1 R200 (their choice, Sec. 2.1).
   The gas has the same shape, scaled by f_b = Omega_b/Omega_m (Planck 2018), and the DM is scaled by 1 - f_b.

2. Dark-matter velocities. Isotropic distribution function from Eddington's formula (Kazantzidis+04, Eq. 4):
       f(E) = 1/(sqrt8 pi^2) d/dE int_0^E (d rho_DM / d Psi) dPsi / sqrt(E - Psi),
   with Psi the relative potential of the total (DM + gas) mass. This is exact for a spherical isotropic
   component in an external spherical potential. Kazantzidis+04 show that the local-Maxwellian
   approximation is not in equilibrium, which is why this module uses the DF.

3. Gas temperature. Hydrostatic equilibrium of an ideal gas in the total potential (Kaufmann+07, Eq. 1):
       k T / (mu m_p) = P/rho = (1/rho_g(r)) int_r^inf rho_g G M(r')/r'^2 dr'.
   The specific internal energy is u = P/((gamma - 1) rho) with gamma = 5/3, which is independent of mu.

4. Gas rotation. j(r) ∝ r^alpha with alpha = 1.1 (Bullock et al. 2001, Sec. 4: alpha = 1.1 ± 0.3). Each
   spherical shell rotates rigidly, so its mean specific angular momentum is j = (2/3) Omega r^2, which gives
   v_phi = Omega(r) R_cyl = (3/2) j(r) R_cyl / r^2. Inside R_J = 1 kpc the rotation is rigid (see R_J). The amplitude gives the gas inside R200 the mean specific
   angular momentum of a lambda' halo: j_gas = sqrt2 lambda' V200 R200 (Bullock+01, Eq. 5), so the gas has
   the halo spin, as in Mo, Mao & White 1998. The DM is non-rotating (Kaufmann+07).
   Rotation and pressure: Kaufmann+07 Eq. 1 ignores the centrifugal support, which is (v_phi/V_c)^2 = 2-10%
   here. An adiabatic SWIFT test run with those ICs showed the gas expanding by 1-2% in M(<r) and
   cooling by 2-5% within 0.9 Gyr. The ICs therefore include the shell-averaged centrifugal term in the
   hydrostatic equation (gas_u(A)), which is first order in (v_phi/V_c)^2. The residual non-sphericity of
   true rotating equilibrium is second order. The equilibrium test is nbody/check_equilibrium.py.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from .params import G_KPC
from . import halo as H

ALPHA_J = 1.1           # Bullock+2001, j ∝ r^alpha, alpha = 1.1 ± 0.3
R_DECAY_FRAC = 0.1      # Kazantzidis+2004, r_decay = 0.1 r_vir (here R200c)
R_MAX_FRAC = 2.5        # outer edge of the model, in R200. rho(2.5 R200)/rho(R200) ~ 1e-4 for c ~ 8
R_J = 1.0               # kpc. Inside R_J the gas rotates rigidly (Omega = Omega(R_J)). Bullock+01 measured j ∝ r^alpha
                        # only at resolved radii, and in an NFW cusp the law would exceed gravity at r < 0.04 kpc.


def wendland_c2(t, H):
    """Softening density kernel of SWIFT (Schaller+2024 Sec. 4.1): W = 21/(2 pi H^3)(4u^5-15u^4+20u^3-10u^2+1), u<1."""
    u = np.asarray(t, float) / H
    return np.where(u < 1, 21.0 / (2 * np.pi * H**3) * (4 * u**5 - 15 * u**4 + 20 * u**3 - 10 * u**2 + 1), 0.0)


def omega(A, r):
    """Shell angular velocity [km/s/kpc]: j = (2/3) Omega r^2 = A r^alpha for r > R_J, rigid inside."""
    return 1.5 * A * np.maximum(r, R_J) ** (ALPHA_J - 2.0)


class Profile:
    """Spherical model on a log grid: rho_dm, rho_gas, M_tot, Psi (relative potential, 0 at r_max)."""

    def __init__(self, M200, R200, c, f_b, n=6000):
        self.M200, self.R200, self.c, self.f_b = M200, R200, c, f_b
        self.rs = R200 / c
        self.r_decay = R_DECAY_FRAC * R200
        self.r_max = R_MAX_FRAC * R200
        self.eps = (-1.0 - 3.0 * c) / (1.0 + c) + R200 / self.r_decay
        r = np.logspace(np.log10(self.rs) - 6, np.log10(self.r_max), n)
        rho = self.rho_total(r)
        # enclosed mass: analytic NFW inside R200, numerical beyond
        M = H.nfw_mass(np.minimum(r, R200), M200, R200, c)
        out = r > R200
        ro = np.concatenate([[R200], r[out]])
        Mo = np.concatenate([[0.0], np.cumsum(0.5 * (4 * np.pi * ro[1:] ** 2 * self.rho_total(ro[1:]) +
                                                     4 * np.pi * ro[:-1] ** 2 * self.rho_total(ro[:-1])) * np.diff(ro))])
        M[out] = M200 + Mo[1:]
        self.r, self.rho, self.M = r, rho, M
        self.M_total = M[-1]
        # Psi(r) = G M(r)/r + 4 pi G int_r^rmax rho r' dr'  - G M_tot/r_max  (so Psi(r_max) = 0)
        integrand = 4 * np.pi * G_KPC * rho * r
        outer = np.concatenate([np.cumsum((0.5 * (integrand[1:] + integrand[:-1]) * np.diff(r))[::-1])[::-1], [0.0]])
        self.Psi = G_KPC * M / r + outer - G_KPC * self.M_total / self.r_max
        self.Psi0 = G_KPC * M200 / (self.rs * H._mu(c)) * 1.0  # NFW central potential scale (for reference)

    def rho_total(self, r):
        r = np.asarray(r, float)
        rs, c, R200 = self.rs, self.c, self.R200
        rho_s = self.M200 / (4 * np.pi * rs**3 * H._mu(c))
        x = r / rs
        inner = rho_s / (x * (1 + x) ** 2)
        rho_vir = rho_s / (c * (1 + c) ** 2)
        outer = rho_vir * (r / R200) ** self.eps * np.exp(-(r - R200) / self.r_decay)
        return np.where(r <= R200, inner, np.where(r <= self.r_max, outer, 0.0))

    # --- gas -------------------------------------------------------------------------
    def softened_mass(self, eps_plummer, n=4000):
        """Enclosed mass of rho convolved with the Wendland-C2 kernel (H = 3 eps_Plummer), the mass that
        SWIFT's softened gravity 'sees' (spherical convolution: (f*W)(r) = 2pi/r int f(s) s int_|r-s|^(r+s) W(t) t dt ds)."""
        H = 3.0 * eps_plummer
        r = self.r
        sel = r < 20 * H
        rr = r[sel]
        tq = np.linspace(0, H, 2001); Wt = wendland_c2(tq, H) * tq
        cumW = np.concatenate([[0], np.cumsum(0.5 * (Wt[1:] + Wt[:-1]) * np.diff(tq))])
        IW = lambda a, b: np.interp(np.minimum(b, H), tq, cumW) - np.interp(np.minimum(a, H), tq, cumW)
        s_ = np.logspace(np.log10(r[0]), np.log10(rr[-1] + H), n)
        f_s = self.rho_total(s_)
        rho_soft = np.array([2 * np.pi / x * np.trapezoid(f_s * s_ * IW(np.abs(x - s_), x + s_), s_) for x in rr])
        dM = 4 * np.pi * rr**2 * rho_soft
        Ms = np.concatenate([[0], np.cumsum(0.5 * (dM[1:] + dM[:-1]) * np.diff(rr))]) + 4 * np.pi / 3 * rr[0]**3 * rho_soft[0]
        Ms = Ms[1:] if len(Ms) > len(rr) else Ms
        M = self.M.copy()
        M[sel] = Ms[:sel.sum()]
        # beyond 20 H the softened and Newtonian enclosed masses agree (kernel has compact support)
        return M

    def gas_u(self, A=0.0, eps_plummer=0.0):
        """Specific internal energy u(r) [(km/s)^2] from hydrostatic equilibrium (Kaufmann+07, Eq. 1).
        With A > 0 the shell-averaged centrifugal acceleration of the rotation law (point 4) is subtracted:
        g_eff = G M/r^2 - <Omega^2 R_cyl^2>/r = G M/r^2 - (2/3) Omega(r)^2 r  (<R_cyl^2> = 2r^2/3 on a sphere).
        This is a first-order spherical correction: rotating gas in exact equilibrium is not spherical."""
        rg = self.f_b * self.rho
        Omega = omega(A, self.r)
        M = self.softened_mass(eps_plummer) if eps_plummer > 0 else self.M
        geff = G_KPC * M / self.r**2 - (2.0 / 3.0) * Omega**2 * self.r
        assert np.all(geff > 0), "rotation exceeds gravity"
        integrand = rg * geff
        P = np.concatenate([np.cumsum((0.5 * (integrand[1:] + integrand[:-1]) * np.diff(self.r))[::-1])[::-1], [0.0]])
        return 1.5 * P / np.maximum(rg, 1e-300)          # u = P / ((gamma-1) rho), gamma = 5/3

    def rotation_amplitude(self, lam, V200):
        """A such that j(r) = (2/3) Omega(r) r^2 (= A r^alpha beyond R_J) gives <j>_gas(<R200) = sqrt2 lam V200 R200
        (Bullock+01 Eq. 5)."""
        sel = self.r <= self.R200
        r, rho = self.r[sel], self.rho[sel]
        dM = 4 * np.pi * r**2 * rho
        num = np.trapezoid(dM * (2.0 / 3.0) * omega(1.0, r) * r**2, r)
        den = np.trapezoid(dM, r)
        return np.sqrt(2) * lam * V200 * self.R200 / (num / den)

    # --- dark matter distribution function (Eddington) ------------------------------
    def eddington(self, nE=1500):
        """Return (E, f) with f(E) the isotropic DF of the DM component (rho_dm = (1 - f_b) rho) in Psi_total."""
        rho_dm = (1 - self.f_b) * self.rho
        # d rho / d Psi = (d rho/dr) / (d Psi/dr), with d Psi/dr = -G M / r^2
        lr = np.log(self.r)
        dlnrho = np.gradient(np.log(np.maximum(rho_dm, 1e-300)), lr)
        drho_dPsi = (dlnrho * rho_dm / self.r) / (-G_KPC * self.M / self.r**2)
        # interpolate g(Psi) in log-log (Psi decreases with r)
        good = (self.Psi > 0) & (drho_dPsi > 0)
        lPsi, lg = np.log(self.Psi[good][::-1]), np.log(drho_dPsi[good][::-1])
        g = lambda P: np.exp(np.interp(np.log(np.maximum(P, 1e-300)), lPsi, lg, left=-700.0))
        Emax = self.Psi[0]
        # logit grid x = ln[E/(Emax - E)] resolves both E -> 0 (outskirts) and E -> Emax (the 1/r cusp)
        xg = np.linspace(-18.0, 13.0, nE)
        E = Emax / (1.0 + np.exp(-xg))
        # F(E) = int_0^E g(Psi) dPsi / sqrt(E - Psi) = int_0^sqrt(E) 2 g(E - t^2) dt   (t^2 = E - Psi),
        # with t = sqrt(E) s and s log-spaced, since g varies on the scale t^2 ~ Emax - E
        s = np.concatenate([[0.0], np.logspace(-9, 0, 1500)])
        F = np.array([2 * np.sqrt(e) * np.trapezoid(g(e * (1 - s**2)), s) for e in E])
        # spline ln F only where F is resolved (avoids ringing at the underflow edge near Psi -> 0)
        ok = F > F.max() * 1e-60
        lF = CubicSpline(xg[ok], np.log(F[ok]))
        dxdE = 1.0 / E + 1.0 / (Emax - E)
        f = np.zeros_like(F)
        f[ok] = F[ok] * lF(xg[ok], 1) * dxdE[ok] / (np.sqrt(8) * np.pi**2)   # dF/dE = F dlnF/dx dx/dE
        return E, f

    def density_from_df(self, E, f, r_eval):
        """rho(r) = 4 pi int_0^Psi f(E) sqrt(2 (Psi - E)) dE  (moment check of the DF)."""
        Psi = np.interp(r_eval, self.r, self.Psi)
        out = []
        lE, lf = np.log(E), np.log(np.maximum(f, 1e-300))
        for P in Psi:
            # E = P (1 - s^2): rho = 4 pi int_0^1 f(P(1-s^2)) sqrt2 P s * 2 P s ds ... written via v = sqrt(2P) s
            s = np.concatenate([[0.0], np.logspace(-6, 0, 3000)])
            e = P * (1 - s**2)
            fe = np.exp(np.interp(np.log(np.maximum(e, E[0])), lE, lf))
            fe[e <= 0] = 0.0
            v = np.sqrt(2 * P) * s
            out.append(4 * np.pi * np.trapezoid(fe * v**2, v))      # rho = 4 pi int f v^2 dv
        return np.array(out)


def sample_radii(prof, which, n, rng):
    """Draw n radii from the cumulative mass profile (both components share the shape)."""
    q = rng.uniform(0, 1, n) * prof.M_total
    return np.interp(q, prof.M, prof.r)


def isotropic(n, rng):
    mu = rng.uniform(-1, 1, n)
    ph = rng.uniform(0, 2 * np.pi, n)
    s = np.sqrt(1 - mu**2)
    return np.stack([s * np.cos(ph), s * np.sin(ph), mu], axis=1)


def sample_dm_speeds(prof, E, f, r, rng, n_psi=1200, n_q=600):
    """Speeds from p(v | r) ∝ v^2 f(Psi(r) - v^2/2), using an inverse-CDF table in (Psi, q = v/v_esc)."""
    Psi_r = np.interp(r, prof.r, prof.Psi)
    lP = np.linspace(np.log(Psi_r.min() * 0.999), np.log(prof.Psi[0]), n_psi)
    q = np.linspace(0, 1, n_q)
    lf = np.log(np.maximum(f, 1e-300)); lE = np.log(E)
    cdf = np.empty((n_psi, n_q))
    for i, P in enumerate(np.exp(lP)):
        Eq = P * (1 - q**2)
        fq = np.exp(np.interp(np.log(np.maximum(Eq, E[0])), lE, lf))
        fq[Eq <= 0] = 0.0
        pdf = q**2 * fq
        c = np.concatenate([[0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(q))])
        cdf[i] = c / c[-1]
    # mixture of the two bracketing Psi rows, weighted linearly (unbiased to first order in d ln Psi)
    x = (np.log(Psi_r) - lP[0]) / (lP[1] - lP[0])
    i0 = np.clip(np.floor(x).astype(int), 0, n_psi - 2)
    row = i0 + (rng.uniform(0, 1, len(r)) < (x - i0)).astype(int)
    u = rng.uniform(0, 1, len(r))
    qs = np.array([np.interp(u[k], cdf[row[k]], q) for k in range(len(r))])
    return qs * np.sqrt(2 * Psi_r)


def build(M200, R200, c, f_b, lam, V200, m_gas, m_dm, seed=1, eps_plummer=0.0):
    """Return dict of particle arrays (kpc, km/s, Msun, (km/s)^2) centred on the origin."""
    rng = np.random.default_rng(seed)
    prof = Profile(M200, R200, c, f_b)
    N_gas = int(round(f_b * prof.M_total / m_gas))
    N_dm = int(round((1 - f_b) * prof.M_total / m_dm))
    # dark matter
    r_dm = sample_radii(prof, "dm", N_dm, rng)
    E, f = prof.eddington()
    v_dm = sample_dm_speeds(prof, E, f, r_dm, rng)
    x_dm = r_dm[:, None] * isotropic(N_dm, rng)
    vel_dm = v_dm[:, None] * isotropic(N_dm, rng)
    # gas
    r_g = sample_radii(prof, "gas", N_gas, rng)
    x_g = r_g[:, None] * isotropic(N_gas, rng)
    A = prof.rotation_amplitude(lam, V200)
    u_r = prof.gas_u(A, eps_plummer)              # hydrostatic, incl. rotation and SWIFT's softened gravity
    u_g = np.interp(r_g, prof.r, u_r)
    Rcyl = np.hypot(x_g[:, 0], x_g[:, 1])
    vphi = omega(A, r_g) * Rcyl
    phi = np.arctan2(x_g[:, 1], x_g[:, 0])
    vel_g = np.stack([-vphi * np.sin(phi), vphi * np.cos(phi), np.zeros(N_gas)], axis=1)
    rho_g = np.interp(r_g, prof.r, f_b * prof.rho)
    h_g = 1.2 * (m_gas / rho_g) ** (1 / 3)        # initial guess; SWIFT iterates h to eta = 1.2 (Borrow+2022)
    return dict(prof=prof, E=E, f=f, A=A,
                x_dm=x_dm, v_dm=vel_dm, m_dm=np.full(N_dm, m_dm),
                x_gas=x_g, v_gas=vel_g, m_gas=np.full(N_gas, m_gas), u_gas=u_g, h_gas=h_g)
