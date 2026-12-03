"""Orbit-averaged low-thrust MEE dynamics (Shannon 2024) with eclipse + dose.

Averaged state (batch axis B first):
    y = [p, f, g, h, k, ell, m, D(, D_d)]
ell is the mean longitude (fast variable, Shannon Sec. 4), D the accumulated
ionizing dose [rad(Si)] behind 5 g/cm^2 (Badavi), and optionally D_d the
solar-array displacement damage dose [MeV/g] (mee/ddd_table.py).

Thrust direction is the primer vector u = A^T lambda / |A^T lambda|
(Shannon Eq. 30) with 5 costates lambda = (lp, lf, lg, lh, lk). The p row is
scaled by 1/R_EARTH (canonical units) so all costates are O(1).
Relative-effectivity coasting (Shannon Eqs. 36-38): throttle
    delta = logistic(k_eff (eta_hat - eta_cut)),  eta_hat in [0, 1] over the orbit.
Eclipse: thrust terms are integrated over the analytic sunlit arc
(environment.sunlit_arc) with Gauss-Legendre nodes; see that docstring for why
the Aziz logistic of Shannon Eq. 25 is not sampled directly.

J2 enters via closed-form secular rates (Vallado 9-41) mapped to MEE; this
matches quadrature-averaging J2 through the Gauss matrix (verify.py G2).

Drag (Spacecraft.cd_area > 0): the piecewise-exponential atmosphere of
dynamics.density, co-rotating with the Earth, averaged through the Gauss
matrix over the full orbit (drag does not care about eclipse). Rows with
perigee above 1000 km (zero density) skip it.

A mission for one satellite is three phases:
    wait at the parking orbit [0, w]            (RK4, J2 + drag, n_wait steps;
                                                 closed-form J2 coast if no drag)
    thrust arc [w, w + dt]                      (fixed-step RK4, n_steps)
    final coast [w + dt, t_end]                 (closed-form J2 coast)
"""

from dataclasses import dataclass
import numpy as np

from constants import MU_EARTH, R_EARTH, J2, G0, DAY_TO_SEC, OMEGA_EARTH, ATMOSPHERE_MAX_ALT
from dynamics import density
from mee import mee
from mee import environment as env


@dataclass(frozen=True)
class Spacecraft:
    thrust_N: float
    isp_s: float
    cd_area: float = 0.0                  # Cd * A [m^2]; 0 -> no drag

    @classmethod
    def from_power(cls, power_W, eta, isp_s, cd_area=0.0):
        return cls(2.0 * eta * power_W / (G0 * isp_s), isp_s, cd_area)

    @property
    def mdot(self):                       # kg/s at full throttle
        return self.thrust_N / (G0 * self.isp_s)


@dataclass(frozen=True)
class Config:
    jd0: float                            # Julian date at t = 0
    n_L: int = 120                        # quadrature points in true longitude
    n_steps: int = 200                    # RK4 steps on the thrust arc
    n_wait: int = 40                      # RK4 steps on the LEO wait (drag only)
    eclipse: bool = True
    use_eta: bool = False                 # effectivity coasting on/off
    k_eff: float = 100.0
    shield: str = "5gcm2"


def _grid(n_L):
    L = 2.0 * np.pi * np.arange(n_L) / n_L
    return L, np.cos(L), np.sin(L)


def _guard(y):
    """Keep finite-difference probes inside the physical domain."""
    p = np.maximum(y[:, 0:1], 2000.0)
    f, g = y[:, 1:2], y[:, 2:3]
    e = np.sqrt(f * f + g * g)
    s = np.where(e > 0.9, 0.9 / np.maximum(e, 1e-300), 1.0)
    return p, f * s, g * s, y[:, 3:4], y[:, 4:5]


def j2_rates(p, f, g, h, k):
    """Secular J2 rates (raan_dot, lon_peri_dot, ell_dot incl. mean motion)."""
    e2 = f * f + g * g
    a = p / (1.0 - e2)
    n = np.sqrt(MU_EARTH / a ** 3)
    t2 = h * h + k * k
    cos_i = (1.0 - t2) / (1.0 + t2)
    sin2_i = 1.0 - cos_i * cos_i
    c = n * J2 * (R_EARTH / p) ** 2
    raan_dot = -1.5 * c * cos_i
    argp_dot = 0.75 * c * (4.0 - 5.0 * sin2_i)
    m_dot = 0.75 * c * np.sqrt(1.0 - e2) * (2.0 - 3.0 * sin2_i)
    lp_dot = raan_dot + argp_dot
    return raan_dot, lp_dot, n + m_dot + lp_dot


def _weights(p, f, g, cL, sL):
    """Time-average weights over the L grid: (1-e^2)^1.5 / q^2 / n_L."""
    q = 1.0 + f * cL + g * sL
    return (1.0 - f * f - g * g) ** 1.5 / (q * q) / cL.size


def interp_nodes(nodes, tau):
    """Linear interpolation of (B, n, ...) node values at tau (B,) in [0, 1]."""
    n = nodes.shape[1]
    x = np.clip(tau, 0.0, 1.0) * (n - 1)
    i0 = np.minimum(np.floor(x).astype(int), n - 2)
    fr = (x - i0).reshape((-1,) + (1,) * (nodes.ndim - 2))
    b = np.arange(nodes.shape[0])
    return (1.0 - fr) * nodes[b, i0] + fr * nodes[b, i0 + 1]


_GL = {}


def _gauss_legendre(n):
    if n not in _GL:
        x, w = np.polynomial.legendre.leggauss(n)
        _GL[n] = (0.5 * (x + 1.0), 0.5 * w)                   # on [0, 1], sum(w) = 1
    return _GL[n]


def drag_rates(p, f, g, h, k, m, sc, cfg):
    """Orbit-averaged drag rates (B, 7) in the gve row layout. Inputs (B, 1)."""
    B = p.shape[0]
    out = np.zeros((B, 7))
    e = np.sqrt(f * f + g * g)
    rows = np.nonzero(p[:, 0] / (1.0 + e[:, 0]) < R_EARTH + ATMOSPHERE_MAX_ALT)[0]
    if sc.cd_area <= 0.0 or rows.size == 0:
        return out
    p, f, g, h, k, m = (x[rows] for x in (p, f, g, h, k, m))
    L, cL, sL = _grid(cfg.n_L)
    q = 1.0 + f * cL + g * sL
    r = p / q
    vs = np.sqrt(MU_EARTH / p)
    t2 = h * h + k * k
    cos_i, sin_i = (1.0 - t2) / (1.0 + t2), 2.0 * np.sqrt(t2) / (1.0 + t2)
    u = L - np.arctan2(k, h)                                  # argument of latitude
    # v - omega x r in RTN (omega = OMEGA_EARTH z_hat, z_hat = (s_i s_u, s_i c_u, c_i))
    v_rel = np.stack([vs * (f * sL - g * cL),
                      vs * q - OMEGA_EARTH * r * cos_i,
                      OMEGA_EARTH * r * sin_i * np.cos(u)], axis=-1)   # km/s, (b, n, 3)
    rho = density(r - R_EARTH)                                # kg/m^3
    # a[km/s^2] = -0.5 rho Cd A / m |v| v  with v in km/s -> factor 1e3 (dynamics.py)
    a_d = (-500.0 * rho * sc.cd_area / m * np.linalg.norm(v_rel, axis=-1))[..., None] * v_rel
    G = mee.gve(p, f, g, h, k, np.broadcast_to(L, q.shape))  # (b, n, 7, 3)
    rates = np.einsum("bnij,bnj->bni", G, a_d)
    out[rows] = np.einsum("bn,bni->bi", _weights(p, f, g, cL, sL), rates)
    return out


def rhs(t, y, lam, eta_cut, sc, cfg, diag=False, thrust=True):
    """Averaged rates (B, 8). t (B,) seconds since t=0, lam (B, 5), eta_cut (B,).
    thrust=False gives the coasting rates (J2 + drag + dose) and ignores lam/eta."""
    L, cL, sL = _grid(cfg.n_L)
    p, f, g, h, k = _guard(y)
    m = y[:, 6:7]
    B = y.shape[0]
    ny = y.shape[1]
    if not thrust:
        return _coast_rates(p, f, g, h, k, m, sc, cfg, cL, sL, ny)

    # Thrust quadrature: Gauss-Legendre over the sunlit arc when eclipsing,
    # periodic trapezoid over the full orbit otherwise. wq sums to the
    # sunlit fraction of the orbit in true longitude.
    if cfg.eclipse:
        sun_hat = env.sun_position_eci(cfg.jd0 + t / DAY_TO_SEC) / env.AU_KM
        L0, arc = env.sunlit_arc(p, f, g, h, k, sun_hat)
        xg, wg = _gauss_legendre(cfg.n_L)
        Lq = L0[:, None] + arc[:, None] * xg[None, :]
        wq = (arc / (2.0 * np.pi))[:, None] * wg[None, :]
    else:
        Lq = np.broadcast_to(L, (B, cfg.n_L))
        wq = np.full((B, cfg.n_L), 1.0 / cfg.n_L)
    cq, sq = np.cos(Lq), np.sin(Lq)

    G = mee.gve(p, f, g, h, k, Lq)                           # (B, n, 7, 3)
    lam_c = lam.copy()
    lam_c[:, 0] = lam_c[:, 0] / R_EARTH
    u = np.einsum("bi,bnij->bnj", lam_c, G[:, :, :5, :])      # primer vector
    eta = np.linalg.norm(u, axis=-1)
    uhat = u / np.maximum(eta, 1e-300)[..., None]

    if cfg.use_eta:
        e_min = eta.min(axis=1, keepdims=True)
        e_max = eta.max(axis=1, keepdims=True)
        eta_hat = (eta - e_min) / (e_max - e_min + 1e-3 * e_max)
        x = cfg.k_eff * (eta_hat - eta_cut[:, None])
        delta = 0.5 * (1.0 + np.tanh(0.5 * x))
    else:
        delta = np.ones_like(eta)

    acc = (sc.thrust_N / m) * 1e-3                            # km/s^2, (B, 1)
    D = (acc * delta)[..., None] * uhat                       # (B, n, 3)
    rates = np.einsum("bnij,bnj->bni", G, D)                  # (B, n, 7)

    q = 1.0 + f * cq + g * sq
    w = wq * (1.0 - f * f - g * g) ** 1.5 / (q * q)           # time-average weights
    avg = np.einsum("bn,bni->bi", w, rates)
    duty = np.sum(w * delta, axis=1)

    raan_dot, lp_dot, ell_dot = j2_rates(p[:, 0], f[:, 0], g[:, 0], h[:, 0], k[:, 0])
    dose, ddd = _dose_rates(p, f, g, h, k, cL, sL, cfg, ny)

    out = _assemble(avg + drag_rates(p, f, g, h, k, m, sc, cfg), p, f, g, h, k,
                    raan_dot, lp_dot, ell_dot, dose, ddd, ny)
    out[:, 6] = -sc.mdot * duty
    if diag:
        return out, {"duty": duty, "illum": np.sum(w, axis=1), "Lq": Lq, "uhat": uhat}
    return out


def _dose_rates(p, f, g, h, k, cL, sL, cfg, ny):
    """Orbit-averaged TID rate [rad/s] (Badavi, altitude only) and, when the
    state carries it (ny = 9), DDD rate [MeV/g/s] (ddd_table: altitude and
    geographic latitude along the orbit, sin(lat) = 2 (h sin L - k cos L) / s2)."""
    wd = _weights(p, f, g, cL, sL)
    r = p / (1.0 + f * cL + g * sL)
    dose = np.sum(wd * env.dose_rate(r - R_EARTH, cfg.shield), axis=1)
    if ny < 9:
        return dose, None
    from mee import ddd_table
    sin_lat = np.clip(2.0 * (h * sL - k * cL) / (1.0 + h * h + k * k), -1.0, 1.0)
    ddd = np.sum(wd * ddd_table.rate(r - R_EARTH, np.rad2deg(np.arcsin(sin_lat))), axis=1)
    return dose, ddd


def _assemble(avg, p, f, g, h, k, raan_dot, lp_dot, ell_dot, dose, ddd=None, ny=8):
    out = np.zeros((p.shape[0], ny))
    out[:, 0] = avg[:, 0]
    out[:, 1] = avg[:, 1] - g[:, 0] * lp_dot
    out[:, 2] = avg[:, 2] + f[:, 0] * lp_dot
    out[:, 3] = avg[:, 3] - k[:, 0] * raan_dot
    out[:, 4] = avg[:, 4] + h[:, 0] * raan_dot
    out[:, 5] = ell_dot + avg[:, 6]
    out[:, 7] = dose
    if ddd is not None:
        out[:, 8] = ddd
    return out


def _coast_rates(p, f, g, h, k, m, sc, cfg, cL, sL, ny=8):
    raan_dot, lp_dot, ell_dot = j2_rates(p[:, 0], f[:, 0], g[:, 0], h[:, 0], k[:, 0])
    dose, ddd = _dose_rates(p, f, g, h, k, cL, sL, cfg, ny)
    return _assemble(drag_rates(p, f, g, h, k, m, sc, cfg), p, f, g, h, k,
                     raan_dot, lp_dot, ell_dot, dose, ddd, ny)


def wait(y, w, sc, cfg, history=False):
    """LEO wait of duration w (B,) [s]: closed-form J2 coast without drag, else
    fixed-step RK4 in normalized time (smooth in w for finite differences)."""
    if sc.cd_area <= 0.0:
        y1 = coast(y, w, cfg)
        if history:
            return y1, np.stack([np.zeros_like(w), w], 1), np.stack([y, y1], 1)
        return y1
    N = cfg.n_wait
    hc = (w / N)[:, None]
    z = np.zeros(1)

    def f(y_):
        return rhs(None, y_, z, z, sc, cfg, thrust=False)

    if history:
        ts, ys = [np.zeros_like(w)], [y]
    for s in range(N):
        k1 = f(y)
        k2 = f(y + 0.5 * hc * k1)
        k3 = f(y + 0.5 * hc * k2)
        k4 = f(y + hc * k3)
        y = y + (hc / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if history:
            ts.append(w * (s + 1) / N)
            ys.append(y)
    if history:
        return y, np.stack(ts, 1), np.stack(ys, 1)
    return y


def coast(y, dt, cfg):
    """Closed-form J2 secular coast of the averaged state by dt (B,) seconds."""
    L, cL, sL = _grid(cfg.n_L)
    p, f, g, h, k = (y[:, i] for i in range(5))
    raan_dot, lp_dot, ell_dot = j2_rates(p, f, g, h, k)
    a1, a2 = raan_dot * dt, lp_dot * dt
    out = y.copy()
    out[:, 1] = f * np.cos(a2) - g * np.sin(a2)
    out[:, 2] = f * np.sin(a2) + g * np.cos(a2)
    out[:, 3] = h * np.cos(a1) - k * np.sin(a1)
    out[:, 4] = h * np.sin(a1) + k * np.cos(a1)
    out[:, 5] = y[:, 5] + ell_dot * dt
    dose, ddd = _dose_rates(p[:, None], f[:, None], g[:, None], h[:, None], k[:, None], cL, sL, cfg, y.shape[1])
    out[:, 7] = y[:, 7] + dose * dt          # rates frozen over the coast (final orbit)
    if ddd is not None:
        out[:, 8] = y[:, 8] + ddd * dt
    return out


def propagate(y0, w, dt, lam_nodes, eta_nodes, t_end, sc, cfg, history=False, r_floor=None):
    """Wait -> thrust arc -> coast. All times in seconds.

    y0        : (8,) or (B, 8) initial averaged state at t = 0; (9,) adds the
                displacement damage dose D_d [MeV/g] as y[8]
    w, dt     : (B,) wait and thrust-arc durations
    lam_nodes : (B, n_nodes, 5) costate nodes, evenly spaced in arc time
    eta_nodes : (B, n_nodes) effectivity cut-offs (ignored unless cfg.use_eta)
    t_end     : (B,) final epoch, or None to stop at the end of the arc
    r_floor   : [km] perigee floor; if given, an extra last column is appended to y_end:
                sum over RK4 steps of h[day] * max(0, (r_floor - r_p) / 100 km)^2
    Returns y_end (B, ny [+1]) and, with history=True, a dict of time histories.
    """
    B = w.shape[0]
    y0 = np.asarray(y0, dtype=float)
    y = np.broadcast_to(y0, (B, y0.shape[-1])).copy()
    if history:
        y, t_wait, y_wait = wait(y, w, sc, cfg, history=True)
    else:
        y = wait(y, w, sc, cfg)
    N = cfg.n_steps
    h = dt / N
    hc = h[:, None]

    if history:
        ts = np.empty((B, N + 1))
        ys = np.empty((B, N + 1, y.shape[1]))
        duty = np.empty((B, N + 1))
        ts[:, 0], ys[:, 0] = w, y
    viol = np.zeros(B)

    def f(s_frac, y_):
        tau = s_frac / N
        lam = interp_nodes(lam_nodes, np.full(B, tau))
        ec = interp_nodes(eta_nodes[..., None], np.full(B, tau))[:, 0]
        return rhs(w + tau * dt, y_, lam, ec, sc, cfg)

    for s in range(N):
        k1 = f(s, y)
        k2 = f(s + 0.5, y + 0.5 * hc * k1)
        k3 = f(s + 0.5, y + 0.5 * hc * k2)
        k4 = f(s + 1.0, y + hc * k3)
        y = y + (hc / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if r_floor is not None:
            rp = y[:, 0] / (1.0 + np.hypot(y[:, 1], y[:, 2]))
            viol += (h / DAY_TO_SEC) * np.maximum(0.0, (r_floor - rp) / 100.0) ** 2
        if history:
            ts[:, s + 1], ys[:, s + 1] = w + (s + 1) * h, y

    if history:
        for s in range(N + 1):
            tau = s / N
            lam = interp_nodes(lam_nodes, np.full(B, tau))
            ec = interp_nodes(eta_nodes[..., None], np.full(B, tau))[:, 0]
            _, d = rhs(ts[:, s], ys[:, s], lam, ec, sc, cfg, diag=True)
            duty[:, s] = d["duty"]

    y_arc = y
    if t_end is not None:
        y = coast(y, t_end - (w + dt), cfg)
    if r_floor is not None:
        y = np.column_stack([y, viol])
    if history:
        return y, {"t_arc": ts, "y_arc": ys, "duty": duty, "y_arrive": y_arc,
                   "t_wait": t_wait, "y_wait": y_wait}
    return y
