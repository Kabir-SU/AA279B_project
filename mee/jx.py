"""JAX port of the averaged MEE propagation, for exact NLP Jacobians.

Mirrors averaged.propagate (wait -> RK4 thrust arc -> closed-form coast) with
eclipse, effectivity coasting, J2, drag, dose and the perigee-floor measure,
for ONE trajectory. nlp.solve uses Evaluator below: the objective, residuals
and inequalities of a Problem as one jitted function with a reverse-mode
Jacobian (jax.jacrev). ~12x faster per SLSQP solve than the batched forward
differences of nlp._Evaluator on one core (verify.py G7 checks agreement).
averaged.py (numpy) stays the reference and produces the saved histories.

XLA is pinned to one thread: the campaign runs one process per core.
"""

import os
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from constants import (MU_EARTH, R_EARTH, J2, DAY_TO_SEC, OMEGA_EARTH,
                       ATMOSPHERE_H0, ATMOSPHERE_RHO0, ATMOSPHERE_H_SCALE, ATMOSPHERE_MAX_ALT)
from mee import environment as env
from mee import averaged as av

_H0, _RHO0, _HS = (jnp.asarray(x) for x in (ATMOSPHERE_H0, ATMOSPHERE_RHO0, ATMOSPHERE_H_SCALE))
_LOGALT = jnp.asarray(env._LOG_ALT_GRID)
_TAB = {k: jnp.asarray(v) for k, v in env._TABLES.items()}


def density(h):
    i = jnp.clip(jnp.searchsorted(_H0, h, side="right") - 1, 0, _H0.size - 1)
    rho = _RHO0[i] * jnp.exp(-(h - _H0[i]) / _HS[i])
    return jnp.where((h >= 0.0) & (h < ATMOSPHERE_MAX_ALT), rho, 0.0)


def dose_rate(alt, shield):
    x = jnp.log10(jnp.clip(alt, env._ALT[0], env._ALT[-1]))
    return 10.0 ** jnp.interp(x, _LOGALT, _TAB[shield]) / DAY_TO_SEC


def sun_hat(jd):
    T = (jd - 2451545.0) / 36525.0
    lam_M = jnp.mod(280.460 + 36000.771 * T, 360.0)
    M = jnp.deg2rad(357.5277233 + 35999.05034 * T)
    lam = jnp.deg2rad(lam_M + 1.914666471 * jnp.sin(M) + 0.019994643 * jnp.sin(2.0 * M))
    eps = jnp.deg2rad(23.439291 - 0.0130042 * T)
    return jnp.stack([jnp.cos(lam), jnp.cos(eps) * jnp.sin(lam), jnp.sin(eps) * jnp.sin(lam)])


def gve(p, f, g, h, k, L):
    """(n, 7, 3) Gauss matrix (rows as mee.gve)."""
    cL, sL = jnp.cos(L), jnp.sin(L)
    q = 1.0 + f * cL + g * sL
    sp = jnp.sqrt(p / MU_EARTH)
    s2 = 1.0 + h * h + k * k
    hs = h * sL - k * cL
    z = jnp.zeros_like(L)
    r = p / q
    H = jnp.sqrt(MU_EARTH * p)
    beta = jnp.sqrt(jnp.maximum(1.0 - f * f - g * g, 1e-12))
    c1 = 1.0 / (H * (1.0 + beta))
    rows = [
        [z, 2.0 * p * sp / q, z],
        [sp * sL, sp * ((q + 1.0) * cL + f) / q, -sp * g * hs / q],
        [-sp * cL, sp * ((q + 1.0) * sL + g) / q, sp * f * hs / q],
        [z, z, sp * s2 * cL / (2.0 * q)],
        [z, z, sp * s2 * sL / (2.0 * q)],
        [z, z, sp * hs / q],
        [-2.0 * r * beta / H - c1 * p * (f * cL + g * sL), c1 * (p + r) * (f * sL - g * cL), r * hs / H],
    ]
    return jnp.stack([jnp.stack(row, -1) for row in rows], -2)


def sunlit_arc(p, f, g, h, k, s):
    """Exact cylindrical-shadow sunlit arc on an ellipse (see
    environment.sunlit_arc). Edges are bisected without gradients, then two
    Newton steps on G(theta) carry the implicit-function derivative."""
    s2 = 1.0 + h * h + k * k
    fh = jnp.stack([1 - k * k + h * h, 2 * h * k, -2 * k]) / s2
    gh = jnp.stack([2 * h * k, 1 + k * k - h * h, 2 * h]) / s2
    wh = jnp.stack([2 * k, -2 * h, 1 - h * h - k * k]) / s2
    sin_b = s @ wh
    cb2 = jnp.maximum(1.0 - sin_b * sin_b, 0.0)
    L_c = jnp.arctan2(-(s @ gh), -(s @ fh))

    def G(th):
        L = L_c + th
        r = p / (1.0 + f * jnp.cos(L) + g * jnp.sin(L))
        return r * jnp.sqrt(jnp.maximum(1.0 - cb2 * jnp.cos(th) ** 2, 1e-30)) - R_EARTH

    grid = jnp.linspace(-0.5 * jnp.pi, 0.5 * jnp.pi, 65)
    Gs = lambda th: jax.lax.stop_gradient(G(th))
    i = jnp.clip(jnp.argmin(Gs(grid)), 1, grid.size - 2)
    gr = 0.5 * (jnp.sqrt(5.0) - 1.0)

    def golden(_, c):                                    # refine the minimum (detection only)
        lo, hi = c
        x1, x2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
        left = Gs(x1) < Gs(x2)
        return jnp.where(left, lo, x1), jnp.where(left, x2, hi)
    lo, hi = jax.lax.fori_loop(0, 40, golden, (grid[i - 1], grid[i + 1]))
    th_m = 0.5 * (lo + hi)
    ecl = Gs(th_m) < 0.0

    def bisect(lo, hi, rising):
        def body(_, c):
            lo, hi = c
            mid = 0.5 * (lo + hi)
            move_lo = (Gs(mid) < 0.0) == rising
            return jnp.where(move_lo, mid, lo), jnp.where(move_lo, hi, mid)
        lo, hi = jax.lax.fori_loop(0, 45, body, (lo, hi))
        return 0.5 * (lo + hi)

    dG = jax.grad(G)

    def newton(th):
        th = jnp.where(ecl, th, 0.3)                     # safe point when there is no root
        for _ in range(2):
            d = dG(th)
            th = th - G(th) / jnp.where(jnp.abs(d) > 1e-12, d, 1.0)
        return th

    th_r = newton(bisect(th_m, 0.5 * jnp.pi, True))
    th_l = newton(bisect(-0.5 * jnp.pi, th_m, False))
    width = jnp.where(ecl, th_r - th_l, 0.0)
    return L_c + jnp.where(ecl, th_r, 0.0), 2.0 * jnp.pi - width


def j2_rates(p, f, g, h, k):
    e2 = f * f + g * g
    n = jnp.sqrt(MU_EARTH / (p / (1.0 - e2)) ** 3)
    t2 = h * h + k * k
    cos_i = (1.0 - t2) / (1.0 + t2)
    sin2_i = 1.0 - cos_i * cos_i
    c = n * J2 * (R_EARTH / p) ** 2
    raan_dot = -1.5 * c * cos_i
    lp_dot = raan_dot + 0.75 * c * (4.0 - 5.0 * sin2_i)
    return raan_dot, lp_dot, n + 0.75 * c * jnp.sqrt(1.0 - e2) * (2.0 - 3.0 * sin2_i) + lp_dot


class Model:
    """Static configuration (closed over by jit)."""

    def __init__(self, sc, cfg, ny=8):
        self.sc, self.cfg, self.ny = sc, cfg, ny            # ny = 9 carries D_d (ddd_table)
        n = cfg.n_L
        self.L = jnp.asarray(2.0 * np.pi * np.arange(n) / n)
        xg, wg = np.polynomial.legendre.leggauss(n)
        self.xg, self.wg = jnp.asarray(0.5 * (xg + 1.0)), jnp.asarray(0.5 * wg)

    # -- pieces ------------------------------------------------------------
    def guard(self, y):
        p = jnp.maximum(y[0], 2000.0)
        e = _ecc(y[1], y[2])
        s = jnp.where(e > 0.9, 0.9 / jnp.maximum(e, 1e-300), 1.0)
        return p, y[1] * s, y[2] * s, y[3], y[4]

    def weights(self, p, f, g):
        q = 1.0 + f * jnp.cos(self.L) + g * jnp.sin(self.L)
        return (1.0 - f * f - g * g) ** 1.5 / (q * q) / self.L.size, p / q

    def drag(self, p, f, g, h, k, m):
        if self.sc.cd_area <= 0.0:
            return jnp.zeros(7)
        L = self.L
        cL, sL = jnp.cos(L), jnp.sin(L)
        q = 1.0 + f * cL + g * sL
        r = p / q
        vs = jnp.sqrt(MU_EARTH / p)
        t2 = h * h + k * k
        cos_i, sin_i = (1.0 - t2) / (1.0 + t2), 2.0 * jnp.sqrt(t2) / (1.0 + t2)
        u = L - jnp.arctan2(k, h)
        v = jnp.stack([vs * (f * sL - g * cL), vs * q - OMEGA_EARTH * r * cos_i,
                       OMEGA_EARTH * r * sin_i * jnp.cos(u)], -1)
        a = (-500.0 * density(r - R_EARTH) * self.sc.cd_area / m
             * jnp.linalg.norm(v, axis=-1))[:, None] * v
        w, _ = self.weights(p, f, g)
        return jnp.einsum("n,nij,nj->i", w, gve(p, f, g, h, k, L), a)

    def assemble(self, avg, p, f, g, h, k, doses, mdot):
        raan_dot, lp_dot, ell_dot = j2_rates(p, f, g, h, k)
        return jnp.stack([avg[0], avg[1] - g * lp_dot, avg[2] + f * lp_dot,
                          avg[3] - k * raan_dot, avg[4] + h * raan_dot,
                          ell_dot + avg[6], -mdot, *doses])

    def doses(self, p, f, g, h, k):
        """[TID rate] or [TID rate, DDD rate] orbit-averaged (as averaged._dose_rates)."""
        w, r = self.weights(p, f, g)
        out = [jnp.sum(w * dose_rate(r - R_EARTH, self.cfg.shield))]
        if self.ny > 8:
            from mee import ddd_table
            L = self.L
            sl = jnp.clip(2.0 * (h * jnp.sin(L) - k * jnp.cos(L)) / (1.0 + h * h + k * k), -0.999999, 0.999999)
            out.append(jnp.sum(w * ddd_table.rate(r - R_EARTH, jnp.rad2deg(jnp.arcsin(sl)), xp=jnp)))
        return out

    def coast_rates(self, y):
        p, f, g, h, k = self.guard(y)
        return self.assemble(self.drag(p, f, g, h, k, y[6]), p, f, g, h, k,
                             self.doses(p, f, g, h, k), 0.0)

    def rhs(self, t, y, lam, eta_cut):
        sc, cfg = self.sc, self.cfg
        p, f, g, h, k = self.guard(y)
        m = y[6]
        if cfg.eclipse:
            L0, arc = sunlit_arc(p, f, g, h, k, sun_hat(cfg.jd0 + t / DAY_TO_SEC))
            Lq = L0 + arc * self.xg
            wq = arc / (2.0 * jnp.pi) * self.wg
        else:
            Lq, wq = self.L, jnp.full(self.L.size, 1.0 / self.L.size)
        G = gve(p, f, g, h, k, Lq)
        lam_c = lam.at[0].divide(R_EARTH)
        u = jnp.einsum("i,nij->nj", lam_c, G[:, :5, :])
        eta = jnp.linalg.norm(u, axis=-1)
        uhat = u / jnp.maximum(eta, 1e-300)[:, None]
        if cfg.use_eta:
            eh = (eta - eta.min()) / (eta.max() - eta.min() + 1e-3 * eta.max())
            delta = 0.5 * (1.0 + jnp.tanh(0.5 * cfg.k_eff * (eh - eta_cut)))
        else:
            delta = jnp.ones_like(eta)
        acc = sc.thrust_N / m * 1e-3
        q = 1.0 + f * jnp.cos(Lq) + g * jnp.sin(Lq)
        w = wq * (1.0 - f * f - g * g) ** 1.5 / (q * q)
        avg = jnp.einsum("n,nij,nj->i", w * acc * delta, G, uhat)
        duty = jnp.sum(w * delta)
        return self.assemble(avg + self.drag(p, f, g, h, k, m), p, f, g, h, k,
                             self.doses(p, f, g, h, k), sc.mdot * duty)

    def coast(self, y, dt):
        raan_dot, lp_dot, ell_dot = j2_rates(*y[:5])
        a1, a2 = raan_dot * dt, lp_dot * dt
        f, g, h, k = y[1], y[2], y[3], y[4]
        d = self.doses(y[0], f, g, h, k)
        y = y.at[1].set(f * jnp.cos(a2) - g * jnp.sin(a2)).at[2].set(f * jnp.sin(a2) + g * jnp.cos(a2)) \
             .at[3].set(h * jnp.cos(a1) - k * jnp.sin(a1)).at[4].set(h * jnp.sin(a1) + k * jnp.cos(a1)) \
             .at[5].add(ell_dot * dt).at[7].add(d[0] * dt)
        return y.at[8].add(d[1] * dt) if self.ny > 8 else y

    # -- mission -----------------------------------------------------------
    def propagate(self, y0, w, dt, lam_nodes, eta_nodes, t_end, r_floor):
        """Returns [y_end (ny), perigee violation]."""
        cfg = self.cfg
        if self.sc.cd_area > 0.0:
            hw = w / cfg.n_wait

            def wstep(_, y):
                k1 = self.coast_rates(y)
                k2 = self.coast_rates(y + 0.5 * hw * k1)
                k3 = self.coast_rates(y + 0.5 * hw * k2)
                k4 = self.coast_rates(y + hw * k3)
                return y + hw / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            y = jax.lax.fori_loop(0, cfg.n_wait, wstep, y0)
        else:
            y = self.coast(y0, w)

        N = cfg.n_steps
        n = lam_nodes.shape[0]
        h = dt / N

        def nodes_at(s):
            x = s / N * (n - 1)
            i0 = jnp.minimum(jnp.floor(x).astype(int), n - 2)
            fr = x - i0
            return ((1 - fr) * lam_nodes[i0] + fr * lam_nodes[i0 + 1],
                    (1 - fr) * eta_nodes[i0] + fr * eta_nodes[i0 + 1])

        def F(s, y_):
            lam, ec = nodes_at(s)
            return self.rhs(w + s / N * dt, y_, lam, ec)

        def step(s, carry):
            y_, viol = carry
            sf = s.astype(float)
            k1 = F(sf, y_)
            k2 = F(sf + 0.5, y_ + 0.5 * h * k1)
            k3 = F(sf + 0.5, y_ + 0.5 * h * k2)
            k4 = F(sf + 1.0, y_ + h * k3)
            y_ = y_ + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            rp = y_[0] / (1.0 + _ecc(y_[1], y_[2]))
            viol = viol + h / DAY_TO_SEC * jnp.maximum(0.0, (r_floor - rp) / 100.0) ** 2
            return y_, viol

        y, viol = jax.lax.fori_loop(0, N, step, (y, 0.0))
        y = self.coast(y, t_end - (w + dt))
        return jnp.concatenate([y, viol[None]])


# --------------------------------------------------------------------------
def _ecc(f, g):
    """|e| with a finite gradient at e = 0 (exactly circular start orbit)."""
    return jnp.sqrt(f * f + g * g + 1e-30)


def _wrap(x):
    return jnp.mod(x + jnp.pi, 2.0 * jnp.pi) - jnp.pi


_CACHE = {}


def _compiled(prob):
    """(value, jacobian) jitted functions of (z, params), cached on the
    problem's static structure so a worker compiles each kind of solve once."""
    from mee import nlp
    keys = tuple(prob.targets)
    ny = len(prob.y0)
    key = (prob.objective, keys, prob.free_w, prob.n_nodes, prob.cfg, prob.sc,
           prob.t_end is not None, prob.dose_max is not None, prob.rp_floor_alt is not None,
           prob.ddd_max is not None, ny)
    if key in _CACHE:
        return _CACHE[key]
    model = Model(prob.sc, prob.cfg, ny)
    n, free_w, use_eta = prob.n_nodes, prob.free_w, prob.cfg.use_eta
    S = nlp.OBJ_SCALE

    def outputs(z, P):
        i = 0
        if free_w:
            w = z[0] * DAY_TO_SEC
            i = 1
        else:
            w = P["w_fixed"]
        dt = z[i] * DAY_TO_SEC
        lam = z[i + 1:i + 1 + 5 * n].reshape(n, 5)
        eta = z[i + 1 + 5 * n:i + 1 + 6 * n] if use_eta else jnp.zeros(n)
        t_end = P["t_end"] if key[6] else w + dt
        Y = model.propagate(P["y0"], w, dt, lam, eta, t_end, P["r_floor"])
        if prob.objective == "time":
            obj = dt / DAY_TO_SEC / S["time"]
        elif prob.objective == "fuel":
            obj = (P["y0"][6] - Y[6]) / S["fuel"]
        elif prob.objective == "dose":
            obj = Y[7] / S["dose"]
        elif prob.objective == "ddd":
            obj = Y[8] / S["ddd"]
        else:
            obj = 0.0 * dt
        T = P["targets"]
        res = []                                        # same order as Problem.residuals
        if "p" in keys:
            res.append(Y[0] / T["p"] - 1.0)
        for j, kk in ((1, "f"), (2, "g"), (3, "h"), (4, "k")):
            if kk in keys:
                res.append(Y[j] - T[kk])
        if "inc" in keys:
            res.append(Y[3] ** 2 + Y[4] ** 2 - jnp.tan(0.5 * T["inc"]) ** 2)
        if "raan" in keys:
            res.append(_wrap(jnp.arctan2(Y[4], Y[3]) - T["raan"]))
        if "ell" in keys:
            res.append(_wrap(Y[5] - T["ell"]))
        ineq = []                                       # same order as Problem.ineq_vals
        if key[6]:
            ineq.append((t_end - w - dt) / DAY_TO_SEC / 100.0)
        if key[7]:
            ineq.append((P["dose_max"] - Y[7]) / S["dose"])
        if key[9]:
            ineq.append((P["ddd_max"] - Y[8]) / S["ddd"])
        if key[8]:
            ineq.append((nlp.RP_VIOL_MAX - Y[ny]) / nlp.RP_VIOL_MAX)
        return jnp.concatenate([jnp.atleast_1d(obj), jnp.stack(res), jnp.stack(ineq) if ineq else jnp.zeros(0)])

    fns = (jax.jit(outputs), jax.jit(jax.jacrev(outputs)), len(keys))
    _CACHE[key] = fns
    return fns


def _params(prob):
    return {"y0": jnp.asarray(prob.y0, dtype=float),
            "targets": {k: jnp.asarray(float(v)) for k, v in prob.targets.items()},
            "t_end": jnp.asarray(float(prob.t_end or 0.0)),
            "dose_max": jnp.asarray(float(prob.dose_max or 0.0)),
            "ddd_max": jnp.asarray(float(prob.ddd_max or 0.0)),
            "w_fixed": jnp.asarray(float(prob.w_fixed or 0.0)),
            "r_floor": jnp.asarray(R_EARTH + float(prob.rp_floor_alt or -1e4))}


class Evaluator:
    """Drop-in for nlp._Evaluator with exact (reverse-mode) Jacobians."""

    def __init__(self, prob):
        self.fv, self.fj, self.nr = _compiled(prob)
        self.P = _params(prob)
        self.key_v = self.key_j = None
        self.nfev = 0

    def _split(self, o):
        return o[0], o[1:1 + self.nr], o[1 + self.nr:]

    def _value(self, z):
        k = z.tobytes()
        if k != self.key_v:
            self.v = self._split(np.asarray(self.fv(jnp.asarray(z), self.P)))
            self.key_v = k
            self.nfev += 1
        return self.v

    def _jac(self, z):
        k = z.tobytes()
        if k != self.key_j:
            self.j = self._split(np.asarray(self.fj(jnp.asarray(z), self.P)))
            self.key_j = k
            self.nfev += 1
        return self.j

    def f(self, z): return float(self._value(z)[0])
    def g(self, z): return self._jac(z)[0]
    def ceq(self, z): return self._value(z)[1]
    def jeq(self, z): return self._jac(z)[1]
    def cin(self, z): return self._value(z)[2]
    def jin(self, z): return self._jac(z)[2]
