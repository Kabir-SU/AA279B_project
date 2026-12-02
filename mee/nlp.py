"""Per-satellite NLP over the averaged MEE dynamics, solved with SLSQP.

Decision vector z (scaled):
    [w_days]  (omitted when w is fixed)
    dt_days                         thrust-arc duration
    lam (n_nodes x 5) in [-1, 1]    costate nodes (lp, lf, lg, lh, lk)
    eta (n_nodes) in [-0.05, 0.95]  effectivity cut-offs (only when cfg.use_eta)

The Jacobian is built by forward differences with ALL perturbed decision
vectors pushed through one batched propagation (averaged.propagate).
"""

from dataclasses import dataclass, field, replace
import numpy as np
from scipy.optimize import minimize

from constants import DAY_TO_SEC
from astro import wrap_to_pi
from mee import averaged as av

FD_STEP = {"w": 1e-5, "dt": 1e-5, "lam": 1e-6, "eta": 1e-5}
OBJ_SCALE = {"time": 100.0, "fuel": 100.0, "dose": 100.0}   # days, kg, rad


@dataclass
class Problem:
    y0: np.ndarray                      # (8,) averaged state at t=0
    sc: av.Spacecraft
    cfg: av.Config
    targets: dict                       # subset of p, f, g, h, k, ell, inc, raan
    objective: str = "fuel"             # time | fuel | dose
    t_end: float = None                 # T_ops [s]; None -> stop at arc end
    n_nodes: int = 6
    w_fixed: float = None               # [s]; None -> w is a decision variable
    dose_max: float = None              # [rad] epsilon-constraint
    dt_bounds: tuple = (20.0, 400.0)    # days
    name: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def free_w(self):
        return self.w_fixed is None

    def nz(self):
        return int(self.free_w) + 1 + 5 * self.n_nodes + (self.n_nodes if self.cfg.use_eta else 0)

    # -- packing ---------------------------------------------------------
    def unpack(self, Z):
        Z = np.atleast_2d(Z)
        B, i = Z.shape[0], 0
        if self.free_w:
            w = Z[:, 0] * DAY_TO_SEC
            i = 1
        else:
            w = np.full(B, self.w_fixed)
        dt = Z[:, i] * DAY_TO_SEC
        i += 1
        lam = Z[:, i:i + 5 * self.n_nodes].reshape(B, self.n_nodes, 5)
        i += 5 * self.n_nodes
        eta = Z[:, i:i + self.n_nodes] if self.cfg.use_eta else np.zeros((B, self.n_nodes))
        return w, dt, lam, eta

    def pack(self, w, dt, lam, eta):
        parts = ([w / DAY_TO_SEC] if self.free_w else []) + [dt / DAY_TO_SEC]
        parts = [np.atleast_1d(x) for x in parts] + [np.ravel(lam)]
        if self.cfg.use_eta:
            parts.append(np.ravel(eta))
        return np.concatenate(parts)

    def steps(self):
        s = ([FD_STEP["w"]] if self.free_w else []) + [FD_STEP["dt"]]
        s += [FD_STEP["lam"]] * (5 * self.n_nodes)
        if self.cfg.use_eta:
            s += [FD_STEP["eta"]] * self.n_nodes
        return np.array(s)

    def bounds(self):
        tmax = (self.t_end / DAY_TO_SEC) if self.t_end else 1e4
        b = ([(0.0, tmax)] if self.free_w else []) + [self.dt_bounds]
        b += [(-1.0, 1.0)] * (5 * self.n_nodes)
        if self.cfg.use_eta:
            b += [(-0.05, 0.95)] * self.n_nodes
        return b

    # -- evaluation ------------------------------------------------------
    def propagate(self, Z, history=False):
        w, dt, lam, eta = self.unpack(Z)
        t_end = None if self.t_end is None else np.full(w.shape, self.t_end)
        return av.propagate(self.y0, w, dt, lam, eta, t_end, self.sc, self.cfg, history=history)

    def residuals(self, Y):
        t = self.targets
        out = []
        if "p" in t:
            out.append(Y[:, 0] / t["p"] - 1.0)
        for i, key in ((1, "f"), (2, "g"), (3, "h"), (4, "k")):
            if key in t:
                out.append(Y[:, i] - t[key])
        if "inc" in t:
            out.append(Y[:, 3] ** 2 + Y[:, 4] ** 2 - np.tan(0.5 * t["inc"]) ** 2)
        if "raan" in t:
            out.append(wrap_to_pi(np.arctan2(Y[:, 4], Y[:, 3]) - t["raan"]))
        if "ell" in t:
            out.append(wrap_to_pi(Y[:, 5] - t["ell"]))
        return np.stack(out, axis=1)

    def objective_vals(self, Z, Y):
        _, dt, _, _ = self.unpack(Z)
        if self.objective == "time":
            return dt / DAY_TO_SEC / OBJ_SCALE["time"]
        if self.objective == "fuel":
            return (self.y0[6] - Y[:, 6]) / OBJ_SCALE["fuel"]
        return Y[:, 7] / OBJ_SCALE["dose"]

    def ineq_vals(self, Z, Y):
        w, dt, _, _ = self.unpack(Z)
        out = []
        if self.t_end is not None:
            out.append((self.t_end - w - dt) / DAY_TO_SEC / 100.0)
        if self.dose_max is not None:
            out.append((self.dose_max - Y[:, 7]) / OBJ_SCALE["dose"])
        return np.stack(out, axis=1) if out else np.zeros((Z.shape[0], 0))


class _Evaluator:
    """Caches value + batched forward-difference Jacobian at the last z."""

    def __init__(self, prob):
        self.prob = prob
        self.h = prob.steps()
        self.key_v = self.key_j = None
        self.nfev = 0

    def _value(self, z):
        k = z.tobytes()
        if k != self.key_v:
            Z = z[None, :]
            Y = self.prob.propagate(Z)
            self.v = (self.prob.objective_vals(Z, Y)[0], self.prob.residuals(Y)[0],
                      self.prob.ineq_vals(Z, Y)[0])
            self.key_v = k
            self.nfev += 1
        return self.v

    def _jac(self, z):
        k = z.tobytes()
        if k != self.key_j:
            n = z.size
            Z = np.repeat(z[None, :], n + 1, axis=0)
            Z[1:] += np.diag(self.h)
            Y = self.prob.propagate(Z)
            J = self.prob.objective_vals(Z, Y)
            R = self.prob.residuals(Y)
            I = self.prob.ineq_vals(Z, Y)
            dR = R[1:] - R[0]
            # ell / raan residuals are wrapped: undo any 2pi jump in the difference
            dR = wrap_to_pi(dR)
            self.j = ((J[1:] - J[0]) / self.h, (dR / self.h[:, None]).T,
                      ((I[1:] - I[0]) / self.h[:, None]).T)
            self.v = (J[0], R[0], I[0])
            self.key_j = self.key_v = k
            self.nfev += n + 1
        return self.j

    def f(self, z): return self._value(z)[0]
    def g(self, z): return self._jac(z)[0]
    def ceq(self, z): return self._value(z)[1]
    def jeq(self, z): return self._jac(z)[1]
    def cin(self, z): return self._value(z)[2]
    def jin(self, z): return self._jac(z)[2]


def solve(prob, z0, maxiter=200, ftol=1e-9, verbose=False):
    ev = _Evaluator(prob)
    cons = [{"type": "eq", "fun": ev.ceq, "jac": ev.jeq}]
    if ev.cin(z0).size:
        cons.append({"type": "ineq", "fun": ev.cin, "jac": ev.jin})
    z0 = np.clip(z0, [b[0] for b in prob.bounds()], [b[1] for b in prob.bounds()])
    res = minimize(ev.f, z0, jac=ev.g, method="SLSQP", bounds=prob.bounds(),
                   constraints=cons, options={"maxiter": maxiter, "ftol": ftol, "disp": verbose})
    return summarize(prob, res.x, success=bool(res.success), message=str(res.message),
                     nit=int(res.nit), nfev=ev.nfev)


def summarize(prob, z, **info):
    """Everything needed to plot / validate / warm-start, as plain arrays."""
    Y, hist = prob.propagate(z[None, :], history=True)
    w, dt, lam, eta = prob.unpack(z[None, :])
    res = prob.residuals(Y)[0]
    y_dep = av.coast(np.asarray(prob.y0, float)[None, :], w, prob.cfg)[0]
    y_arr = hist["y_arrive"][0]
    out = dict(
        name=prob.name, z=z, objective=prob.objective, use_eta=prob.cfg.use_eta,
        w=float(w[0]), dt=float(dt[0]), lam_nodes=lam[0], eta_nodes=eta[0],
        t_end=prob.t_end if prob.t_end is not None else float(w[0] + dt[0]),
        y0=np.asarray(prob.y0, float), y_dep=y_dep, y_arr=y_arr, y_end=Y[0],
        t_arc=hist["t_arc"][0], y_arc=hist["y_arc"][0], duty=hist["duty"][0],
        fuel=float(prob.y0[6] - Y[0, 6]), dose=float(Y[0, 7]),
        dose_transfer=float(y_arr[7] - y_dep[7]),
        resid=res, resid_norm=float(np.linalg.norm(res)),
        thrust_N=prob.sc.thrust_N, isp_s=prob.sc.isp_s, jd0=prob.cfg.jd0,
        dose_max=np.nan if prob.dose_max is None else prob.dose_max,
        target_keys=np.array(sorted(prob.targets)), **prob.meta,
    )
    out.update(info)
    return out


def scan_root(fun, lo, hi, n=40):
    """Brent root of a scalar function on [lo, hi] (first sign change on a scan)."""
    from scipy.optimize import brentq
    xs = np.linspace(lo, hi, n)
    fs = np.array([fun(x) for x in xs])
    idx = np.nonzero(np.sign(fs[:-1]) * np.sign(fs[1:]) < 0)[0]
    # ignore spurious sign changes from the +-pi wrap (large jumps)
    idx = [i for i in idx if abs(fs[i] - fs[i + 1]) < np.pi]
    if not idx:
        return None
    i = idx[int(np.argmin(np.abs(xs[idx] - 0.5 * (lo + hi))))]
    return brentq(fun, xs[i], xs[i + 1], xtol=1e-9)


def with_eta(prob, z, eta0=-0.05, **changes):
    """Copy of prob with effectivity coasting on, and z extended accordingly."""
    w, dt, lam, eta = prob.unpack(z[None, :])
    new = replace(prob, cfg=replace(prob.cfg, use_eta=True), **changes)
    eta_new = eta[0] if prob.cfg.use_eta else np.full(prob.n_nodes, eta0)
    return new, new.pack(w[0], dt[0], lam[0], eta_new)
