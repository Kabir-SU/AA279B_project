"""SLSQP NLP wrapper around the averaged dynamics in avg.py.

Decision vector: node values of (a·λ_a, λ_e, λ_i) + final time t_f.
Nodes are linearly interpolated in normalized semi-major-axis progress
p = (a − a_0)/(a_target − a_0), clamped to [0, 1] (paper §5.2.4; our plan
chooses SMA-progress over node index so interpolation is monotone and
bounded throughout the transfer).

Only (a, e, i) are constrained at t_f. RAAN and arg. perigee drift freely.
"""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize

from avg import propagate_averaged
from constants import DAY_TO_SEC, JD_J2000


@dataclass
class TransferResult:
    success: bool
    message: str
    lambda_nodes: np.ndarray    # (n_nodes, 3) stored as (a·λ_a, λ_e, λ_i)
    t_f: float                  # seconds
    cost: float
    times: np.ndarray           # (M,)
    elements: np.ndarray        # (M, 6) [a, e, i, Ω, ω, m]
    eclipse: bool = False
    departure_date: float = JD_J2000
    steering: str = "quasi_circular"


def make_lambda_fn(lambda_nodes, a_0, a_target):
    """Return lambda_fn(t, a) that linearly interpolates (a·λ_a, λ_e, λ_i)
    in normalized SMA progress p = (a − a_0)/(a_target − a_0) ∈ [0, 1].
    Returns (λ_a, λ_e, λ_i) with λ_a = (a·λ_a)/a.
    """
    n_nodes = lambda_nodes.shape[0]
    denom = a_target - a_0

    def lambda_fn(t, a):     # noqa: ARG001 - t kept for API symmetry
        del t
        if not np.isfinite(a):
            a = a_0
        p = 0.0 if denom == 0.0 else (a - a_0) / denom
        p = min(max(p, 0.0), 1.0)
        idx_f = p * (n_nodes - 1)
        lo = int(np.floor(idx_f))
        hi = min(lo + 1, n_nodes - 1)
        frac = idx_f - lo
        node = (1.0 - frac) * lambda_nodes[lo] + frac * lambda_nodes[hi]
        a_la, le, li = node
        la = a_la / max(a, 1.0)
        return (la, le, li)

    return lambda_fn


def _default_guess(initial, target, n_nodes):
    """Edelbaum-style initial guess: a·λ_a ≈ −1 everywhere, λ_e tiny,
    λ_i linear from 2 tan(Δi/2) at a_0 to 5× that at a_t (rough match to
    paper Fig 5.6, which shows λ_i growing ~10× from start to end as the
    orbit speed drops). Sign follows (i_0 − i_t): positive λ_i drives
    di/dt < 0 per paper Fig 5.3."""
    _, _, i_0, _, _ = initial
    _, _, i_t, _, _ = target
    nodes = np.zeros((n_nodes, 3))
    nodes[:, 0] = -1.0                     # a·λ_a
    nodes[:, 1] = 1e-3                     # λ_e (small, positive)
    lam_i_start = 2.0 * np.tan(0.5 * (i_0 - i_t))        # signed
    lam_i_end = 5.0 * lam_i_start
    nodes[:, 2] = np.linspace(lam_i_start, lam_i_end, n_nodes)
    return nodes


def optimize_transfer(initial, target, mass_0, thrust_params,
                      n_nodes=3, objective="time",
                      t_f_bounds=(1.0 * DAY_TO_SEC, 300.0 * DAY_TO_SEC),
                      t_f_guess=None,
                      lambda_guess=None,
                      n_steps=40, n_quad=20, j2=True,
                      eclipse=False, departure_date=JD_J2000,
                      steering="quasi_circular",
                      maxiter=100, ftol=1e-8, verbose=False):
    """Solve the NLP.

    initial, target : (a, e, i, Ω, ω) tuples [km, -, rad, rad, rad]
    mass_0          : initial mass [kg]
    thrust_params   : (power_W, eta, isp_s)
    n_nodes         : number of costate nodes
    objective       : "time" or "fuel"
    """
    a_0 = initial[0]
    a_t = target[0]
    e_t = target[1]
    i_t = target[2]

    if lambda_guess is None:
        lambda_guess = _default_guess(initial, target, n_nodes)
    lambda_guess = np.asarray(lambda_guess, dtype=float).reshape(n_nodes, 3)

    if t_f_guess is None:
        t_f_guess = 0.5 * (t_f_bounds[0] + t_f_bounds[1])

    # Scalings for decent SLSQP conditioning
    a_scale = max(abs(a_t - a_0), 1.0)
    e_scale = max(abs(e_t) + 0.1, 0.1)
    i_scale = max(abs(i_t - initial[2]) + np.deg2rad(1.0), np.deg2rad(1.0))
    tf_scale = DAY_TO_SEC

    def unpack(x):
        nodes = x[:3 * n_nodes].reshape(n_nodes, 3)
        t_f = x[-1] * tf_scale
        return nodes, t_f

    # Memoize the last propagation so cost + constraints share one call.
    _cache = {"x": None, "times": None, "states": None}

    def propagate(x):
        key = x.tobytes()
        if _cache["x"] == key:
            return _cache["times"], _cache["states"]
        nodes, t_f = unpack(x)
        lam_fn = make_lambda_fn(nodes, a_0, a_t)
        times, states = propagate_averaged(
            initial, mass_0, lam_fn, thrust_params,
            (0.0, t_f), n_steps=n_steps, j2=j2, n_quad=n_quad,
            eclipse=eclipse, departure_date=departure_date,
            steering=steering,
        )
        _cache["x"] = key
        _cache["times"] = times
        _cache["states"] = states
        return times, states

    def cost(x):
        _, t_f = unpack(x)
        if objective == "time":
            return t_f / tf_scale
        _, states = propagate(x)
        # Negative final mass fraction (minimize = maximize mass remaining)
        return -states[-1, 5] / mass_0

    def constraint_vec(x):
        _, states = propagate(x)
        a_f, e_f, i_f = states[-1, 0], states[-1, 1], states[-1, 2]
        return np.array([
            (a_f - a_t) / a_scale,
            (e_f - e_t) / e_scale,
            (i_f - i_t) / i_scale,
        ])

    x0 = np.concatenate([lambda_guess.flatten(), [t_f_guess / tf_scale]])
    bounds = [(None, None)] * (3 * n_nodes) + [
        (t_f_bounds[0] / tf_scale, t_f_bounds[1] / tf_scale)
    ]

    result = minimize(
        cost, x0,
        method="SLSQP",
        constraints=[{"type": "eq", "fun": constraint_vec}],
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": ftol, "disp": verbose},
    )

    nodes, t_f = unpack(result.x)
    times, states = propagate(result.x)  # cached from final evaluation
    return TransferResult(
        success=bool(result.success),
        message=str(result.message),
        lambda_nodes=nodes,
        t_f=float(t_f),
        cost=float(result.fun),
        times=times,
        elements=states,
        eclipse=eclipse,
        departure_date=departure_date,
        steering=steering,
    )
