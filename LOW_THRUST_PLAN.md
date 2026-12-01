# Low-Thrust Trajectory Optimization via Orbital Averaging (AA279B project — Phase 2)

## Context

The project's end-goal is constellation optimization for low-thrust spacecraft (launch-separation → phasing + inclination). Kluever's paper (`AA279B/low-thrust-trajectory-optimization-using-orbital-averaging-and-control-parameterization.pdf`) describes a direct-NLP method that is a strong fit: it parameterizes **costates** across a few nodes, derives thrust direction from closed-form optimal-control steering laws, averages Gauss' VOP over one revolution, and solves for (costates, t_f) with SQP. Orbit-averaging collapses weeks of real-time thrusting into a short numerical integration.

This phase integrates that method **minimally**: the existing ECI Simulator stays untouched aside from one optional thrust-callback argument. The averaged-dynamics + optimizer live in their own two modules. A demo scenario reproduces the paper's LEO→GEO case, and a validation pass re-runs the optimized control through the real ECI sim.

## Design decisions (from the three forks)

- **Classical elements, quasi-circular steering laws.** Matches the paper's simplified LEO/GEO case. No 1/e singularity to work around — fits constellation work where all orbits are near-circular. Trade-off: eccentric transfers (GTO→GEO) are deferred; add the "complete" control laws later if needed.
- **No eclipse model.** Trapezoidal average spans the full `[0, 2π]` revolution. Overestimates thrust duty cycle by ~30% in LEO, which is a scalar-level error on `t_f` and `Δv`. Explicit about this limitation.
- **Full ECI sim gets a `thrust_fn` callback.** One optional arg to `accelerations()` and `Simulator`. Enables validation: take the optimizer's control law, run it through the real J2+drag sim, and plot the real trajectory alongside the averaged one.

## New files

| File | Purpose |
|---|---|
| `avg.py` | Quasi-circular steering laws + averaged Gauss' VOP + RK4 propagator for mean elements |
| `optimize.py` | NLP setup (SLSQP via `scipy.optimize.minimize`), `optimize_transfer()` entry point |
| `scenarios/leo_to_geo.py` | Paper's LEO→GEO demo; runs the optimizer then validates in the full ECI sim |

## Modified files

| File | Change |
|---|---|
| `dynamics.py` | Add optional `thrust_fn=None` arg to `accelerations()`. If provided, add `thrust_fn(t, state)` (returns `(N, 3)` ECI accel in km/s²) to the total acceleration. |
| `sim.py` | Add optional `thrust_fn=None` to `Simulator.__init__` and plumb through `args=` to `solve_ivp`. |
| `constants.py` | Add `G0 = 9.80665` m/s² for the rocket equation (Isp calcs). |
| `README.md` | Update module map; add a short "Low-thrust optimization" section with the demo invocation. |

## API

```python
# avg.py
def averaged_rates(elements, mass, thrust_params, lambdas, j2=True, n_quad=20):
    """Return (6,) ndarray of averaged rates [da/dt, de/dt, di/dt, dΩ/dt, dω/dt, dm/dt].

    elements      : (a, e, i, Ω, ω) current mean elements
    mass          : spacecraft mass [kg]
    thrust_params : (power_W, eta, isp_s)
    lambdas       : (λ_a, λ_e, λ_i) costates — set the optimal steering direction
    j2            : add secular J2 rates to Ω̇, ω̇ (paper Eqs. 5.13-14)
    n_quad        : trapezoidal quadrature points over θ ∈ [0, 2π]
    """

def propagate_averaged(elements_0, mass_0, lambda_fn, thrust_params, t_span, n_steps=40):
    """Fixed-step RK4 over averaged dynamics from t_span[0] to t_span[1].

    lambda_fn(t, a) → (λ_a, λ_e, λ_i).  Returns times (M,), state (M, 6) with columns
    [a, e, i, Ω, ω, m].
    """

# optimize.py
@dataclass
class TransferResult:
    success: bool
    message: str
    lambda_nodes: np.ndarray       # (n_nodes, 3)
    t_f: float
    cost: float
    times: np.ndarray              # (M,)
    elements: np.ndarray           # (M, 6)

def optimize_transfer(initial, target, mass_0, thrust_params,
                      n_nodes=3, objective="time",
                      t_f_bounds=(DAY_TO_SEC, 300 * DAY_TO_SEC),
                      lambda_guess=None) -> TransferResult:
    """Solve the NLP.

    Decision vars : flatten(lambda_nodes) ++ [t_f]  ⇒  3·n_nodes + 1 unknowns
    Constraints   : a(t_f) = a_target, e(t_f) = e_target, i(t_f) = i_target  (3 eq.)
    Cost          : t_f    (objective="time")
                    −m(t_f) (objective="fuel")
    Backend       : scipy.optimize.minimize(method="SLSQP"), finite-difference gradients
    """

# dynamics.py — minimal addition
def accelerations(t, flat_state, cda_over_m, use_j2, use_drag, earth_rotation,
                  thrust_fn=None):
    # ... existing central-body + J2 + drag ...
    if thrust_fn is not None:
        a += thrust_fn(t, state)   # (N, 3) ECI thrust accel [km/s^2]
    # ...

# scenarios/leo_to_geo.py
result = optimize_transfer(
    initial=(R_EARTH + 549.0, 0.0, np.deg2rad(28.5), 0.0, 0.0),
    target =(42164.0,         0.0, 0.0,              0.0, 0.0),
    mass_0=450.0,
    thrust_params=(10e3, 0.65, 3300.0),   # 10 kW Hall thruster, η=0.65, Isp=3300 s
    objective="time",
)
# Then: build a thrust_fn from result and re-propagate in the ECI Simulator for comparison.
```

## Key mechanics

1. **State**: averaged `[a, e, i, Ω, ω, m]`. True anomaly θ is averaged out.
2. **Averaging**: for each quadrature node θ_k ∈ [0, 2π], compute the optimal (α, β) from the quasi-circular steering law, build the Gauss' VOP rates (paper Eqs. 5.4-5.8 with the quasi-circular simplifications 5.24, 5.30), weight by dt/dθ, and trapezoidally integrate. `n_quad=20` matches the paper.
3. **Secular J2**: analytical closed-form `Ω̇_J2 = −(3nR_E²J2)/(2a²(1−e²)²) cos i` and the matching `ω̇_J2` term. Reuses `MU_EARTH, R_EARTH, J2` from `constants.py`.
4. **Thrust magnitude**: `|a_T| = 2ηP / (m · g₀ · Isp)` from paper Eq. 5.10. Mass depletes at `dm/dt = −2ηP / (g₀ · Isp)²`.
5. **Costate interpolation**: linear in normalized SMA progress `p = (a − a_0)/(a_target − a_0)` so interpolation parameter is monotone and bounded [0, 1] throughout the transfer. Each of the `n_nodes` carries `(λ_a, λ_e, λ_i)`.
6. **Validation callback**: `thrust_fn_from_result(result)` takes `(t, state[N,6])` → `(N, 3)` ECI thrust vector. Internally: `cart_to_coe` → read costates at current `a` → compute (α, β) → rotate NTH→ECI and scale by `|a_T|`. `sim.py` accepts this, and the full J2+drag ECI run produces an independent trajectory for comparison.

## Verification

End-to-end check lives in `scenarios/leo_to_geo.py`:

1. Run `optimize_transfer(...)` with paper's Case A inputs (circular LEO 549 km × 28.5° → GEO, 10 kW / 65% / 3300 s, 450 kg dry).
2. Expect convergence to `t_f ≈ 199 days`, `Δv ≈ 5.675 km/s`, `m_f / m_0 ≈ 0.839` (paper Table). Match within a few percent; small deviation is fine because we skip eclipse.
3. Build `thrust_fn` from the result and propagate the full ECI sim over the same horizon with `perturbations=("J2",)` and `thrust_fn=thrust_fn`.
4. Confirm the ECI-propagated final state is near GEO (SMA within a few hundred km, inclination < 1°). Divergence quantifies the averaging + no-eclipse error.
5. Plot averaged `[a, e, i, Ω, ω, m]` histories; plot 3D ECI trajectory from the validation run using existing `plots.plot_trajectories_3d` where helpful.

Run:
```bash
python -m scenarios.leo_to_geo
```

## Explicitly out of scope (deferred)

- Earth shadow / eclipse (defer; adds quartic root-finder and ~30% duty-cycle correction).
- "Complete" steering laws for eccentric transfers (GTO→GEO).
- Variable-Isp modulation.
- Edelbaum / Kechichian closed-form initial costate guess (ship with a plain heuristic and let SLSQP converge).
- Multi-satellite coupled optimization (constellation phasing comes next — this phase sets up the single-sat primitive).
- Modified-equinoctial rewrite (only if future scenarios need robust near-equatorial handling).
