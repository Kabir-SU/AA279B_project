# Constellation Orbit Propagator

Vectorized multi-satellite orbit propagator with Earth as the central body. Supports J2 oblateness and piecewise-exponential atmospheric drag (Earth-rotation aware). Walker T/P/F constellation generator and reusable plot panels included.

Phase 1 of a larger low-thrust constellation optimization pipeline.

## Install

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

From the repo root:

```bash
# Enforced checks (fast).
python -m pytest

# Re-run every scenario and regenerate scenarios/plots/.
# --fast skips anything over a minute; --only filters by name.
python regenerate_plots.py

# Verification suite: two-body closure, J2 nodal regression, drag decay,
# Walker geometry, vectorization scaling.
python -m example

# Sample scenario: Walker 24/6/2 at 700 km LEO, 1 day, J2 + drag.
# Writes PNGs under scenarios/plots/walker_leo/ and shows them interactively.
python -m scenarios.walker_leo
```

## Core API

```python
import numpy as np
from sim import Satellite, Simulator, walker
from plots import summary

# Walker T/P/F constellation (or build a list of Satellite objects by hand)
sats = walker(
    T=24, P=6, F=2, a=7078.0, e=0.0, inc_deg=55.0, mass=500.0, area=5.0, cd=2.2
)

sim = Simulator(sats, perturbations=("J2", "drag"), earth_rotation=True)
times, states = sim.propagate(
    t_span=(0.0, 86400.0), t_eval=np.linspace(0, 86400.0, 1000)
)
# states has shape (N_sats, N_STATES, M_times): ECI position [km], velocity [km/s], mass [kg]

summary(times, states, sats, name="my_run")
```

## Thrust commands
A satellite thrusts only when given a `thrust_command(t, state) -> (throttle, direction)`
callback; throttle is continuous in [0, 1] and `Thruster.min_thrust` acts as a deadband
below which it returns zero. Mass is depleted in the propagator and stops at `dry_mass`.

## Impulsive deployment

`transfers.py`, `burns.py` and `impulsive/deployment.py` plan optimal impulsive deployment from a shared
parking orbit into a Walker shell. `scenarios/gps_impulsive.py` runs it:

```bash
python -m scenarios.gps_impulsive --mode full --deadline 5      # 24 satellites
python -m scenarios.gps_impulsive --transfer bielliptic --deadline 8
python -m scenarios.gps_impulsive --wait-only                   # no phasing
```

Two facts drive the design. From an **equatorial** parking orbit a departure burn
puts the line of nodes through the burn point, so RAAN costs no propellant and the
wait for it never exceeds one parking revolution. The slot phase is not free the
same way: an apsis-to-apsis transfer arrives a whole number of half revolutions
after departure, so matching RAAN and slot phase at one epoch is two conditions on
one unknown. They close only at a beat between the parking repeat (5407 s) and the
slot period (43121 s), which takes months — longer than a 300 km parking orbit
survives. A small phasing maneuver at the target removes the residual instead, and
costs well under 1% of the transfer.

Plans come from secular J2 geometry and are then calibrated against the propagator,
because patched two-body geometry does not fly as planned:

| Correction | Size | Error it removes if skipped |
|---|---|---|
| Apsis aim bias (J2 lowers the transfer apogee) | +86 km | 86 km in `a`, growing to 16° of phase over a 4.5 day drift |
| Transfer node regression | +0.093° | 0.36° RAAN |
| Argument-of-latitude advance | +0.026° | 0.2° phase |
| Osculating minus mean semimajor axis | +1.67 km | 0.068°/day slot drift; phasing delivers 43% of its sizing |

`Burn` accepts a callable so a burn can target the state it actually executes
from (`target_apsis`, `target_axis`, `target_circular`) rather than apply a stale
vector. With all of it in place the full 24-satellite deployment lands every
satellite inside 0.07° RAAN and 0.19° phase in 4.97 days.

## Adding a scenario

Copy `scenarios/walker_leo.py` and adjust the constellation / horizon / perturbations:

```python
import numpy as np
from sim import Simulator, walker
from constants import DAY_TO_SEC
from plots import summary

NAME = "my_scenario"


def run():
    sats = walker(
        T=..., P=..., F=..., a=..., e=..., inc_deg=..., mass=..., area=..., cd=2.2
    )
    sim = Simulator(sats, perturbations=("J2", "drag"))
    times, states = sim.propagate(
        (0.0, DAY_TO_SEC), t_eval=np.linspace(0, DAY_TO_SEC, 1000)
    )
    summary(times, states, sats, name=NAME)


if __name__ == "__main__":
    run()
```

Then: `python -m scenarios.my_scenario`.

## Modules

| File | Purpose |
|---|---|
| `constants.py` | Physical constants + piecewise-exponential atmosphere table |
| `astro.py` | Classical ↔ Cartesian element conversions, Kepler solver, PQW rotations |
| `dynamics.py` | Vectorized accelerations: central body + J2 + drag |
| `sim.py` | `Satellite`, `walker()`, `Simulator.propagate()` |
| `burns.py` | Impulsive burn primitive, targeted burn commands, Tsiolkovsky mass update |
| `transfers.py` | Hohmann/bielliptic plane-split transfers and the burns that realize them |
| `sizing.py` | Chemical and electric stage sizing at fixed delivered payload |
| `impulsive/deployment.py` | Walker slots, departure/phasing optimization, transfer calibration, slot assignment |
| `lowthrust/planner.py` | Averaged low-thrust planning: Edelbaum powered arcs, Apa Algorithms 1-2, drift-orbit optimization |
| `impulsive/planner.py` | Impulsive mirror of `lowthrust/planner.py`, same architecture with patched-conic arcs |
| `lowthrust/control.py` | Thrust steering laws: the execution layer turning a plan into `(throttle, direction)` |
| `lowthrust/phasing.py` | RAAN phasing by differential J2 drift: closed-form trapezoid in semimajor axis |
| `lowthrust/phasing_ms.py` | Same, solved per satellite against the real sim; removes the closed form's bias |
| `avg.py` | Orbital-averaged Gauss VOP (Kluever) with quasi-circular steering and eclipse gating |
| `optimize.py` | SLSQP over costate nodes on top of `avg.py`; minimum-time or minimum-fuel transfers |
| `sun.py` | Low-precision Sun ephemeris (Vallado 4e Alg. 29) and cylindrical Earth-shadow test |
| `plots.py` | `plot_trajectories_3d`, `plot_elements`, `plot_altitude`, `plot_ground_tracks`, `summary()` |
| `example.py` | Printed verification demos (the enforced checks live in `tests/`) |
| `regenerate_plots.py` | Re-runs every scenario to rebuild the figures under `scenarios/plots/` |
| `tests/` | pytest suite: element conversions, propagator, transfers, phasing closure, steering, Sun/eclipse |
| `scenarios/` | One script per scenario; outputs land in `scenarios/plots/` |

## Model notes

- **Integrator**: `scipy.integrate.solve_ivp` with DOP853. `Simulator` defaults to
  `rtol=atol=1e-12`; the scenarios override this to 1e-9/1e-11 or looser, since a
  multi-day 24-satellite run at 1e-12 costs far more than its accuracy is worth.
- **J2**: Vallado closed-form perturbing acceleration (Eq. 8-37).
- **Atmosphere**: Vallado Table 8-4 piecewise exponential, 0-1000 km. Returns zero above.
- **Drag**: `a = -½ρ(C_dA/m)|v_rel|v_rel` with `v_rel = v − ω_⊕ × r` (toggle via `earth_rotation=False`).
- **Walker**: standard T/P/F — RAAN spacing 360°/P, in-plane spacing 360°/(T/P), inter-plane phase F·360°/T.
- **Steering**: `lowthrust.control.ruggiero_feedback` closes on target `a`, `e`, `i` from the
  Gauss equations (Ruggiero Tables 1 and 4). RAAN is deliberately not controlled —
  it is cheaper as a separate drift maneuver (`lowthrust/phasing.py`).

## Status

| Workstream | State |
|---|---|
| Impulsive deployment | Working, propagator-validated on all six planes |
| Impulsive deployment with noise | Not started |
| Low-thrust orbit change | **a, e, i work** under `ruggiero`: GPS reaches 20198 km / e = 1e-4 / 54.94 deg, Cape SSO 596.6 km / e = 9e-4 / 97.793 deg. Open-loop still ends at e = 0.15 (GPS) and decays outright on the 46 deg Cape transfer |
| Low-thrust RAAN | Separate maneuver (`lowthrust/phasing.py`), not the controller. Closed form 1.4 deg worst, `--ms` 0.12 deg |
| Low-thrust slot phase | Closed by a second drift stage (`--phase-days`): 162 deg -> **0.28 deg** in 40 d for 0.18 kg |
| Averaged planning | `avg.py` reproduces Kluever Case A to 2.8% on time, 0.7% on mass ratio |
| Low-thrust orbit change with noise | Thrust execution noise on Vandenberg SSO (`scenarios/thrust_noise.py`): Ruggiero holds arrival to 0.06 km / 0.0003 deg spread at 5%, 3 deg; open loop spreads 2.8 km and arrives 13.5 km low. Injection and navigation error not started |
| Comparison | **Done**: `scenarios/branch_comparison.py`. Electric crosses over at ~73 d and is 2.9x lighter at 240 d; below ~40 d it cannot close at any vehicle size |

Next steps are one line each in
[docs/low_thrust_constellation_research.md § Next branch](docs/low_thrust_constellation_research.md#next-branch-work-items).
Findings and provenance for the impulsive branch are in
[docs/impulsive_deployment_findings.md](docs/impulsive_deployment_findings.md).

## Out of scope (deferred)

SRP, third-body (Moon/Sun), tesseral harmonics beyond J2, NRLMSISE-00 atmosphere, variational / sensitivity propagation.