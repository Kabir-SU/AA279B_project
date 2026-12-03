# Interactive figures

Plotly companions to the study. Each page is generated from the repository's
own functions — `scenarios.branch_comparison` for the mass model,
`astro.coe_to_cart` for the Walker geometry, the seven-state propagator for
the trajectories — so a figure cannot disagree with `scenarios/results.md`
without the code changing first.

```bash
pip install -r visualization-pages/requirements.txt
PYTHONPATH=. python3 visualization-pages/build.py   # seconds
open visualization-pages/index.html
```

| Page | Shows |
|---|---|
| `crossover.html` | Wet mass vs deadline for both branches, specific mass on a slider |
| `trapezoid.html` | Phase and node response to the same Δa, coast duration on a slider |
| `cape_transfer.html` | Open-loop decaying at the 120 km guard against feedback arriving |
| `orbit_3d.html` | The same two transfers as moving osculating orbits, animated |
| `steering.html` | Throttle and thrust direction over time, plus one revolution in 3-D |
| `walker_shell.html` | The 24/6/1 shell in 3-D with one satellite's measured slot error |

## Steering explainers

A second set, longer-form: prose and figures interleaved rather than one
figure with a caption. Each opens with the mechanism — what the law does to
an orbit, built from the repository's own functions — and then shows what it
did in a real propagation.

| Page | Shows |
|---|---|
| `steering_overview.html` | The shared contract, what each law closes on, which to reach for |
| `edelbaum.html` | The yaw profile, the thrust cone in 3-D, and the uncontrolled eccentricity |
| `ruggiero.html` | Three elements competing for one thrust vector, resolved by time-to-go |
| `costate.html` | Pitch and yaw from a Hamiltonian, and the costates SLSQP found |
| `phasing.html` | Bang-bang trapezoids, J2 nodal drift, and the planner's systematic bias |

These use `_style.write_page`, which interleaves prose sections with figure
cards; the single-figure pages above keep using `write`/`write_multi`.

The phasing page's module is `j2_phasing.py`, not `phasing.py`. When it was
written the repository's phasing module was a top-level `phasing.py`, and
`build.py` puts this directory first on `sys.path`, so a page of the same name
would have shadowed it. That module is now `lowthrust.phasing`, so a clash is
no longer possible, but `build.py` still puts this directory first: a page
named after any remaining top-level module (`sim`, `plots`, `astro`, …)
would still shadow it.

## Data

`data/cape.json` holds two propagated Cape → SSO trajectories, 500 samples
each, carrying elements, the orbit orientation needed to draw them, and the
throttle and thrust direction read from the steering laws at every sample.
It also carries three dense single revolutions per run for the geometry
figure. It is committed because producing it costs two full propagations
(about six minutes); the pages themselves rebuild in seconds. Re-export when
the steering laws or `scenarios/_sso.py` change:

```bash
PYTHONPATH=. python3 visualization-pages/export_cape.py
```

`data/costate.json` holds the Kluever Case A solution for `costate.html`:
the averaged NLP result, 41 samples of elements and costates, and five
one-revolution sweeps of the steering angles in both the quasi-circular and
complete forms. About 100 seconds, almost all of it SLSQP.

`data/phasing.json` holds the six-satellite RAAN-phasing run for
`phasing.html` — 600 samples each of semimajor axis, node, nodal rate and
mass, plus the closed-form plan. About 60 seconds.

```bash
PYTHONPATH=. python3 visualization-pages/export_costate.py
PYTHONPATH=. python3 visualization-pages/export_phasing.py
```

Both reproduce the numbers in `scenarios/results.md` exactly — Case A at
204.638 d and Δv 5.8946 km/s, the phasing errors at +0.249° through
+1.374° — which is the check that they are running the same code the
scenarios do.

### `costate.html` is pinned to the classical three-costate formulation

`export_costate.py` reads `result.elements` as `(a, e, i, Ω, ω, m)` by
position and calls `avg._steering_qc` / `_steering_complete` by name, and
`costate.py` plots `a·λ_a`, `λ_e`, `λ_i` as three named curves. A
modified-equinoctial rewrite — six elements `(p, f, g, h, k, L)` and five
costates — changes all of that, so both files need porting rather than
re-running. The exporter checks the shape up front and exits with that
message instead of producing a figure that looks plausible and is wrong.

Two of the findings on that page are specific to the classical formulation
and should simply disappear under MEE, which makes them useful acceptance
tests for the rewrite: eccentricity reaching −0.0816 mid-transfer is a
magnitude going negative, which `(f, g)` cannot do; and the quasi-circular
yaw law diverging from the complete one by 52° comes from its `λ_e = 0`
assumption, which MEE has no need of. If the ECI validation still arrives at
e ≈ 0.056 afterwards, the cause is somewhere else.

## Why osculating orbits, not flown paths

`orbit_3d.html` animates the osculating orbit rather than the trajectory.
The transfer is roughly 800 revolutions; drawn directly it is an opaque ball
of wool. The instantaneous ellipse shows the thing that actually decides the
outcome — one stays circular and climbs, the other stretches until perigee
reaches the guard.

## Scope of what is measured

`walker_shell.html` marks 24 slots, but only `w1_0` carries flight data —
the 162.31° error and its 0.28° correction are measured in
`gps_deployment --mode one --phase-days 40`. The other 23 markers are exact
Walker geometry. The full shell has not been flown with phase stages.

`plotly` is deliberately absent from `requirements.txt`: the simulator, the
tests and `regenerate_plots.py` do not need it, and these pages are
committed pre-built so a reader never has to install anything.
