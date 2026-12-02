# Interactive figures

Plotly companions to the study. Each page is generated from the repository's
own functions — `scenarios.branch_comparison` for the mass model,
`astro.coe_to_cart` for the Walker geometry, the seven-state propagator for
the trajectories — so a figure cannot disagree with `scenarios/results.md`
without the code changing first.

```bash
pip install plotly
PYTHONPATH=. python3 visualization-pages/build.py   # seconds
open visualization-pages/index.html
```

| Page | Shows |
|---|---|
| `crossover.html` | Wet mass vs deadline for both branches, specific mass on a slider |
| `trapezoid.html` | Phase and node response to the same Δa, coast duration on a slider |
| `cape_transfer.html` | Open-loop decaying at the 120 km guard against feedback arriving |
| `walker_shell.html` | The 24/6/1 shell in 3-D with one satellite's measured slot error |

## Data

`data/cape.json` holds two propagated Cape → SSO trajectories, 500 samples
each. It is committed because producing it costs two full propagations
(about six minutes); the pages themselves rebuild in seconds. Re-export when
the steering laws or `scenarios/_sso.py` change:

```bash
PYTHONPATH=. python3 visualization-pages/export_cape.py
```

## Scope of what is measured

`walker_shell.html` marks 24 slots, but only `w1_0` carries flight data —
the 162.31° error and its 0.28° correction are measured in
`gps_deployment --mode one --phase-days 40`. The other 23 markers are exact
Walker geometry. The full shell has not been flown with phase stages.

`plotly` is deliberately absent from `requirements.txt`: the simulator, the
tests and `regenerate_plots.py` do not need it, and these pages are
committed pre-built so a reader never has to install anything.
