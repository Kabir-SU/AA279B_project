"""Impulsive vs electric wet mass, with a power-chain specific-mass slider.

The study's headline comparison depends on one unsourced constant, the
electric specific mass. This makes that dependence visible: every trace is
the same closed form `scenarios.branch_comparison` uses, evaluated at a
different kg/kW.
"""

import numpy as np
import plotly.graph_objects as go
from _style import ELECTRIC, IMPULSIVE, layout, write
from scenarios.branch_comparison import (
    ELECTRIC_DV,
    electric_vehicle,
    impulsive_dv,
    impulsive_vehicle,
)

PAYLOAD = 400.0
ALPHAS = [10, 14, 18, 20, 24, 28, 32]      # kg/kW, the realistic band
DEFAULT = ALPHAS.index(20)
DAYS = np.arange(18, 251, 2.0)


def build():
    dv = {d: impulsive_dv(float(d)) for d in DAYS}
    imp = [impulsive_vehicle(PAYLOAD, dv[d]).wet for d in DAYS]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=DAYS, y=imp, name="impulsive", mode="lines",
        line={"color": IMPULSIVE, "width": 3},
        hovertemplate="%{x:.0f} d<br>%{y:,.0f} kg<extra>impulsive</extra>",
    ))
    for a in ALPHAS:
        xs, ys = [], []
        for d in DAYS:
            v = electric_vehicle(PAYLOAD, ELECTRIC_DV, float(d), alpha=a)
            if v:
                xs.append(d)
                ys.append(v[0])
        fig.add_trace(go.Scatter(
            x=xs, y=ys, name=f"electric, {a} kg/kW", mode="lines",
            line={"color": ELECTRIC, "width": 3},
            visible=(a == ALPHAS[DEFAULT]),
            hovertemplate="%{x:.0f} d<br>%{y:,.0f} kg<extra>electric</extra>",
        ))

    steps = []
    for i, a in enumerate(ALPHAS):
        vis = [True] + [j == i for j in range(len(ALPHAS))]
        v = electric_vehicle(PAYLOAD, ELECTRIC_DV, 240.0, alpha=a)
        ratio = impulsive_vehicle(PAYLOAD, dv[DAYS[-1]]).wet / v[0]
        floor = next((d for d in DAYS
                      if electric_vehicle(PAYLOAD, ELECTRIC_DV, float(d), alpha=a)), None)
        steps.append({
            "method": "update", "label": f"{a}",
            "args": [{"visible": vis},
                  {"title.text":
                   f"Wet mass per satellite at {PAYLOAD:.0f} kg delivered "
                   f"&mdash; power chain {a} kg/kW "
                   f"(electric {ratio:.2f}x lighter at 240 d, "
                   f"infeasible below {floor:.0f} d)"}],
        })

    fig.update_layout(**layout(
        f"Wet mass per satellite at {PAYLOAD:.0f} kg delivered "
        f"&mdash; power chain {ALPHAS[DEFAULT]} kg/kW",
        "deployment deadline, days", "wet mass per satellite, kg",
        yaxis={"type": "log"},
        sliders=[{"active": DEFAULT, "currentvalue": {"prefix": "specific mass: ",
                      "suffix": " kg/kW"}, "pad": {"t": 50}, "steps": steps}],
    ))
    return write(fig, "crossover",
                 "Impulsive delta-v is sampled live from the drift-orbit optimizer and rises as "
                 "the deadline tightens; electric delta-v is fixed at 8.42 km/s because the "
                 "Edelbaum cost follows the orbit change, not the clock. Across the whole "
                 "10&ndash;30 kg/kW band electric still wins the long deadlines and still cannot "
                 "close the short ones.")


if __name__ == "__main__":
    build()
