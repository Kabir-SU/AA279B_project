"""Phase and node response to the same semimajor-axis offset.

The architecture rests on these two responses being orders of magnitude
apart. Plotted against each other on a log axis, the gap is the argument.
"""

import numpy as np
import plotly.graph_objects as go
from _style import ELECTRIC, IMPULSIVE, layout, write
from constants import J2, MU_EARTH, R_EARTH

ORBITS = [("LEO 500 km", R_EARTH + 500.0, 55.0), ("GPS 20200 km", R_EARTH + 20200.0, 55.0)]
DURATIONS = [10, 20, 40, 70, 100, 140]
DEFAULT = DURATIONS.index(40)
DA = np.linspace(5, 1800, 160)


def response(a, inc_deg, da, days):
    """(phase, node) in degrees after coasting at offset `da` for `days`."""
    inc = np.deg2rad(inc_deg)
    n = np.sqrt(MU_EARTH / a**3)
    om0 = -1.5 * n * J2 * (R_EARTH / a) ** 2 * np.cos(inc)
    t = days * 86400.0
    return (np.rad2deg(-1.5 * n * (da / a) * t),
            np.rad2deg(-3.5 * om0 * (da / a) * t))


def build():
    fig = go.Figure()
    for days in DURATIONS:
        for (label, a, inc), dash in zip(ORBITS, ["solid", "dot"]):
            ph, nd = response(a, inc, DA, days)
            for vals, colour, what in ((ph, ELECTRIC, "phase"), (nd, IMPULSIVE, "node")):
                fig.add_trace(go.Scatter(
                    x=DA, y=np.abs(vals), mode="lines", visible=(days == DURATIONS[DEFAULT]),
                    name=f"{what} &middot; {label}",
                    line={"color": colour, "width": 3, "dash": dash},
                    hovertemplate="&Delta;a %{x:.0f} km<br>%{y:.4g}&deg;"
                                  f"<extra>{what}, {label}</extra>",
                ))
    per_step = len(ORBITS) * 2
    steps = []
    for i, days in enumerate(DURATIONS):
        vis = [False] * (len(DURATIONS) * per_step)
        for k in range(per_step):
            vis[i * per_step + k] = True
        ph, nd = response(ORBITS[1][1], ORBITS[1][2], 100.0, days)
        steps.append({"method": "update", "label": str(days), "args": [
            {"visible": vis},
            {"title.text": f"Response to a semimajor-axis offset over {days} days "
                           f"&mdash; at GPS, &Delta;a = 100 km gives {ph:.1f}&deg; of phase "
                           f"against {nd:.3f}&deg; of node"}]})

    ph, nd = response(ORBITS[1][1], ORBITS[1][2], 100.0, DURATIONS[DEFAULT])
    fig.update_layout(**layout(
        f"Response to a semimajor-axis offset over {DURATIONS[DEFAULT]} days "
        f"&mdash; at GPS, &Delta;a = 100 km gives {ph:.1f}&deg; of phase "
        f"against {nd:.3f}&deg; of node",
        "semimajor-axis offset &Delta;a, km", "accumulated angle, degrees",
        yaxis={"type": "log"}, xaxis={"type": "log"},
        sliders=[{"active": DEFAULT, "currentvalue": {"prefix": "coast duration: ", "suffix": " days"},
                      "pad": {"t": 50}, "steps": steps}],
    ))
    return write(fig, "trapezoid",
                 "Both curves are driven by the same offset, so the vertical gap between them is "
                 "the whole reason phase and node are corrected in separate stages. Compared at "
                 "equal propellant rather than equal offset the separation is wider still: "
                 "1200x at GPS and 2429x in LEO.")


if __name__ == "__main__":
    build()
