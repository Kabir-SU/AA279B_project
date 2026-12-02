"""Cape Canaveral to SSO: open-loop steering against Ruggiero feedback.

Two propagations of the same transfer from the same injection state, read
from data/cape.json (see export_cape.py). The open-loop run grows
eccentricity until perigee reaches the 120 km guard on day 49 and never
arrives; the feedback run holds e near 1e-3 and does.
"""

import json
import pathlib

import plotly.graph_objects as go
from _style import FAIL, IMPULSIVE, MUTED, layout, write
from plotly.subplots import make_subplots

DATA = pathlib.Path(__file__).parent / "data" / "cape.json"
COLOURS = {"open-loop": FAIL, "ruggiero": IMPULSIVE}


def build():
    d = json.loads(DATA.read_text())
    col = {c: i for i, c in enumerate(d["cols"])}
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        subplot_titles=("perigee altitude", "eccentricity", "altitude"),
    )
    for run in d["runs"]:
        rows = run["rows"]
        t = [r[col["t_d"]] for r in rows]
        name = run["control"] + (" (decayed)" if run["decayed"] else "")
        style = {"color": COLOURS[run["control"]], "width": 2.6}
        for r_i, key in ((1, "perigee_km"), (2, "e"), (3, "alt_km")):
            fig.add_trace(go.Scatter(
                x=t, y=[r[col[key]] for r in rows], name=name, mode="lines",
                line=style, legendgroup=run["control"], showlegend=(r_i == 1),
                hovertemplate="%{x:.1f} d<br>%{y:.5g}<extra>"
                              f"{run['control']}</extra>",
            ), row=r_i, col=1)
        if run["decayed"]:
            fig.add_trace(go.Scatter(
                x=[t[-1]], y=[rows[-1][col["perigee_km"]]], mode="markers",
                marker={"color": FAIL, "size": 11, "symbol": "x"},
                name="guard reached", legendgroup=run["control"], showlegend=False,
                hovertemplate=f"stopped at {run['t_end']} d<extra></extra>",
            ), row=1, col=1)

    fig.add_hline(y=d["target"]["guard"], line={"color": FAIL, "dash": "dash"},
                  annotation_text=f"{d['target']['guard']:.0f} km guard",
                  annotation_position="bottom right", row=1, col=1)
    fig.add_hline(y=d["target"]["alt"], line={"color": MUTED, "dash": "dot"},
                  annotation_text=f"target {d['target']['alt']:.0f} km",
                  annotation_position="top right", row=3, col=1)

    fig.update_layout(**layout(
        "Cape Canaveral to a 600 km dawn-dusk SSO &mdash; 46&deg; of plane change, "
        "same injection state, two steering laws",
        "", "", height=760, hovermode="x unified",
    ))
    fig.update_xaxes(title_text="mission time, days", row=3, col=1)
    fig.update_yaxes(title_text="km", row=1, col=1)
    fig.update_yaxes(title_text="e", row=2, col=1)
    fig.update_yaxes(title_text="km", row=3, col=1)
    return write(fig, "cape_transfer",
                 "The open-loop law has no eccentricity term, so each eclipse season adds a little "
                 "more and perigee walks down into the guard. Feedback spends thrust holding e, "
                 "climbs more slowly for it, and arrives at 596.6 km with e = 9.2e-4. Both curves "
                 "are propagated in the seven-state simulator; nothing here is re-integrated.")


if __name__ == "__main__":
    build()
