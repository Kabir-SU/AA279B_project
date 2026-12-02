"""What the two steering laws actually command, and what it looks like.

The element histories show the consequence; this shows the cause. Throttle
and thrust direction are sampled from the real `thrust_command` callables at
every exported state, then resolved into the spacecraft's own RTN frame:

    beta   out of plane, Edelbaum's yaw
    alpha  in plane, measured from along-track toward radial

The second figure is the same information seen from the spacecraft: one
revolution, with the commanded thrust drawn as cones along the path.
"""

import json
import pathlib

import numpy as np
import plotly.graph_objects as go
from _style import ELECTRIC, FAIL, IMPULSIVE, MUTED, layout, write_multi
from plotly.subplots import make_subplots

DATA = pathlib.Path(__file__).parent / "data" / "cape.json"
COLOURS = {"open-loop": FAIL, "ruggiero": IMPULSIVE}


def histories(d, col):
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
        subplot_titles=("throttle (0 in eclipse, tapered near the target)",
                        "beta &mdash; out-of-plane angle",
                        "alpha &mdash; in-plane angle from along-track"),
    )
    for run in d["runs"]:
        rows = run["rows"]
        t = [r[col["t_d"]] for r in rows]
        style = {"color": COLOURS[run["control"]], "width": 1.6}
        for r_i, key in ((1, "throttle"), (2, "beta_deg"), (3, "alpha_deg")):
            fig.add_trace(go.Scatter(
                x=t, y=[r[col[key]] for r in rows], mode="lines",
                name=run["control"], line=style, legendgroup=run["control"],
                showlegend=(r_i == 1),
                hovertemplate="%{x:.1f} d<br>%{y:.3g}"
                              f"<extra>{run['control']}</extra>",
            ), row=r_i, col=1)
    fig.update_layout(**layout(
        "Commanded thrust over the transfer &mdash; sampled from the steering "
        "laws themselves, not reconstructed",
        "", "", height=720,
    ))
    fig.update_xaxes(title_text="mission time, days", row=3, col=1)
    fig.update_yaxes(title_text="fraction", row=1, col=1)
    fig.update_yaxes(title_text="degrees", row=2, col=1)
    fig.update_yaxes(title_text="degrees", row=3, col=1)
    return fig


def geometry(d):
    """One revolution, thrust drawn as cones, planet-centric."""
    fig = go.Figure()
    th, ph = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    fig.add_trace(go.Surface(
        x=6378.137 * np.cos(th) * np.sin(ph), y=6378.137 * np.sin(th) * np.sin(ph),
        z=6378.137 * np.cos(ph), showscale=False, opacity=0.5,
        colorscale=[[0, "#c8d2dc"], [1, "#eef1f5"]], hoverinfo="skip",
    ))
    buttons, traces_per = [], 2
    specs = []
    for run in d["runs"]:
        for orb in run["orbits"]:
            specs.append((run["control"], orb))
    for idx, (control, orb) in enumerate(specs):
        c = {k: i for i, k in enumerate(orb["cols"])}
        P = np.array([[p[c["x"]], p[c["y"]], p[c["z"]]] for p in orb["pts"]])
        thr = np.array([p[c["throttle"]] for p in orb["pts"]])
        # thrust direction back into ECI from its RTN components
        vecs = []
        for i, p in enumerate(orb["pts"]):
            r = P[i]
            rhat = r / np.linalg.norm(r)
            nxt = P[(i + 1) % len(P)] - r
            that = nxt - rhat * (nxt @ rhat)
            that = that / (np.linalg.norm(that) or 1.0)
            nhat = np.cross(rhat, that)
            vecs.append(p[c["u_R"]] * rhat + p[c["u_T"]] * that + p[c["u_N"]] * nhat)
        V = np.array(vecs) * thr[:, None]
        vis = idx == 0
        fig.add_trace(go.Scatter3d(
            x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="lines", visible=vis,
            line={"color": MUTED, "width": 4}, name="one revolution",
            hoverinfo="skip", showlegend=False))
        step = max(1, len(P) // 36)
        fig.add_trace(go.Cone(
            x=P[::step, 0], y=P[::step, 1], z=P[::step, 2],
            u=V[::step, 0], v=V[::step, 1], w=V[::step, 2], visible=vis,
            sizemode="absolute", sizeref=420, anchor="tail", showscale=False,
            colorscale=[[0, ELECTRIC], [1, ELECTRIC]],
            hovertemplate="throttle %{customdata:.2f}<extra></extra>",
            customdata=thr[::step]))
        lbl = f"{control}, day {orb['t_d']:.0f}"
        v = [True] + [False] * (len(specs) * traces_per)
        v[1 + idx * traces_per] = v[2 + idx * traces_per] = True
        buttons.append({"label": lbl, "method": "update", "args": [
            {"visible": v},
            {"title.text": f"One revolution under {control} at day {orb['t_d']:.0f} "
                           f"&mdash; cones are the commanded thrust, length is throttle"}]})
    first = specs[0]
    fig.update_layout(
        template="plotly_white",
        title={"text": f"One revolution under {first[0]} at day {first[1]['t_d']:.0f} "
                       "&mdash; cones are the commanded thrust, length is throttle",
               "font": {"size": 17}, "x": 0.01, "xanchor": "left", "y": 0.97,
               "yanchor": "top", "yref": "container", "automargin": True},
        scene={"aspectmode": "data",
               "xaxis": {"title": "x, km", "showbackground": False},
               "yaxis": {"title": "y, km", "showbackground": False},
               "zaxis": {"title": "z, km", "showbackground": False},
               "camera": {"eye": {"x": 1.3, "y": 1.3, "z": 0.9}}},
        updatemenus=[{"type": "dropdown", "x": 0.01, "y": 1.0, "xanchor": "left",
                      "yanchor": "bottom", "pad": {"b": 8}, "buttons": buttons}],
        margin={"l": 0, "r": 0, "t": 140, "b": 0}, height=720,
    )
    return fig


def build():
    d = json.loads(DATA.read_text())
    col = {c: i for i, c in enumerate(d["cols"])}
    return write_multi(
        [histories(d, col), geometry(d)], "steering",
        intro="Both laws command a unit direction and a throttle. The open-loop law replays a "
              "planned yaw schedule and thrusts flat out whenever it is in sunlight; the feedback "
              "law recomputes its direction from the current element errors and tapers the "
              "throttle as it converges. Everything below is read from those callables directly.",
        note="In the lower figure the cones point along the commanded thrust and their length "
             "scales with throttle, so gaps are eclipse. Switch epochs to see the pattern change "
             "as the orbit climbs: the open-loop law keeps a fixed yaw magnitude and flips its "
             "sign at the nodes, while the feedback law varies both continuously.")


if __name__ == "__main__":
    build()
