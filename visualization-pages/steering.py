"""What the two steering laws actually command, and what it looks like.

The element histories show the consequence; this shows the cause. Throttle
and thrust direction are sampled from the real `thrust_command` callables at
every exported state, then resolved into the spacecraft's own RTN frame:

    beta   out of plane, Edelbaum's yaw
    alpha  in plane, measured from along-track toward radial

The second figure is the same information seen from the spacecraft: one
revolution, with the commanded thrust drawn as cones along the path.
"""

# Reconstructed from __pycache__/steering.cpython-312.pyc after the source was
# overwritten. Docstring, prose and figure structure are the originals; the
# plotting details are a faithful rebuild, not the original bytes.

import json
import pathlib

import numpy as np
import plotly.graph_objects as go
from _style import ELECTRIC, FAIL, IMPULSIVE, MUTED, layout, write_multi
from plotly.subplots import make_subplots

DATA = pathlib.Path(__file__).parent / "data" / "cape.json"
COLOURS = {"open-loop": FAIL, "ruggiero": IMPULSIVE}


def histories(d, col):
    """Throttle and the two steering angles, over the whole transfer."""
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        subplot_titles=("throttle", "beta &mdash; out of plane",
                        "alpha &mdash; in plane, from along-track"))
    for run in d["runs"]:
        rows = np.array(run["rows"], dtype=float)
        t = rows[:, col["t_d"]]
        style = {"color": COLOURS[run["control"]], "width": 2.2}
        for r_i, key in ((1, "throttle"), (2, "beta_deg"), (3, "alpha_deg")):
            fig.add_trace(go.Scatter(
                x=t, y=rows[:, col[key]], mode="lines", name=run["control"],
                line=style, legendgroup=run["control"], showlegend=(r_i == 1),
                hovertemplate="%{x:.1f} d<br>%{y:.3g}<extra>"
                              f'{run["control"]}</extra>'), row=r_i, col=1)
    fig.update_layout(**layout(
        "Commanded thrust over the transfer &mdash; sampled from the steering "
        "laws themselves, not reconstructed", "", "", height=760))
    fig.update_xaxes(title_text="mission time, days", row=3, col=1)
    fig.update_yaxes(title_text="fraction", row=1, col=1)
    fig.update_yaxes(title_text="degrees", row=2, col=1)
    fig.update_yaxes(title_text="degrees", row=3, col=1)
    return fig


def geometry(d):
    """One revolution, thrust drawn as cones, planet-centric."""
    from constants import R_EARTH

    fig = go.Figure()
    th, ph = np.mgrid[0:2 * np.pi:60j, 0:np.pi:30j]
    fig.add_trace(go.Surface(
        x=R_EARTH * np.cos(th) * np.sin(ph), y=R_EARTH * np.sin(th) * np.sin(ph),
        z=R_EARTH * np.cos(ph), showscale=False, opacity=0.55,
        colorscale=[[0, "#c8d2dc"], [1, "#eef1f5"]], hoverinfo="skip"))

    entries = []
    for run in d["runs"]:
        for orb in run["orbits"]:
            entries.append((run["control"], orb))

    for j, (control, orb) in enumerate(entries):
        oc = {c: i for i, c in enumerate(orb["cols"])}
        pts = np.array([[p[oc["x"]], p[oc["y"]], p[oc["z"]]] for p in orb["pts"]])
        u = np.array([[p[oc["u_R"]], p[oc["u_T"]], p[oc["u_N"]]] for p in orb["pts"]])
        thr = np.array([p[oc["throttle"]] for p in orb["pts"]])
        # RTN basis from the track itself: the normal is the cross product of
        # successive positions, the tangent is normal x radial.
        r_hat = pts / np.linalg.norm(pts, axis=1, keepdims=True)
        nxt = np.roll(pts, -1, axis=0)
        n = np.cross(pts, nxt)
        n[-1] = n[-2]
        n_hat = n / np.linalg.norm(n, axis=1, keepdims=True)
        t_hat = np.cross(n_hat, r_hat)
        d_eci = u[:, 0:1] * r_hat + u[:, 1:2] * t_hat + u[:, 2:3] * n_hat
        vis = (j == 0)

        fig.add_trace(go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="lines",
            line={"color": MUTED, "width": 4}, name="one revolution",
            visible=vis, hoverinfo="skip"))
        on = thr > 0.0
        scale = 900.0
        fig.add_trace(go.Cone(
            x=pts[on, 0], y=pts[on, 1], z=pts[on, 2],
            u=d_eci[on, 0] * thr[on] * scale,
            v=d_eci[on, 1] * thr[on] * scale,
            w=d_eci[on, 2] * thr[on] * scale,
            sizemode="absolute", sizeref=max(scale / 2.0, 1.0), anchor="tail",
            showscale=False, colorscale=[[0, ELECTRIC], [1, ELECTRIC]],
            customdata=thr[on], visible=vis,
            hovertemplate="throttle %{customdata:.2f}<extra></extra>"))

    buttons = []
    for j, (control, orb) in enumerate(entries):
        vis = [True] + [False] * (2 * len(entries))
        vis[1 + 2 * j] = vis[2 + 2 * j] = True
        buttons.append({
            "label": f'{control}, day {orb["t_d"]:.0f}', "method": "update",
            "args": [{"visible": vis},
                     {"title.text": f'One revolution under {control} at day '
                                    f'{orb["t_d"]:.0f} &mdash; cones are the '
                                    f'commanded thrust, length is throttle'}]})

    c0, o0 = entries[0]
    fig.update_layout(
        template="plotly_white", height=740,
        title={"text": f'One revolution under {c0} at day {o0["t_d"]:.0f} '
                       f'&mdash; cones are the commanded thrust, length is throttle',
               "font": {"size": 18}, "x": 0.01, "xanchor": "left", "y": 0.97,
               "yanchor": "top", "yref": "container", "automargin": True},
        scene={"aspectmode": "data",
               "xaxis": {"title": "x, km", "showbackground": False},
               "yaxis": {"title": "y, km", "showbackground": False},
               "zaxis": {"title": "z, km", "showbackground": False},
               "camera": {"eye": {"x": 1.4, "y": 1.3, "z": 0.9}}},
        updatemenus=[{"type": "dropdown", "direction": "down", "x": 0.01, "y": 1.0,
                      "xanchor": "left", "yanchor": "bottom", "pad": {"b": 8},
                      "buttons": buttons, "showactive": True}],
        margin={"l": 0, "r": 0, "t": 120, "b": 0})
    return fig


def build():
    d = json.loads(DATA.read_text())
    col = {c: i for i, c in enumerate(d["cols"])}
    return write_multi(
        [histories(d, col), geometry(d)], "steering",
        "Both laws command a unit direction and a throttle. The open-loop law "
        "replays a planned yaw schedule and thrusts flat out whenever it is in "
        "sunlight; the feedback law recomputes its direction from the current "
        "element errors and tapers the throttle as it converges. Everything "
        "below is read from those callables directly.",
        "In the lower figure the cones point along the commanded thrust and "
        "their length scales with throttle, so gaps are eclipse. Switch epochs "
        "to see the pattern change as the orbit climbs: the open-loop law keeps "
        "a fixed yaw magnitude and flips its sign at the nodes, while the "
        "feedback law varies both continuously.")


if __name__ == "__main__":
    build()
