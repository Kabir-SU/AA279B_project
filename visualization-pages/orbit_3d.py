"""The two transfers as moving orbits, open-loop against feedback.

A 46-degree LEO-to-SSO transfer is some 800 revolutions, so the raw path is
an unreadable ball of wool. What is legible is the *osculating* orbit at
each instant: play it and one ellipse climbs while staying round, and the
other visibly stretches until its perigee reaches down into the atmosphere.
"""

import json
import pathlib

import numpy as np
import plotly.graph_objects as go
from _style import FAIL, IMPULSIVE, MUTED, write
from astro import rot_perifocal_to_eci
from constants import DAY_TO_SEC, R_EARTH
from scenarios._sso import SUN_RATE

DATA = pathlib.Path(__file__).parent / "data" / "cape.json"
COLOURS = {"open-loop": FAIL, "ruggiero": IMPULSIVE}
FRAMES = 90
NU = np.linspace(0.0, 2.0 * np.pi, 120)


def ellipse(a, e, inc, raan, argp):
    """Osculating orbit in ECI, sampled in true anomaly."""
    p = a * (1.0 - e * e)
    r = p / (1.0 + e * np.cos(NU))
    pqw = np.stack([r * np.cos(NU), r * np.sin(NU), np.zeros_like(r)], axis=1)
    return pqw @ rot_perifocal_to_eci(inc, raan, argp).T


def state_at(run, col, t):
    """Element row nearest mission time t, or the final row once it has ended."""
    rows = run["rows"]
    for row in rows:
        if row[col["t_d"]] >= t:
            return row, False
    return rows[-1], True


def build():
    d = json.loads(DATA.read_text())
    col = {c: i for i, c in enumerate(d["cols"])}
    t_max = max(r["rows"][-1][col["t_d"]] for r in d["runs"])
    times = np.linspace(0.0, t_max, FRAMES)

    def curve(run, t):
        row, done = state_at(run, col, t)
        xyz = ellipse(row[col["alt_km"]] + R_EARTH, row[col["e"]],
                      np.deg2rad(row[col["inc_deg"]]),
                      np.deg2rad(row[col["raan_deg"]]),
                      np.deg2rad(row[col["argp_deg"]]))
        return xyz, done

    fig = go.Figure()
    th, ph = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    fig.add_trace(go.Surface(
        x=R_EARTH * np.cos(th) * np.sin(ph), y=R_EARTH * np.sin(th) * np.sin(ph),
        z=R_EARTH * np.cos(ph), showscale=False, opacity=0.55, hoverinfo="skip",
        colorscale=[[0, "#c8d2dc"], [1, "#eef1f5"]]))
    def target_curve(t):
        """The dawn-dusk target plane at mission day t.

        Its node is not fixed: a dawn-dusk SSO holds a constant local solar
        time, so the target right ascension tracks the Sun at SUN_RATE --
        about one degree a day, 84 degrees over this transfer. Drawing it
        frozen at its t=0 value makes an arriving orbit look 84 degrees off
        a target it is actually hitting to within 0.13 degrees. This is the
        same moving node the exporter measures `raan_err_deg` against.
        """
        return ellipse(R_EARTH + d["target"]["alt"], 0.0,
                       np.deg2rad(d["target"]["inc"]),
                       np.pi / 2 + SUN_RATE * t * DAY_TO_SEC, 0.0)

    target = target_curve(0.0)
    fig.add_trace(go.Scatter3d(
        x=target[:, 0], y=target[:, 1], z=target[:, 2], mode="lines",
        line={"color": MUTED, "width": 3, "dash": "dot"},
        name=f"target SSO, {d['target']['alt']:.0f} km", hoverinfo="skip"))
    for run in d["runs"]:
        xyz, _ = curve(run, 0.0)
        fig.add_trace(go.Scatter3d(
            x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines",
            line={"color": COLOURS[run["control"]], "width": 5},
            name=run["control"], hoverinfo="skip"))

    frames, steps = [], []
    for t in times:
        tgt = target_curve(t)
        data = [go.Scatter3d(x=tgt[:, 0], y=tgt[:, 1], z=tgt[:, 2])]
        labels = []
        for run in d["runs"]:
            xyz, done = curve(run, t)
            data.append(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2]))
            row, _ = state_at(run, col, t)
            labels.append(f"{run['control']}: " + (
                f"decayed at {run['t_end']:.0f} d" if done else
                f"{row[col['alt_km']]:.0f} km, e={row[col['e']]:.4f}, "
                f"i={row[col['inc_deg']]:.1f}&deg;, "
                f"node {row[col['raan_err_deg']]:+.1f}&deg;"))
        name = f"{t:.1f}"
        frames.append(go.Frame(data=data, traces=[1, 2, 3], name=name,
                               layout={"title": {"text":
                                       f"Day {t:.1f} &mdash; " + " &nbsp;|&nbsp; ".join(labels)}}))
        steps.append({"method": "animate", "label": f"{t:.0f}",
                      "args": [[name], {"mode": "immediate",
                                        "frame": {"duration": 0, "redraw": True},
                                        "transition": {"duration": 0}}]})
    fig.frames = frames

    fig.update_layout(
        template="plotly_white",
        title={"text": "Day 0.0 &mdash; both runs leave the same 300 km, 51.6&deg; injection orbit",
               "font": {"size": 17}, "x": 0.01, "xanchor": "left", "y": 0.97,
               "yanchor": "top", "yref": "container", "automargin": True},
        scene={"aspectmode": "data",
               "xaxis": {"title": "x, km", "showbackground": False},
               "yaxis": {"title": "y, km", "showbackground": False},
               "zaxis": {"title": "z, km", "showbackground": False},
               "camera": {"eye": {"x": 1.4, "y": 1.4, "z": 0.9}}},
        updatemenus=[{"type": "buttons", "direction": "left", "x": 0.01, "y": 1.0,
                      "xanchor": "left", "yanchor": "bottom", "pad": {"b": 8},
                      "buttons": [
                          {"label": "Play", "method": "animate", "args": [None, {
                              "frame": {"duration": 90, "redraw": True},
                              "fromcurrent": True, "transition": {"duration": 0}}]},
                          {"label": "Pause", "method": "animate", "args": [[None], {
                              "mode": "immediate", "frame": {"duration": 0, "redraw": False}}]}]}],
        sliders=[{"active": 0, "y": 0, "x": 0.08, "len": 0.9,
                  "currentvalue": {"prefix": "mission day "}, "steps": steps}],
        margin={"l": 0, "r": 0, "t": 140, "b": 10}, height=760,
    )
    return write(fig, "orbit_3d",
                 "Each curve is the osculating orbit at that instant, not the path flown. Watch "
                 "the open-loop ellipse stretch as eccentricity grows while the feedback orbit "
                 "stays round and climbs onto the dotted target. The open-loop run stops on day "
                 "49 when its perigee reaches the 120 km guard; its last orbit is held on screen "
                 "after that. The dotted target plane rotates too: a dawn-dusk SSO keeps a fixed "
                 "local solar time, so its node tracks the Sun at about a degree a day. The node "
                 "figure in each label is the error against that moving target, which is what "
                 "the transfer is actually steered to — the feedback run arrives 0.13 degrees "
                 "from it.")


if __name__ == "__main__":
    build()
