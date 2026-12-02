"""The GPS Walker 24/6/1 shell, and one satellite's measured slot error.

Grey markers are the target slots, placed with the repository's own
`astro.coe_to_cart`. The highlighted satellite is w1_0 (plane 1, slot 0) at
the along-track position it actually reached in `gps_deployment`: 162.31
degrees from its slot before the phase stage, 0.28 after.

Only that one satellite carries flight data. The other 23 markers are the
target geometry, not measured positions -- the full 24-satellite deployment
has not been flown with phase stages.
"""

import numpy as np
import plotly.graph_objects as go
from _style import ELECTRIC, MUTED, RULE, write
from astro import coe_to_cart
from constants import MU_EARTH, R_EARTH

A = R_EARTH + 20200.0
INC = np.deg2rad(55.0)
T, P, F = 24, 6, 1
ERRORS = {"before the phase stage": 162.31, "after": -0.28}
TARGET_PLANE, TARGET_SLOT = 1, 0


def at(raan, u):
    return coe_to_cart((A, 0.0, INC, raan, 0.0, u), MU_EARTH)[0]


def build():
    fig = go.Figure()
    # Earth
    th, ph = np.mgrid[0:2 * np.pi:60j, 0:np.pi:30j]
    fig.add_trace(go.Surface(
        x=R_EARTH * np.cos(th) * np.sin(ph), y=R_EARTH * np.sin(th) * np.sin(ph),
        z=R_EARTH * np.cos(ph), showscale=False, opacity=0.55,
        colorscale=[[0, "#c8d2dc"], [1, "#eef1f5"]], hoverinfo="skip", name="Earth",
    ))
    # orbit planes
    us = np.linspace(0, 2 * np.pi, 180)
    for p in range(P):
        raan = 2 * np.pi * p / P
        pts = np.array([at(raan, u) for u in us])
        fig.add_trace(go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="lines",
            line={"color": RULE, "width": 3}, hoverinfo="skip",
            showlegend=(p == 0), name="orbit planes",
        ))
    # target slots
    sx, sy, sz, lbl = [], [], [], []
    for p in range(P):
        for n in range(T // P):
            raan = 2 * np.pi * p / P
            u = np.deg2rad(n * 360.0 / (T // P) + F * p * 360.0 / T)
            r = at(raan, u)
            sx.append(r[0]); sy.append(r[1]); sz.append(r[2])
            lbl.append(f"w{p}_{n} slot")
    fig.add_trace(go.Scatter3d(
        x=sx, y=sy, z=sz, mode="markers", name="target slots",
        marker={"size": 4, "color": MUTED}, text=lbl,
        hovertemplate="%{text}<extra></extra>",
    ))
    # the measured satellite, one trace per state
    raan1 = 2 * np.pi * TARGET_PLANE / P
    u_t = np.deg2rad(TARGET_SLOT * 360.0 / (T // P) + F * TARGET_PLANE * 360.0 / T)
    for label, err in ERRORS.items():
        u_a = u_t + np.deg2rad(err)
        r = at(raan1, u_a)
        arc = np.array([at(raan1, u) for u in np.linspace(u_a, u_t, 80)])
        first = label.startswith("before")
        fig.add_trace(go.Scatter3d(
            x=arc[:, 0], y=arc[:, 1], z=arc[:, 2], mode="lines",
            line={"color": ELECTRIC, "width": 7}, visible=first,
            name="gap to slot", hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter3d(
            x=[r[0]], y=[r[1]], z=[r[2]], mode="markers+text", visible=first,
            marker={"size": 9, "color": ELECTRIC}, text=["w1_0"],
            textposition="top center", name="w1_0 (measured)",
            hovertemplate=f"w1_0, {err:+.2f}&deg; from slot<extra></extra>",
        ))

    n_fixed = 1 + P + 1
    buttons = []
    for i, (label, err) in enumerate(ERRORS.items()):
        vis = [True] * n_fixed + [False] * (2 * len(ERRORS))
        vis[n_fixed + 2 * i] = vis[n_fixed + 2 * i + 1] = True
        gap = abs(np.deg2rad(err)) * A
        buttons.append({
            "label": label.capitalize(), "method": "update",
            "args": [{"visible": vis},
                  {"title.text": f"GPS Walker 24/6/1 &mdash; w1_0 is {err:+.2f}&deg; "
                                 f"from its slot, {gap:,.0f} km along track ({label})"}],
        })

    gap0 = abs(np.deg2rad(ERRORS['before the phase stage'])) * A
    fig.update_layout(
        template="plotly_white",
        title={"text": f"GPS Walker 24/6/1 &mdash; w1_0 is +162.31&deg; from its slot, "
                        f"{gap0:,.0f} km along track (before the phase stage)",
                   "font": {"size": 18}, "x": 0.01, "xanchor": "left", "y": 0.97,
                   "yanchor": "top", "yref": "container", "automargin": True},
        scene={"aspectmode": "data",
                   "xaxis": {"title": "x, km", "showbackground": False},
                   "yaxis": {"title": "y, km", "showbackground": False},
                   "zaxis": {"title": "z, km", "showbackground": False},
                   "camera": {"eye": {"x": 1.35, "y": 1.35, "z": 0.85}}},
        updatemenus=[{"type": "buttons", "direction": "right", "x": 0.01, "y": 1.0,
                          "xanchor": "left", "yanchor": "bottom", "pad": {"b": 8},
                          "buttons": buttons, "showactive": True}],
        margin={"l": 0, "r": 0, "t": 130, "b": 0}, height=740,
    )
    return write(fig, "walker_shell",
                 "Drag to rotate. Before the phase stage the satellite sits almost antipodal to "
                 "its slot: the right orbit, coverage in the wrong place. The correction moves it "
                 "onto the marker for 0.182 kg. Only w1_0 carries measured data; the other 23 "
                 "markers are exact Walker geometry, since the full shell has not been flown with "
                 "phase stages.")


if __name__ == "__main__":
    build()
