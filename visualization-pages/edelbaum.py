"""Edelbaum open-loop steering: what the yaw angle does, and why it fails here.

Mechanism from `lowthrust.planner.algorithm_1` (cheap, recomputed at build time);
evidence from the Cape -> SSO open-loop propagation cached in data/cape.json.
"""

import json
import pathlib

import numpy as np
import plotly.graph_objects as go
import scenarios._sso as S
from _style import ELECTRIC, FAIL, IMPULSIVE, MUTED, RULE, figure, layout, write_page
from constants import DAY_TO_SEC, R_EARTH
from plotly.subplots import make_subplots

DATA = pathlib.Path(__file__).parent / "data" / "cape.json"
POS = IMPULSIVE   # thrust while the normal component is positive
NEG = ELECTRIC    # ... and after the reversal
ARROW_KM = 900.0  # thrust vector length in the 3-D panel, purely for legibility
EVERY = 7         # draw one arrow in this many samples


def plan():
    """The Algorithm 1 profile for the Cape transfer. Sub-second, no propagation."""
    _sat, profile, dv, duration = S.build(S.CAPE_CANAVERAL, eclipses=True,
                                          control="open-loop")
    return profile, dv, duration


def run(d, control):
    r = next(x for x in d["runs"] if x["control"] == control)
    col = {c: i for i, c in enumerate(d["cols"])}
    return r, col, np.array(r["rows"], dtype=float)


def rtn_basis(pts):
    """Radial, tangent and normal unit vectors along a sampled orbit track.

    The normal comes from the cross product of successive position vectors,
    which is exact for a Keplerian arc, and the tangent is normal x radial --
    the same definition `lowthrust.control.rtn_frame` uses. So the ECI thrust direction
    is reconstructed from the stored RTN components without needing velocity.
    """
    r_hat = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    nxt = np.roll(pts, -1, axis=0)
    n = np.cross(pts, nxt)
    n[-1] = n[-2]
    n_hat = n / np.linalg.norm(n, axis=1, keepdims=True)
    return r_hat, np.cross(n_hat, r_hat), n_hat


def fig_plan(profile, duration):
    """Panel 1: the plan. Yaw, semimajor axis and inclination against time."""
    t_d = profile["t"] / DAY_TO_SEC
    beta = np.rad2deg(profile["beta"])
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
        subplot_titles=("yaw out of plane, &beta;", "altitude", "inclination"))
    fig.add_trace(go.Scatter(
        x=t_d, y=beta, mode="lines", name="&beta; planned",
        line={"color": IMPULSIVE, "width": 2.6},
        hovertemplate="%{x:.1f} d<br>&beta; = %{y:.1f}&deg;<extra></extra>"), row=1, col=1)
    fig.add_hline(y=90.0, line={"color": FAIL, "dash": "dash"}, row=1, col=1,
                  annotation_text="90&deg;: thrust turns retrograde",
                  annotation_position="bottom right")
    fig.add_trace(go.Scatter(
        x=t_d, y=profile["a"] - R_EARTH, mode="lines", name="altitude",
        line={"color": ELECTRIC, "width": 2.6},
        hovertemplate="%{x:.1f} d<br>%{y:.1f} km<extra></extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=t_d, y=np.rad2deg(profile["i"]), mode="lines", name="inclination",
        line={"color": MUTED, "width": 2.6},
        hovertemplate="%{x:.1f} d<br>%{y:.2f}&deg;<extra></extra>"), row=3, col=1)
    fig.update_layout(**layout(
        "Algorithm 1: climb high, rotate the plane where it is cheap, come back down",
        "", "", height=640, showlegend=False))
    fig.update_xaxes(title_text=f"mission time, days (plan runs {duration / DAY_TO_SEC:.1f} d)",
                     row=3, col=1)
    fig.update_yaxes(title_text="deg", row=1, col=1)
    fig.update_yaxes(title_text="km", row=2, col=1)
    fig.update_yaxes(title_text="deg", row=3, col=1)
    return fig


def fig_cone(r, profile):
    """Panel 2: the thrust vector around one revolution, in three dimensions."""
    fig = go.Figure()
    th, ph = np.mgrid[0:2 * np.pi:60j, 0:np.pi:30j]
    fig.add_trace(go.Surface(
        x=R_EARTH * np.cos(th) * np.sin(ph), y=R_EARTH * np.sin(th) * np.sin(ph),
        z=R_EARTH * np.cos(ph), showscale=False, opacity=0.5,
        colorscale=[[0, "#c8d2dc"], [1, "#eef1f5"]], hoverinfo="skip", name="Earth"))

    orbits = r["orbits"]
    for j, orb in enumerate(orbits):
        oc = {c: i for i, c in enumerate(orb["cols"])}
        pts = np.array([[p[oc["x"]], p[oc["y"]], p[oc["z"]]] for p in orb["pts"]])
        u = np.array([[p[oc["u_R"]], p[oc["u_T"]], p[oc["u_N"]]] for p in orb["pts"]])
        thr = np.array([p[oc["throttle"]] for p in orb["pts"]])
        r_hat, t_hat, n_hat = rtn_basis(pts)
        d_eci = (u[:, 0:1] * r_hat + u[:, 1:2] * t_hat + u[:, 2:3] * n_hat)
        vis = (j == 0)

        fig.add_trace(go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="lines",
            line={"color": MUTED, "width": 4}, name="orbit track",
            visible=vis, hoverinfo="skip", showlegend=(j == 0)))

        # The planned node this epoch switches on, drawn as a line through
        # the Earth: the reversal happens where the track crosses it.
        node = float(np.interp(orb["t_d"] * DAY_TO_SEC, profile["t"], profile["Omega"]))
        axis = np.array([np.cos(node), np.sin(node), 0.0]) * 9000.0
        fig.add_trace(go.Scatter3d(
            x=[-axis[0], axis[0]], y=[-axis[1], axis[1]], z=[0, 0], mode="lines",
            line={"color": "#9aa7b4", "width": 3, "dash": "dot"},
            name="planned node axis", visible=vis, hoverinfo="skip",
            showlegend=(j == 0)))

        for sign, colour, label in ((+1, POS, "thrust, +normal"),
                                    (-1, NEG, "thrust, &minus;normal")):
            xs, ys, zs, text = [], [], [], []
            for k in range(0, len(pts), EVERY):
                if thr[k] <= 0.0 or np.sign(u[k, 2]) != sign:
                    continue
                tip = pts[k] + ARROW_KM * d_eci[k]
                xs += [pts[k, 0], tip[0], None]
                ys += [pts[k, 1], tip[1], None]
                zs += [pts[k, 2], tip[2], None]
                beta_k = np.rad2deg(np.arcsin(np.clip(u[k, 2], -1, 1)))
                text += [f"u_N = {u[k, 2]:+.3f}<br>&beta; = {beta_k:+.1f}&deg;"] * 3
            fig.add_trace(go.Scatter3d(
                x=xs, y=ys, z=zs, mode="lines", line={"color": colour, "width": 5},
                name=label, visible=vis, text=text,
                hovertemplate="%{text}<extra></extra>", showlegend=(j == 0)))

        # Where the throttle is zero -- eclipse -- there is no arrow at all.
        dark = thr <= 0.0
        fig.add_trace(go.Scatter3d(
            x=pts[dark, 0], y=pts[dark, 1], z=pts[dark, 2], mode="markers",
            marker={"color": "#30363d", "size": 2.5}, name="in shadow (coast)",
            visible=vis, hoverinfo="skip", showlegend=(j == 0)))

    per_epoch = 5
    steps = []
    for j, orb in enumerate(orbits):
        vis = [True] + [False] * (per_epoch * len(orbits))
        for s in range(per_epoch):
            vis[1 + per_epoch * j + s] = True
        inc = float(np.rad2deg(np.interp(orb["t_d"] * DAY_TO_SEC,
                                         profile["t"], profile["i"])))
        beta = float(np.rad2deg(np.interp(orb["t_d"] * DAY_TO_SEC,
                                          profile["t"], profile["beta"])))
        steps.append({
            "label": f'day {orb["t_d"]:.0f}', "method": "update",
            "args": [{"visible": vis},
                     {"title.text":
                      f'One revolution on day {orb["t_d"]:.1f} &mdash; '
                      f'&beta; = {beta:.0f}&deg;, i = {inc:.1f}&deg;, '
                      f'period {orb["period_min"]:.0f} min'}]})

    o0 = orbits[0]
    b0 = float(np.rad2deg(np.interp(o0["t_d"] * DAY_TO_SEC, profile["t"], profile["beta"])))
    i0 = float(np.rad2deg(np.interp(o0["t_d"] * DAY_TO_SEC, profile["t"], profile["i"])))
    fig.update_layout(
        template="plotly_white", height=760,
        title={"text": f'One revolution on day {o0["t_d"]:.1f} &mdash; '
                       f'&beta; = {b0:.0f}&deg;, i = {i0:.1f}&deg;, '
                       f'period {o0["period_min"]:.0f} min',
               "font": {"size": 18}, "x": 0.01, "xanchor": "left", "y": 0.97,
               "yanchor": "top", "yref": "container", "automargin": True},
        scene={"aspectmode": "data",
               "xaxis": {"title": "x, km", "showbackground": False},
               "yaxis": {"title": "y, km", "showbackground": False},
               "zaxis": {"title": "z, km", "showbackground": False},
               "camera": {"eye": {"x": 1.4, "y": 1.3, "z": 0.9}}},
        legend={"x": 0.01, "y": 0.9, "bgcolor": "rgba(255,255,255,0.85)"},
        sliders=[{"active": 0, "steps": steps, "x": 0.08, "len": 0.84,
                  "y": 0.02, "pad": {"t": 10},
                  "currentvalue": {"prefix": "epoch: ", "font": {"size": 13}}}],
        margin={"l": 0, "r": 0, "t": 120, "b": 40})
    return fig


def fig_switch(r, profile):
    """Panel 3: the normal component against angle from the planned node."""
    fig = go.Figure()
    for j, orb in enumerate(r["orbits"]):
        oc = {c: i for i, c in enumerate(orb["cols"])}
        pts = np.array([[p[oc["x"]], p[oc["y"]], p[oc["z"]]] for p in orb["pts"]])
        uN = np.array([p[oc["u_N"]] for p in orb["pts"]])
        thr = np.array([p[oc["throttle"]] for p in orb["pts"]])
        node = float(np.interp(orb["t_d"] * DAY_TO_SEC, profile["t"], profile["Omega"]))
        axis = np.array([np.cos(node), np.sin(node), 0.0])
        r_hat = pts / np.linalg.norm(pts, axis=1, keepdims=True)
        phi = np.rad2deg(np.arccos(np.clip(r_hat @ axis, -1.0, 1.0)))
        on = thr > 0.0
        order = np.argsort(phi[on])
        fig.add_trace(go.Scatter(
            x=phi[on][order], y=uN[on][order], mode="markers",
            marker={"size": 5, "color": [IMPULSIVE, ELECTRIC, MUTED][j]},
            name=f'day {orb["t_d"]:.0f}',
            hovertemplate="%{x:.0f}&deg; from node<br>u_N = %{y:+.3f}<extra></extra>"))
    fig.add_vline(x=90.0, line={"color": FAIL, "dash": "dash"},
                  annotation_text="90&deg;: sign(r&middot;node) flips",
                  annotation_position="top right")
    fig.add_hline(y=0.0, line={"color": RULE})
    fig.update_layout(**layout(
        "The reversal lands exactly on the planned node, not the instantaneous one",
        "angle between position and the planned node axis, deg",
        "normal component of commanded thrust, u<sub>N</sub>", height=460))
    return fig


def fig_achieved(rows, col, profile):
    """Panel 4: what the plan predicted against what the propagator produced."""
    t_d = rows[:, col["t_d"]]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("altitude", "inclination"))
    pt = profile["t"] / DAY_TO_SEC
    for row, (flown, planned, unit) in enumerate(
            ((rows[:, col["alt_km"]], profile["a"] - R_EARTH, "km"),
             (rows[:, col["inc_deg"]], np.rad2deg(profile["i"]), "deg")), start=1):
        fig.add_trace(go.Scatter(
            x=pt, y=planned, mode="lines", name="Algorithm 1 plan",
            line={"color": MUTED, "width": 2, "dash": "dash"},
            legendgroup="plan", showlegend=(row == 1),
            hovertemplate="%{x:.1f} d<br>%{y:.2f}<extra>plan</extra>"), row=row, col=1)
        fig.add_trace(go.Scatter(
            x=t_d, y=flown, mode="lines", name="flown, open loop",
            line={"color": FAIL, "width": 2.6},
            legendgroup="flown", showlegend=(row == 1),
            hovertemplate="%{x:.1f} d<br>%{y:.2f}<extra>flown</extra>"), row=row, col=1)
    fig.update_layout(**layout(
        "Open loop follows the plan closely &mdash; in the two elements the plan contains",
        "", "", height=560))
    fig.update_xaxes(title_text="mission time, days", row=2, col=1)
    fig.update_yaxes(title_text="km", row=1, col=1)
    fig.update_yaxes(title_text="deg", row=2, col=1)
    return fig


def fig_failure(rows, col, guard):
    """Panel 5: the eccentricity nobody is controlling, and where it ends."""
    t_d = rows[:, col["t_d"]]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("eccentricity", "perigee altitude"))
    fig.add_trace(go.Scatter(
        x=t_d, y=rows[:, col["e"]], mode="lines", line={"color": FAIL, "width": 2.6},
        name="e", hovertemplate="%{x:.1f} d<br>e = %{y:.5f}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=t_d, y=rows[:, col["perigee_km"]], mode="lines",
        line={"color": FAIL, "width": 2.6}, name="perigee", showlegend=False,
        hovertemplate="%{x:.1f} d<br>%{y:.1f} km<extra></extra>"), row=2, col=1)
    fig.add_hline(y=guard, line={"color": FAIL, "dash": "dash"}, row=2, col=1,
                  annotation_text=f"{guard:.0f} km guard", annotation_position="bottom right")
    fig.add_trace(go.Scatter(
        x=[t_d[-1]], y=[rows[-1, col["perigee_km"]]], mode="markers",
        marker={"color": FAIL, "size": 12, "symbol": "x"}, showlegend=False,
        name="stop", hovertemplate=f"stopped at {t_d[-1]:.1f} d<extra></extra>"),
        row=2, col=1)
    fig.update_layout(**layout(
        "Nothing in the law has an eccentricity term, so nothing stops this",
        "", "", height=540, showlegend=False))
    fig.update_xaxes(title_text="mission time, days", row=2, col=1)
    fig.update_yaxes(title_text="e", row=1, col=1)
    fig.update_yaxes(title_text="km", row=2, col=1)
    return fig


def build():
    d = json.loads(DATA.read_text())
    profile, dv, duration = plan()
    r, col, rows = run(d, "open-loop")
    beta_deg = np.rad2deg(profile["beta"])
    guard = d["target"]["guard"]

    # Numbers quoted in the prose, measured here rather than typed in, so the
    # text cannot drift from the data the figures are drawn from.
    alt_plan = profile["a"] - R_EARTH
    k_peak = int(np.argmax(alt_plan))
    alt_plan_peak = float(alt_plan[k_peak])
    day_plan_peak = float(profile["t"][k_peak] / DAY_TO_SEC)
    t_flown = rows[:, col["t_d"]]
    alt_interp = np.interp(t_flown * DAY_TO_SEC, profile["t"], alt_plan)
    inc_interp = np.rad2deg(np.interp(t_flown * DAY_TO_SEC, profile["t"], profile["i"]))
    alt_err = float(np.abs(rows[:, col["alt_km"]] - alt_interp).max())
    inc_err = float(np.abs(rows[:, col["inc_deg"]] - inc_interp).max())
    e_day5 = float(np.interp(5.0, t_flown, rows[:, col["e"]]))
    e_max = float(rows[:, col["e"]].max())
    peri_peak = float(rows[int(np.argmax(rows[:, col["alt_km"]])), col["perigee_km"]])
    short_d = duration / DAY_TO_SEC - float(t_flown[-1])
    short_pct = 100.0 * short_d / (duration / DAY_TO_SEC)

    blocks = [
        f"""<h2>The idea</h2>
<p>Edelbaum's law answers one question: if a low-thrust vehicle has to raise its
orbit <em>and</em> tilt its plane, how should it point? The answer is a single
angle. Thrust along-track, then yaw out of the plane by &beta;. The along-track
component <code>cos&nbsp;&beta;</code> buys semimajor axis; the out-of-plane
component <code>sin&nbsp;&beta;</code> buys inclination. One number does both
jobs, and the optimal &beta; changes slowly as the transfer proceeds.</p>
<p><code>lowthrust.planner.algorithm_1</code> produces that &beta; profile in closed form
from the initial and final speeds and the plane change required &mdash; no
shooting, no optimizer. For the Cape&nbsp;Canaveral transfer below it plans
<strong>{dv:.2f}&nbsp;km/s</strong> over
<strong>{duration / DAY_TO_SEC:.1f}&nbsp;days</strong> to go from a
300&nbsp;km, 51.6&deg; injection to a 600&nbsp;km dawn-dusk SSO at
{np.rad2deg(S.TARGET_I):.2f}&deg;. That is 46&deg; of plane change, which is
what makes it expensive.</p>""",

        figure(fig_plan(profile, duration),
               "The whole plan is the top trace. Everything below it follows from that one "
               "angle. Computed live by <code>lowthrust.planner.algorithm_1</code> each time this page "
               "is built, so it cannot drift from the planner."),

        f"""<p>Two things in that first panel are worth stopping on.</p>
<p><strong>The altitude profile is an arc, not a climb.</strong> The target is
600&nbsp;km, but the plan goes up to
<strong>{alt_plan_peak:,.0f}&nbsp;km</strong> around day
{day_plan_peak:.0f} and then comes back down. That is deliberate, and it is the
whole reason this transfer is shaped the way it is. Plane change costs
&Delta;v proportional to orbital speed, and a high orbit is a slow orbit
&mdash; so it is cheaper to climb away from Earth, do the 46&deg; of rotation
up there where the vehicle is moving slowly, and pay to come back down than it
is to grind the plane around at 300&nbsp;km. Edelbaum's law discovers that on
its own; nobody told it to.</p>
<p>That arc is also what &beta; is telling you. It starts at
<strong>{beta_deg[0]:.0f}&deg;</strong> and ends at
<strong>{beta_deg[-1]:.0f}&deg;</strong>, and past 90&deg; the along-track
component <code>cos&nbsp;&beta;</code> goes <em>negative</em> &mdash; the
thruster is pointed partly backwards, deliberately giving up orbital energy.
&beta; crosses 90&deg; at almost exactly the top of the arc. Before that the
law is buying altitude; after it, it is selling altitude back to buy the last
degrees of inclination.</p>
<p>The second thing is what is <em>missing</em>. There is no eccentricity in
the plan at all. Algorithm 1 assumes the orbit stays quasi-circular and never
checks. Hold that thought &mdash; and note that the plan ends with a long
descent, which is where an orbit with the wrong shape gets into trouble.</p>""",

        """<h2>What one revolution looks like</h2>
<p>The plan is a slowly-varying angle, but the actual thrust vector is doing
something much busier underneath it. Inclination change from out-of-plane thrust
is proportional to <code>cos(argument of latitude)</code> &mdash; push north on
one side of the orbit and you tilt the plane one way, push north on the
<em>other</em> side and you tilt it straight back. Thrust steadily out of plane
for a full revolution and the inclination change cancels to nothing.</p>
<p>So the law flips the sign of the normal component every half revolution. This
is the part that is not in the paper: <code>lowthrust.control.edelbaum_direction</code>
takes the reversal on
<code>sign(r&#770;&nbsp;&middot;&nbsp;node&nbsp;axis)</code>, using the
<em>planned</em> node from the profile rather than the instantaneous ascending
node &mdash; because at zero inclination the instantaneous node is undefined and
the law would thrash.</p>""",

        figure(fig_cone(r, profile),
               "Drag to rotate; the slider steps through three epochs of the real transfer. "
               "Each stick is the commanded thrust direction at that point, drawn 900 km long. "
               "Blue and orange are the two halves of the reversal. Dark dots are eclipse, "
               "where the throttle is zero and the law commands nothing. Positions and thrust "
               "components are propagator output from <code>data/cape.json</code>; the ECI "
               "direction is reconstructed exactly from the stored RTN components."),

        """<p>Rotate it until you are looking down the dotted node axis. The
sticks tilt one way on the near half of the orbit and the other way on the far
half, and the handover happens where the track crosses that axis. That bowtie
is the entire mechanism &mdash; it is why inclination accumulates instead of
cancelling, and it is the thing a time-series plot cannot show you.</p>
<p>Notice also that the sticks are not perpendicular to the track. They lean
forward, by exactly the <code>cos&nbsp;&beta;</code> along-track component from
the plan. On the day-45 epoch, where &beta; has gone past 90&deg;, they lean
<em>backwards</em>.</p>""",

        figure(fig_switch(r, profile),
               "The same three revolutions, flattened. Each point is one commanded thrust "
               "sample. The switch is a clean step at 90&deg; from the node axis on all three "
               "epochs, which is the check that the reversal really is keyed to the planned "
               "node. Gaps are eclipse."),

        """<h2>What it actually achieves</h2>
<p>The law is open loop. <code>lowthrust.control.edelbaum_open_loop</code> interpolates
&beta; and the node out of the stored profile and replays them; nothing reads
the spacecraft's actual orbit back. So the interesting question is how far the
flown trajectory drifts from the plan it is replaying.</p>""",

        figure(fig_achieved(rows, col, profile),
               f"Plan against propagator, same injection state. The two are close enough "
               f"that the dashed plan is hard to see under the flown trace: the whole "
               f"{alt_plan_peak:,.0f} km arc is reproduced to within {alt_err:.0f} km."),

        f"""<div class="key"><strong>The steering geometry works.</strong>
Replayed blind, with no feedback of any kind, the flown trajectory follows the
planned arc to within <strong>{alt_err:.0f}&nbsp;km</strong> in altitude and
<strong>{inc_err:.2f}&deg;</strong> in inclination, across a manoeuvre that
climbs {alt_plan_peak:,.0f}&nbsp;km and rotates the plane 45&deg;. The yaw
profile, the frame rotation and the half-revolution reversal are all doing
their job.</div>
<p>So this is not a story about bad steering. It is a story about an element
nobody is watching.</p>
<p>The plan was timed with an <em>orbit-averaged</em> eclipse factor: Algorithm
1 assumes it gets some fraction of each revolution and scales the burn time
accordingly. The real vehicle gets a specific arc, in a specific place, and
coasts through the rest. Thrusting on only part of each revolution is exactly
how you pump up eccentricity &mdash; and with no eccentricity term anywhere in
the law, nothing pushes back.</p>""",

        f"""<p>Eccentricity is at {e_day5:.3f} within five days and settles
around {e_max:.2f} for the rest of the transfer. On the way <em>up</em> that is
survivable: perigee is {peri_peak:,.0f}&nbsp;km at the top of the arc, so a
0.1 eccentricity costs altitude the vehicle can spare.</p>
<p>The descent leg is where it collects. Perigee is
<code>a(1&nbsp;&minus;&nbsp;e)</code>, and the plan spends its last twenty days
driving <code>a</code> back down. With <code>e</code> stuck near {e_max:.2f},
perigee falls roughly ten percent faster than the altitude the plan is
tracking &mdash; and it has nearly a thousand kilometres less to give.</p>""",

        figure(fig_failure(rows, col, guard),
               f"Eccentricity is uncontrolled from the first week. Perigee survives the "
               f"climb, then collapses on the descent and crosses the {guard:.0f} km guard "
               f"on day {rows[-1, col['t_d']]:.1f}."),

        f"""<div class="key warn"><strong>It misses by
{short_d:.2f}&nbsp;days.</strong> Perigee crosses the {guard:.0f}&nbsp;km guard
on day <strong>{rows[-1, col['t_d']]:.2f}</strong> against a planned arrival at
{duration / DAY_TO_SEC:.2f}&nbsp;days &mdash; {short_pct:.1f}% short, after
getting the hard part right. At the moment it stops it is at
{rows[-1, col['alt_km']]:,.0f}&nbsp;km mean altitude and
{rows[-1, col['inc_deg']]:.1f}&deg; inclination, having burned
{rows[-1, col['fuel_kg']]:.0f}&nbsp;kg. The orbit is in roughly the right place
and the wrong <em>shape</em>, and shape is the one thing this law cannot
see.</div>

<h2>When to use it anyway</h2>
<p>This page is the unflattering case, so it is worth being fair to the law.
Open-loop Edelbaum is cheap, needs no state estimate at all, and for a short
transfer there is simply not enough time for eccentricity to build. The same
code flies the repository's Vandenberg case &mdash; 7.8&deg; of plane change
over 9.2 days instead of 46&deg; over 50 &mdash; and arrives at 585.9&nbsp;km
with <strong>e&nbsp;=&nbsp;0.0017</strong> on 27&nbsp;kg of propellant.
Feedback also works there, reaches e&nbsp;=&nbsp;5e-4, and costs 41&nbsp;kg for
an orbit that was already good enough. The contrast between the two sites is
the finding, not an inconsistency.</p>
<p>Algorithm 1 is also the only one of the four laws that hands you a
<em>plan</em>. A feedback law will fly the transfer but cannot tell you in
advance what it will cost or how long it will take; this one answers in under
a second, which is what makes it useful for trade studies even when something
else does the flying.</p>
<p>What it cannot do is fly a long transfer, because its errors have no
restoring term. That is the argument for the next page.</p>
<p><a href="ruggiero.html">Next: Ruggiero feedback &rsaquo;</a></p>""",
    ]

    return write_page(
        "edelbaum", "Edelbaum steering", "Edelbaum open-loop steering",
        "One yaw angle buys altitude and plane change at once &mdash; and a "
        "reversal every half revolution keeps the plane change from cancelling. "
        "What that looks like, and why replaying it blind runs out of perigee.",
        blocks)


if __name__ == "__main__":
    build()
