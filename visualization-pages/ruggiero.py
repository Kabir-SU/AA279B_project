"""Ruggiero feedback: three elements competing for one thrust vector.

Mechanism panels call `control`'s own internals, so the curves are the law
itself rather than a restatement of it. Evidence is the Cape -> SSO feedback
propagation cached in data/cape.json.
"""

import json
import pathlib

import numpy as np
import plotly.graph_objects as go
import scenarios._sso as S
from _style import ELECTRIC, FAIL, IMPULSIVE, MUTED, RULE, figure, layout, write_page
from constants import R_EARTH
from lowthrust.control import (
    _eccentric_anomaly,
    _element_directions,
    _max_rates,
)
from plotly.subplots import make_subplots

DATA = pathlib.Path(__file__).parent / "data" / "cape.json"

# The Cape scenario's own gains, mirrored from scenarios/_sso.py. They are
# baked into the closure `ruggiero_feedback` returns, so there is nothing to
# read back at build time: keep these in step by hand if the scenario changes.
E_GAIN = 200.0
E_LIMIT = 0.05
TOL = (2.0, 1e-4, 1e-4)
TAPER = 3600.0

COLOUR = {"a": IMPULSIVE, "e": FAIL, "i": ELECTRIC}
LABEL = {"a": "semimajor axis", "e": "eccentricity", "i": "inclination"}


def load():
    d = json.loads(DATA.read_text())
    col = {c: i for i, c in enumerate(d["cols"])}
    r = next(x for x in d["runs"] if x["control"] == "ruggiero")
    return d, col, r, np.array(r["rows"], dtype=float)


def weights(rows, col):
    """Per-element blend weight, in seconds of time-to-go, along the flown run.

    weight = gain * error / (best achievable rate). The rates come from
    `lowthrust.control._max_rates`, so this is the law's own arithmetic, not a copy.
    """
    out = {k: np.zeros(len(rows)) for k in ("a", "e", "i")}
    for k, row in enumerate(rows):
        a = row[col["alt_km"]] + R_EARTH
        e = row[col["e"]]
        inc = np.deg2rad(row[col["inc_deg"]])
        mass = S.MASS_0 - row[col["fuel_kg"]]
        accel = S.THRUST_N / max(mass, 1e-9) / 1000.0
        rates = _max_rates(a, e, inc, a * (1.0 - e * e), accel)
        err = {"a": S.TARGET_A - a, "e": 0.0 - e, "i": S.TARGET_I - inc}
        gain = {"a": 1.0, "i": 1.0, "e": 1.0 + E_GAIN * (e / E_LIMIT) ** 2}
        for key in ("a", "e", "i"):
            out[key][k] = gain[key] * err[key] / rates[key]
    return out


def fig_elements(rows, col, target):
    """Panel: every controlled element against its target, over the transfer."""
    t = rows[:, col["t_d"]]
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        subplot_titles=("semimajor-axis altitude", "eccentricity", "inclination"))
    fig.add_trace(go.Scatter(
        x=t, y=rows[:, col["alt_km"]], mode="lines", name="flown",
        line={"color": COLOUR["a"], "width": 2.6}, showlegend=False,
        hovertemplate="%{x:.1f} d<br>%{y:.1f} km<extra></extra>"), row=1, col=1)
    fig.add_hline(y=target["alt"], line={"color": MUTED, "dash": "dot"}, row=1, col=1,
                  annotation_text=f'target {target["alt"]:.0f} km',
                  annotation_position="bottom right")
    fig.add_trace(go.Scatter(
        x=t, y=rows[:, col["e"]], mode="lines", name="flown",
        line={"color": COLOUR["e"], "width": 2.6}, showlegend=False,
        hovertemplate="%{x:.1f} d<br>e = %{y:.5f}<extra></extra>"), row=2, col=1)
    fig.add_hline(y=E_LIMIT, line={"color": FAIL, "dash": "dash"}, row=2, col=1,
                  annotation_text=f"penalty limit {E_LIMIT}",
                  annotation_position="top right")
    fig.add_trace(go.Scatter(
        x=t, y=rows[:, col["inc_deg"]], mode="lines", name="flown",
        line={"color": COLOUR["i"], "width": 2.6}, showlegend=False,
        hovertemplate="%{x:.1f} d<br>%{y:.3f}&deg;<extra></extra>"), row=3, col=1)
    fig.add_hline(y=target["inc"], line={"color": MUTED, "dash": "dot"}, row=3, col=1,
                  annotation_text=f'target {target["inc"]:.2f}&deg;',
                  annotation_position="bottom right")
    fig.update_layout(**layout(
        "All three elements arrive &mdash; eccentricity never leaves the floor",
        "", "", height=720, showlegend=False))
    fig.update_xaxes(title_text="mission time, days", row=3, col=1)
    fig.update_yaxes(title_text="km", row=1, col=1)
    fig.update_yaxes(title_text="e", row=2, col=1, type="log")
    fig.update_yaxes(title_text="deg", row=3, col=1)
    return fig


def fig_sphere(rows, col):
    """Panel: the three per-element optimal directions over one revolution.

    Drawn in the RTN frame on the unit sphere. The point of the figure is
    that `a`, `e` and `i` each want a different vector and the thruster has
    only one, so the law has to pick a compromise every instant.
    """
    k = int(0.35 * (len(rows) - 1))
    a = rows[k, col["alt_km"]] + R_EARTH
    e = max(float(rows[k, col["e"]]), 1e-6)
    inc = np.deg2rad(rows[k, col["inc_deg"]])
    argp = np.deg2rad(rows[k, col["argp_deg"]])
    mass = S.MASS_0 - rows[k, col["fuel_kg"]]
    accel = S.THRUST_N / mass / 1000.0
    rates = _max_rates(a, e, inc, a * (1.0 - e * e), accel)
    err = {"a": S.TARGET_A - a, "e": -e, "i": S.TARGET_I - inc}
    gain = {"a": 1.0, "i": 1.0, "e": 1.0 + E_GAIN * (e / E_LIMIT) ** 2}

    nus = np.linspace(-np.pi, np.pi, 240)
    curves = {key: np.zeros((len(nus), 3)) for key in ("a", "e", "i")}
    blend = np.zeros((len(nus), 3))
    for j, nu in enumerate(nus):
        E = _eccentric_anomaly(e, nu)
        dirs = _element_directions(e, nu, E, argp + nu)
        total = np.zeros(3)
        for key in ("a", "e", "i"):
            curves[key][j] = dirs[key]
            total += gain[key] * err[key] / rates[key] * dirs[key]
        blend[j] = total / np.linalg.norm(total)

    fig = go.Figure()
    th, ph = np.mgrid[0:2 * np.pi:48j, 0:np.pi:24j]
    fig.add_trace(go.Surface(
        x=np.cos(th) * np.sin(ph), y=np.sin(th) * np.sin(ph), z=np.cos(ph),
        showscale=False, opacity=0.13,
        colorscale=[[0, "#c8d2dc"], [1, "#c8d2dc"]], hoverinfo="skip"))
    for key in ("a", "e", "i"):
        c = curves[key]
        fig.add_trace(go.Scatter3d(
            x=c[:, 0], y=c[:, 1], z=c[:, 2], mode="lines",
            line={"color": COLOUR[key], "width": 6},
            name=f"best for {LABEL[key]}",
            hovertemplate=f"{LABEL[key]}<extra></extra>"))
    fig.add_trace(go.Scatter3d(
        x=blend[:, 0], y=blend[:, 1], z=blend[:, 2], mode="lines",
        line={"color": "#15202b", "width": 8, "dash": "dot"},
        name="what the law commands",
        hovertemplate="commanded<extra></extra>"))
    for vec, label in (((1, 0, 0), "radial"), ((0, 1, 0), "along-track"),
                       ((0, 0, 1), "normal")):
        fig.add_trace(go.Scatter3d(
            x=[0, vec[0] * 1.32], y=[0, vec[1] * 1.32], z=[0, vec[2] * 1.32],
            mode="lines+text", line={"color": RULE, "width": 3},
            text=["", label], textposition="top center",
            showlegend=False, hoverinfo="skip"))

    fig.update_layout(
        template="plotly_white", height=700,
        title={"text": f"Three elements, three wanted directions, one thruster "
                       f"&mdash; day {rows[k, col['t_d']]:.0f}",
               "font": {"size": 18}, "x": 0.01, "xanchor": "left", "y": 0.97,
               "yanchor": "top", "yref": "container", "automargin": True},
        scene={"aspectmode": "cube",
               "xaxis": {"title": "radial", "range": [-1.4, 1.4], "showbackground": False},
               "yaxis": {"title": "along-track", "range": [-1.4, 1.4], "showbackground": False},
               "zaxis": {"title": "normal", "range": [-1.4, 1.4], "showbackground": False},
               "camera": {"eye": {"x": 1.5, "y": 1.45, "z": 1.0}}},
        legend={"x": 0.01, "y": 0.92, "bgcolor": "rgba(255,255,255,0.85)"},
        margin={"l": 0, "r": 0, "t": 110, "b": 0})
    return fig


def fig_weights(rows, col, w):
    """Panel: the blend weights, in seconds of time-to-go, over the transfer."""
    t = rows[:, col["t_d"]]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for key in ("a", "e", "i"):
        fig.add_trace(go.Scatter(
            x=t, y=np.abs(w[key]), mode="lines", name=f"{LABEL[key]}",
            line={"color": COLOUR[key], "width": 2.4},
            hovertemplate="%{x:.1f} d<br>%{y:,.0f} s<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=t, y=rows[:, col["throttle"]], mode="lines", name="throttle",
        line={"color": MUTED, "width": 1.2}, opacity=0.55,
        hovertemplate="%{x:.1f} d<br>throttle %{y:.2f}<extra></extra>"),
        secondary_y=True)
    fig.add_hline(y=TAPER, line={"color": MUTED, "dash": "dash"},
                  annotation_text=f"taper threshold, {TAPER:,.0f} s",
                  annotation_position="bottom right")
    fig.update_layout(**layout(
        "Who is winning the argument, in seconds of work remaining",
        "mission time, days", "|weight|, seconds of time-to-go",
        height=520, yaxis={"type": "log"}))
    fig.update_yaxes(title_text="throttle", secondary_y=True, range=[0, 1.05],
                     showgrid=False)
    return fig


def fig_details():
    """Panel: the three numerical devices that make the law flyable."""
    fig = make_subplots(
        rows=1, cols=3, horizontal_spacing=0.08,
        subplot_titles=("eccentricity penalty", "throttle taper",
                        "softened inclination switch"))
    es = np.linspace(0, E_LIMIT * 1.25, 200)
    fig.add_trace(go.Scatter(
        x=es, y=1.0 + E_GAIN * (es / E_LIMIT) ** 2, mode="lines",
        line={"color": FAIL, "width": 2.6}, showlegend=False,
        hovertemplate="e = %{x:.4f}<br>gain %{y:,.0f}&times;<extra></extra>"),
        row=1, col=1)
    fig.add_vline(x=E_LIMIT, line={"color": MUTED, "dash": "dash"}, row=1, col=1)

    mag = np.linspace(0, TAPER * 1.6, 200)
    fig.add_trace(go.Scatter(
        x=mag / 3600.0, y=np.clip(mag / TAPER, 0, 1), mode="lines",
        line={"color": IMPULSIVE, "width": 2.6}, showlegend=False,
        hovertemplate="%{x:.2f} h of work<br>throttle %{y:.2f}<extra></extra>"),
        row=1, col=2)

    swing = np.linspace(-0.25, 0.25, 400)
    fig.add_trace(go.Scatter(
        x=swing, y=np.sign(swing), mode="lines", name="sign",
        line={"color": MUTED, "width": 2, "dash": "dot"},
        hovertemplate="sign<extra></extra>"), row=1, col=3)
    fig.add_trace(go.Scatter(
        x=swing, y=np.tanh(swing / 0.05), mode="lines", name="tanh, softness 0.05",
        line={"color": ELECTRIC, "width": 2.6},
        hovertemplate="tanh<extra></extra>"), row=1, col=3)

    fig.update_layout(**layout(
        "Three devices that keep the integrator alive", "", "",
        height=380, margin={"l": 60, "r": 20, "t": 110, "b": 60}))
    fig.update_xaxes(title_text="eccentricity", row=1, col=1)
    fig.update_yaxes(title_text="weight multiplier", row=1, col=1)
    fig.update_xaxes(title_text="remaining work, hours", row=1, col=2)
    fig.update_yaxes(title_text="throttle", row=1, col=2)
    fig.update_xaxes(title_text="cos(argument of latitude)", row=1, col=3)
    fig.update_yaxes(title_text="normal sign", row=1, col=3)
    fig.update_layout(legend={"x": 0.68, "y": -0.32, "xanchor": "left",
                              "orientation": "h"})
    return fig


def fig_compare(d, col):
    """Panel: the one element that separates this law from the open-loop one."""
    fig = go.Figure()
    for control, colour, dash in (("open-loop", FAIL, "solid"),
                                  ("ruggiero", IMPULSIVE, "solid")):
        r = next(x for x in d["runs"] if x["control"] == control)
        rows = np.array(r["rows"], dtype=float)
        fig.add_trace(go.Scatter(
            x=rows[:, col["t_d"]], y=rows[:, col["e"]], mode="lines",
            name=control + (" (decayed)" if r["decayed"] else " (arrived)"),
            line={"color": colour, "width": 2.6, "dash": dash},
            hovertemplate="%{x:.1f} d<br>e = %{y:.5f}<extra>"
                          f"{control}</extra>"))
    fig.update_layout(**layout(
        "The same transfer, the same injection state, two laws",
        "mission time, days", "eccentricity", height=460,
        yaxis={"type": "log"}))
    return fig


def build():
    d, col, _run, rows = load()
    target = d["target"]
    w = weights(rows, col)
    final = rows[-1]
    e_peak = float(rows[:, col["e"]].max())
    coast = float((rows[:, col["throttle"]] <= 0.0).mean() * 100.0)

    blocks = [
        """<h2>The idea</h2>
<p>Edelbaum replays a plan. This law throws the plan away and asks a different
question every instant: <em>given where I actually am, which way should I push
right now?</em></p>
<p>The starting point is a table in Ruggiero et al. (IEPC-2011-102, Table 1)
giving, for each orbital element separately, the thrust direction that changes
that element fastest. Those directions are known in closed form from the Gauss
variational equations. The catch is that they disagree. Semimajor axis and
eccentricity both want in-plane thrust, at different angles; inclination wants
pure out-of-plane thrust. A spacecraft has one thruster and must choose.</p>""",

        figure(fig_sphere(rows, col),
               "The three coloured curves are where each element separately wants the "
               "thrust pointed, traced over one revolution in the spacecraft's own radial / "
               "along-track / normal frame. The dotted black curve is what the law actually "
               "commands. Computed by calling <code>lowthrust.control._element_directions</code> and "
               "<code>lowthrust.control._max_rates</code> directly, at a real state from the flown "
               "transfer."),

        """<p>Rotate it and the geometry of the problem is immediate. The
semimajor-axis and eccentricity curves hug the along-track axis &mdash; they
are in-plane, they differ only by a modest pitch angle, and a compromise
between them costs little. The inclination curve is somewhere else entirely:
straight up and down the normal axis, orthogonal to both. Any thrust spent on
inclination is thrust not spent on the other two, and vice versa. There is no
clever angle that serves all three.</p>
<p>So the law blends. Each element's preferred direction is weighted and the
sum is normalised. Everything interesting is in the weighting.</p>

<h2>Weighting by time-to-go, not by error</h2>
<p>The obvious choice is to weight each element by its relative error,
<code>error / target</code>. That fails here for a specific and slightly
funny reason: <strong>the target eccentricity is zero</strong>. Dividing by it
is undefined, and the element the controller mainly exists to protect would be
the one it could not weigh.</p>
<p>So the weight is <code>error / (fastest achievable rate)</code> instead.
Dividing an error by a rate gives a <em>time</em>: how many seconds this
element would need if the thruster did nothing else. That is a quantity every
element has, including one whose target is zero, and it is directly
comparable across elements with completely different units &mdash; kilometres,
dimensionless, radians. Whichever element has the most seconds of work left
pulls the hardest.</p>""",

        figure(fig_weights(rows, col, w),
               "Each element's weight along the flown transfer, in seconds of remaining "
               "work, on a log axis. Recomputed here from the flown state with the law's own "
               "<code>_max_rates</code>. The grey trace is the actual commanded throttle."),

        """<p>Read that figure left to right and you can watch the controller
change its mind. Early on, semimajor axis and inclination carry tens of
millions of seconds of work each and eccentricity is negligible &mdash; it is
near zero and nothing is pushing it. As the transfer proceeds both big terms
come down. Eccentricity's weight stays low the entire time, which is the
system working: it is being held down, so it never accumulates work to
do.</p>
<p>That last point is the one to be careful about. A low weight does not mean
the element is being ignored; it means the element has nothing to complain
about <em>because</em> it is being watched. Which is exactly the mechanism the
open-loop law lacks.</p>

<h2>Three devices that keep it flyable</h2>
<p>The blend above is the whole idea, and on its own it does not fly. Three
numerical devices in <code>lowthrust.control.ruggiero_feedback</code> make the difference
between a law that works on paper and one the integrator will actually
accept.</p>""",

        figure(fig_details(),
               "Left: the eccentricity weight is multiplied by "
               "1&nbsp;+&nbsp;gain&middot;(e/limit)&sup2;, so e is ignored while harmless "
               "and dominates near the limit. Middle: below one hour of remaining work the "
               "throttle ramps down instead of staying wide open. Right: the hard sign flip "
               "on inclination, replaced by a tanh over a narrow band."),

        f"""<ul>
<li><strong>The eccentricity penalty.</strong> The <code>e</code> weight is
multiplied by <code>1 + gain&middot;(e/limit)&sup2;</code>. At the gain this
scenario uses ({E_GAIN:.0f}) a small eccentricity is almost free, and an
eccentricity approaching the {E_LIMIT} limit multiplies its own weight by
hundreds &mdash; the controller drops everything and fixes it. This is the
penalty idea borrowed from the Q-law and applied to the simpler one.</li>
<li><strong>The throttle taper.</strong> The blend vector is a sum of
times-to-go, so its magnitude <em>is</em> the remaining work in seconds.
Below {TAPER:,.0f} s the throttle ramps down linearly. Without it the law
commands full thrust right up to the deadband edge while normalising a vector
that has shrunk to rounding noise; the direction then flails, the right-hand
side stops being smooth, and the integrator collapses its step size. The
measured cost of omitting it, recorded in the source: one 10-day segment of a
GPS transfer went from 7 seconds to over 16 minutes.</li>
<li><strong>The softened switch.</strong> Inclination's direction is
<code>sign(cos&nbsp;&theta;)</code>, a hard reversal twice per revolution
&mdash; physically right, numerically expensive. Replacing it with
<code>tanh(cos&nbsp;&theta;&nbsp;/&nbsp;softness)</code> differs from the sign
only in a narrow band around the switch, and in that band out-of-plane thrust
barely moves inclination anyway. Ruggiero's own efficiency argument, applied
to the switch instead of the orbit arc.</li>
</ul>

<h2>What it achieves</h2>""",

        figure(fig_elements(rows, col, target),
               f"The Cape transfer under feedback. Note the log scale on eccentricity: it "
               f"peaks at {e_peak:.4f}, a factor of {E_LIMIT / e_peak:.0f} below the penalty "
               f"limit, so the penalty term never has to do anything dramatic across the "
               f"whole {final[col['t_d']]:.0f}-day transfer."),

        f"""<div class="key"><strong>It arrives.</strong> After
{final[col['t_d']]:.1f}&nbsp;days the vehicle is at
{final[col['alt_km']]:.1f}&nbsp;km against a {target['alt']:.0f}&nbsp;km
target, inclination {final[col['inc_deg']]:.2f}&deg; against
{target['inc']:.2f}&deg;, and <strong>e&nbsp;=&nbsp;{final[col['e']]:.5f}</strong>
&mdash; having burned {final[col['fuel_kg']]:.0f}&nbsp;kg. Peak eccentricity
over the whole transfer was {e_peak:.5f}.</div>
<p>The comparison that matters is the single element the open-loop law had no
term for.</p>""",

        figure(fig_compare(d, col),
               "Eccentricity under both laws, log axis, same injection state. The open-loop "
               "run ends where perigee reached the 120 km guard."),

        f"""<p>Two orders of magnitude, and it is the whole difference between
arriving and not.</p>

<h2>What it costs, and what it gives up</h2>
<p>Feedback is not free. Holding eccentricity down means spending thrust on it,
so the vehicle climbs more slowly than the Edelbaum plan assumes: this transfer
takes {final[col['t_d']]:.0f} days against the plan's 49.9, and burns
{final[col['fuel_kg']]:.0f}&nbsp;kg against the plan's 132. The law also
coasts {coast:.0f}% of the time here, partly in eclipse and partly inside the
deadband where it deliberately holds rather than chattering.</p>
<p>The more interesting omission is deliberate. <strong>RAAN is not
controlled.</strong> An equinoctial Q-law closing on the node was written and
then removed, and the reason is recorded in the source: the node is far cheaper
to buy with launch timing, because rotating the injection longitude rotates the
entire transfer for free. Spending thrust on it costs semimajor axis and
inclination that nothing else can supply. The measurement that settled it:
offsetting the inclination switch by 60&deg; to steer the node dropped achieved
inclination from 54.94&deg; to 33.88&deg;. The node is bought separately
&mdash; which is what the <a href="phasing.html">phasing page</a> is
about.</p>
<p>And because this law has no plan, it cannot tell you in advance what the
transfer will cost. That is Edelbaum's job. In practice the two are used
together: Algorithm 1 sizes the mission, feedback flies it.</p>
<p><a href="costate.html">Next: costate optimal steering &rsaquo;</a></p>""",
    ]

    return write_page(
        "ruggiero", "Ruggiero feedback", "Ruggiero feedback steering",
        "Three orbital elements each want the thrust pointed somewhere "
        "different. Weighting them by how long each would take to fix turns "
        "that argument into one vector &mdash; and holds eccentricity where "
        "the open-loop law lost it.",
        blocks)


if __name__ == "__main__":
    build()
