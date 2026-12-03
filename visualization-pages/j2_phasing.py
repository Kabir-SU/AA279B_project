"""Bang-bang phasing: the law with no steering in it at all.

Named j2_phasing rather than phasing because, when it was written, a page of
that name would have shadowed the repository's top-level `phasing` module
(build.py puts this directory first on sys.path). That module is now
`lowthrust.phasing`, so the clash is gone; the name is kept.

Everything is read from data/phasing.json (see export_phasing.py), which is
the six-satellite run scenarios/results.md records.
"""

import json
import pathlib

import numpy as np
import plotly.graph_objects as go
from _style import FAIL, IMPULSIVE, MUTED, RULE, figure, layout, write_page
from plotly.subplots import make_subplots

DATA = pathlib.Path(__file__).parent / "data" / "phasing.json"
# One colour per satellite, light to dark with the size of its manoeuvre.
RAMP = ["#9aa7b4", "#a8c4dd", "#6f9bc4", "#3f74a5", "#1f4e79", "#102d47"]


def load():
    d = json.loads(DATA.read_text())
    col = {c: i for i, c in enumerate(d["cols"])}
    runs = d["runs"]
    for r in runs:
        r["arr"] = np.array(r["rows"], dtype=float)
    return d, col, runs


def label(r):
    return f'sat {r["sat"]} &middot; {r["target_deg"]:.0f}&deg;'


def fig_trapezoids(d, col, runs):
    """Panel: the semimajor-axis trapezoids themselves."""
    fig = go.Figure()
    for j, r in enumerate(runs):
        a = r["arr"]
        fig.add_trace(go.Scatter(
            x=a[:, col["t_d"]], y=a[:, col["a_km"]], mode="lines", name=label(r),
            line={"color": RAMP[j], "width": 2.4},
            hovertemplate="%{x:.1f} d<br>a = %{y:,.1f} km<extra>"
                          f'sat {r["sat"]}</extra>'))
    fig.add_hline(y=d["case"]["a_park"], line={"color": MUTED, "dash": "dot"},
                  annotation_text="parking orbit", annotation_position="bottom right")
    fig.add_vline(x=d["case"]["t_total_d"], line={"color": FAIL, "dash": "dash"},
                  annotation_text="manoeuvre ends", annotation_position="top left")
    fig.update_layout(**layout(
        "Six satellites, six trapezoids &mdash; thrust up, coast, thrust back down",
        "mission time, days", "semimajor axis, km", height=560))
    return fig


def fig_raan(d, col, runs):
    """Panel: the node spread opening up, and then holding."""
    fig = go.Figure()
    for j, r in enumerate(runs):
        a = r["arr"]
        fig.add_trace(go.Scatter(
            x=a[:, col["t_d"]], y=a[:, col["raan_rel_deg"]], mode="lines",
            name=label(r), line={"color": RAMP[j], "width": 2.4},
            hovertemplate="%{x:.1f} d<br>&Delta;&Omega; = %{y:.2f}&deg;<extra>"
                          f'sat {r["sat"]}</extra>'))
        if r["target_deg"]:
            fig.add_hline(y=r["target_deg"], line={"color": RULE, "dash": "dot"})
    fig.add_vline(x=d["case"]["t_total_d"], line={"color": FAIL, "dash": "dash"},
                  annotation_text="manoeuvre ends", annotation_position="top left")
    fig.update_layout(**layout(
        "RAAN relative to satellite 0 &mdash; the spread opens, then freezes",
        "mission time, days", "&Delta;&Omega; from satellite 0, deg", height=560))
    return fig


def fig_rates(d, col, runs):
    """Panel: the nodal rates, which is where the word 'locked' is earned."""
    fig = go.Figure()
    for j, r in enumerate(runs):
        a = r["arr"]
        fig.add_trace(go.Scatter(
            x=a[:, col["t_d"]], y=a[:, col["raan_rate_dpd"]], mode="lines",
            name=label(r), line={"color": RAMP[j], "width": 2.2},
            hovertemplate="%{x:.1f} d<br>%{y:.4f} &deg;/day<extra>"
                          f'sat {r["sat"]}</extra>'))
    fig.add_hline(y=d["case"]["omega_dot_0_dpd"], line={"color": MUTED, "dash": "dot"},
                  annotation_text=f'parking rate {d["case"]["omega_dot_0_dpd"]:.3f} &deg;/day',
                  annotation_position="bottom right")
    fig.add_vline(x=d["case"]["t_total_d"], line={"color": FAIL, "dash": "dash"},
                  annotation_text="manoeuvre ends", annotation_position="top left")
    fig.update_layout(**layout(
        "Nodal regression rate &mdash; different during the manoeuvre, common afterwards",
        "mission time, days", "d&Omega;/dt, deg/day", height=520))
    return fig


def fig_cost(runs):
    """Panel: what the spread costs, and the error that comes with it."""
    tgt = [r["target_deg"] for r in runs]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(
        x=tgt, y=[r["prop_kg"] for r in runs], mode="lines+markers",
        name="propellant", line={"color": IMPULSIVE, "width": 2.6},
        marker={"size": 9},
        hovertemplate="%{x:.0f}&deg;<br>%{y:.2f} kg<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=tgt, y=[r["error_deg"] for r in runs], mode="lines+markers",
        name="node error", line={"color": FAIL, "width": 2.6, "dash": "dash"},
        marker={"size": 9, "symbol": "diamond"},
        hovertemplate="%{x:.0f}&deg;<br>error %{y:+.3f}&deg;<extra></extra>"),
        secondary_y=True)
    fig.update_layout(**layout(
        "Cost and error both grow with the spread &mdash; and the error only grows one way",
        "requested &Delta;&Omega;, deg", "propellant, kg", height=480))
    fig.update_yaxes(title_text="node error, deg", secondary_y=True, showgrid=False)
    return fig


def build():
    d, col, runs = load()
    case = d["case"]
    worst = max(runs, key=lambda r: abs(r["error_deg"]))
    biggest = max(runs, key=lambda r: r["delta_a_km"])

    # Propulsion, derived from the scenario's own (power, eta, Isp) rather
    # than quoted, so the page states the thrust level it actually flew.
    power, isp, mass_0 = case["power_kw"], case["isp"], case["mass_0"]
    thrust_n = case["a_T"] * 1e3 * mass_0          # a_T is km/s^2
    accel_mm = case["a_T"] * 1e6
    tw = case["a_T"] * 1e3 / 9.80665
    longest = biggest["t_burn_up_d"]
    longest_dn = biggest["t_burn_dn_d"]
    total_prop = sum(r["prop_kg"] for r in runs)
    a_drift = [abs(r["a_f_km"] - case["a_park"]) for r in runs]

    table = "".join(
        f'<tr><td>sat {r["sat"]}</td>'
        f'<td class="num">{r["target_deg"]:.0f}</td>'
        f'<td class="num">{r["delta_a_km"]:,.1f}</td>'
        f'<td class="num">{r["t_burn_up_d"]:.2f}</td>'
        f'<td class="num">{r["t_coast_d"]:.1f}</td>'
        f'<td class="num">{r["achieved_deg"]:.3f}</td>'
        f'<td class="num">{r["error_deg"]:+.3f}</td>'
        f'<td class="num">{r["prop_kg"]:.2f}</td></tr>'
        for r in runs)

    blocks = [
        f"""<h2>The idea</h2>
<p>The other three pages are about where to point the thruster. This one is
not, because here the thrust direction is never in question: it is
<strong>along-track, forwards or backwards, nothing else</strong>. There is no
pitch angle, no yaw angle, no blend, no optimizer. The control is
<em>when</em>.</p>
<div class="key"><strong>"Bang-bang" means the throttle, not the burn.</strong>
This is low-thrust electric propulsion, like every other page here &mdash; a
{power:.0f}&nbsp;kW Hall thruster at I<sub>sp</sub>&nbsp;=&nbsp;{isp:,.0f}&nbsp;s,
giving <strong>{thrust_n:.2f}&nbsp;N</strong> on a
{mass_0:,.0f}&nbsp;kg spacecraft, an acceleration of
{accel_mm:.2f}&nbsp;mm/s&sup2; or about
{tw * 1e5:.0f}&times;10<sup>&minus;5</sup>&nbsp;<em>g</em>. Nothing here is impulsive. The thruster is simply
either fully on or fully off, and when it is on it stays on for a long time:
the largest manoeuvre below burns for <strong>{longest:.1f}&nbsp;days</strong>
continuously on the way up and {longest_dn:.1f} on the way back down. It is
the highest-powered case in the study &mdash; Case A runs 10&nbsp;kW.</div>
<p>The problem is spreading a constellation out in right ascension of the
ascending node. Six satellites launch into one plane and need to end up in
six planes 60&deg; apart. Rotating an orbit plane directly is the single most
expensive thing you can do with a thruster &mdash; the Edelbaum page spent
9&nbsp;km/s on 46&deg; of it.</p>
<p>So do not rotate it. Let J2 do the work.</p>

<h2>The mechanism</h2>
<p>Earth's equatorial bulge makes every orbit plane regress, at a rate that
depends on the orbit:</p>
<p style="text-align:center"><code>&Omega;&#775; &prop;
a<sup>&minus;7/2</sup>&nbsp;cos&nbsp;i</code></p>
<p>Two satellites at slightly different altitudes therefore drift apart in
node, for free, forever. The trick is to make that drift temporary and
controllable: raise a satellite by &Delta;a, leave it there a while, then put
it back. While it is high it regresses more slowly than its neighbours and
accumulates a node offset; once it returns to the parking altitude it shares
their rate again and the offset it built up simply stays.</p>
<p>Differentiating the rate and integrating over the manoeuvre gives the
offset in closed form, with no optimizer anywhere:</p>
<p style="text-align:center"><code>&Delta;&Omega; =
&minus;(7/2)&middot;(&Omega;&#775;&#8320;/a&#8320;)&middot;&Delta;a&middot;(T<sub>b</sub>
+ T<sub>c</sub>)</code></p>
<p>Every satellite gets the same total manoeuvre window
({case["t_total_d"]:.0f} days here) and the same thruster; the only thing that
differs between them is how high they go. Invert the formula for &Delta;a,
and the plan is done.</p>""",

        figure(fig_trapezoids(d, col, runs),
               f'The six profiles. Satellite 0 is the reference and never thrusts; '
               f'satellite 5 climbs {biggest["delta_a_km"]:,.0f} km to buy 300&deg;. '
               f'Propagated in the seven-state simulator under J2, not drawn from the plan.'),

        f"""<p>That shape &mdash; ramp, flat, ramp &mdash; is the whole
control law, and it is why the file calls it bang-bang. The thruster is either
fully on or fully off, and it only ever points along or against the velocity
vector. <code>lowthrust.phasing.make_phasing_commands</code> is almost entirely a
schedule: work out which leg of the trapezoid the clock is in, return
<code>+v&#770;</code>, <code>&minus;v&#770;</code>, or zero.</p>
<p>Note that the trapezoids are symmetric by design but not quite symmetric in
practice. The climb and the descent take slightly different times
&mdash; {runs[-1]["t_burn_up_d"]:.3f} against {runs[-1]["t_burn_dn_d"]:.3f}
days for satellite 5 &mdash; because the vehicle is lighter on the way down,
so the same thruster produces more acceleration. The planner is mass-aware and
accounts for it.</p>

<h2>Does it work?</h2>""",

        figure(fig_raan(d, col, runs),
               "Node relative to satellite 0, unwrapped. Dotted lines are the targets. "
               "The 15-day tail after the manoeuvre ends is flown with the thrusters off, "
               "as a check."),

        """<p>The spread opens up smoothly and then stops opening. That flat
tail is the point of the whole scheme: the satellites are not being held in
formation by anything, they are simply back at the same semimajor axis, so
they share a nodal rate and the geometry persists with no further
propellant.</p>
<p>The node plot shows it, but the rate plot proves it.</p>""",

        figure(fig_rates(d, col, runs),
               "The instantaneous nodal rate of each satellite, differentiated from the "
               "propagated node history. During the manoeuvre the rates fan out by design; "
               "afterwards they collapse back onto a common value."),

        f"""<p>During the manoeuvre the rates fan out &mdash; that separation
<em>is</em> the mechanism, and the area between the curves is the node offset
being purchased. After the manoeuvre they snap back together onto the parking
rate of {case["omega_dot_0_dpd"]:.3f}&deg;/day. From then on the constellation
rotates rigidly.</p>

<h2>The numbers</h2>
<table>
<tr><th>satellite</th><th>target &Delta;&Omega;</th><th>&Delta;a, km</th>
<th>burn, d</th><th>coast, d</th><th>achieved</th><th>error</th>
<th>propellant</th></tr>
{table}
</table>
<p>Every satellite lands within {abs(worst["error_deg"]):.1f}&deg; of its
target, for {total_prop:.0f}&nbsp;kg across the constellation. For comparison,
the Edelbaum transfer on the first page spent 130&nbsp;kg moving
<em>one</em> satellite through 45&deg; of inclination. Node change bought this
way is roughly free.</p>""",

        figure(fig_cost(runs),
               "Propellant and node error against the size of the requested spread."),

        f"""<div class="key warn"><strong>The error is systematic, not
random.</strong> Every error in the table is <em>positive</em>, and it grows
monotonically with the manoeuvre size: {runs[1]["error_deg"]:+.3f}&deg; at
60&deg;, {worst["error_deg"]:+.3f}&deg; at
{worst["target_deg"]:.0f}&deg;. Random modelling noise would scatter around
zero. This overshoots every time, which means the closed-form planner has a
bias.</div>
<p>The cause is in the planner's own source: it is a Jensen-inequality
effect. The closed form evaluates the nodal-rate derivative at the
<em>nominal</em> semimajor axis and multiplies by the time integral of
&Delta;a, but <code>&Omega;&#775;</code> is a convex function of
<code>a</code>, so the average of the rate over the trapezoid is not the rate
at the average altitude. The bigger the excursion, the bigger the gap &mdash;
exactly the pattern in the table.</p>
<p>It is a sub-1.4&deg; error on a 300&deg; manoeuvre, so for this application
it hardly matters, and a station-keeping controller absorbs it. If it did
matter, <code>lowthrust/phasing_ms.py</code> exists: a per-satellite numerical root-find
against the real simulator, which removes the bias at the cost of actually
having to run the simulator inside the planner.</p>
<div class="key"><strong>One trap worth knowing about.</strong> The
<code>constant_accel</code> option in
<code>lowthrust.phasing.make_phasing_commands</code> reports <em>smaller</em> node
errors, and it is not more accurate. It holds acceleration fixed while the
mass-aware planner expects acceleration to rise as propellant burns, so plan
and simulation disagree &mdash; and that disagreement happens to cancel part
of the Jensen bias above. The errors change sign and shrink. It is two
mistakes partially cancelling, not a better configuration, and the source says
so explicitly.</div>
<p>One more honest detail: the satellites do not return to exactly the parking
altitude. The residuals run up to {max(a_drift):.1f}&nbsp;km, from the same
mass-asymmetry between the up and down legs. At this scale that is a nodal
rate error of a few thousandths of a degree per day, which is why the tail in
the rate plot is very nearly flat rather than exactly flat.</p>

<h2>Why this is the right tool</h2>
<p>This law does badly on every axis the other three are judged by. It is not
optimal, it has no feedback, it cannot respond to anything, and it only
controls one element. It is also the correct answer to this problem, by a wide
margin, for a reason the Ruggiero page already hinted at: when the repository
tried to steer the node with thrust directly &mdash; offsetting the
inclination switch by 60&deg; &mdash; achieved inclination collapsed from
54.94&deg; to 33.88&deg;. Thrust spent rotating the node is thrust taken from
somewhere that needed it.</p>
<p>J2 will rotate your planes for the cost of a small altitude change and some
patience. The only real price is <strong>time</strong>: this manoeuvre takes
{case["t_total_d"]:.0f} days, and halving the time doubles the required
&Delta;a. That is the trade, and for a constellation being deployed once it is
usually an easy one.</p>
<p><a href="steering_overview.html">&lsaquo; Back to the steering overview</a></p>""",
    ]

    return write_page(
        "phasing", "Bang-bang phasing", "Bang-bang phasing",
        "The steering law with no steering in it: thrust is purely along-track "
        "and the only decision is when. Let the Earth's bulge rotate the orbit "
        "planes and just pay for the altitude change.",
        blocks)


if __name__ == "__main__":
    build()
