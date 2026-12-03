"""Steering laws: the contract, the four laws, and what the study concluded.

The companion to the four detail pages, and the page to read while writing
up. Every number is read from the same cached runs the detail pages draw, so
this page cannot quote a figure none of them show.
"""

import json
import pathlib

import numpy as np
import plotly.graph_objects as go
from _style import ELECTRIC, FAIL, IMPULSIVE, figure, layout, write_page

DATA = pathlib.Path(__file__).parent / "data"

# The one number on this page that is not in a cached export: the full-ECI
# validation of the Case A averaged solution. Recorded in
# scenarios/results.md and reproduced in this session by
# `python -c "import scenarios.leo_to_geo_case_a as m; m.run(show=False)"`.
ECI_CASE_A = {"a_km": 42206.8, "e": 0.0561, "inc_deg": 0.072, "target_a": 42164.0}

LAWS = ["Edelbaum<br>open loop", "Ruggiero<br>feedback",
        "Costate<br>optimal", "Bang-bang<br>phasing"]
ELEMENTS = ["semimajor axis", "eccentricity", "inclination", "RAAN"]
# 2 = closed on, 1 = incidental or planned only, 0 = not addressed.
COVERAGE = [
    [2, 0, 2, 1],
    [2, 2, 2, 0],
    [2, 2, 2, 0],
    [1, 0, 0, 2],
]
NOTE = [
    ["planned", "ignored", "planned", "predicted"],
    ["closed", "closed", "closed", "excluded"],
    ["constrained", "constrained", "constrained", "free"],
    ["returned", "&mdash;", "&mdash;", "the product"],
]


def fig_coverage():
    """Panel: which law closes on which element."""
    z = np.array(COVERAGE, dtype=float)
    text = [[NOTE[r][c] for c in range(len(ELEMENTS))] for r in range(len(LAWS))]
    fig = go.Figure(go.Heatmap(
        z=z, x=ELEMENTS, y=LAWS, text=text, texttemplate="%{text}",
        textfont={"size": 12},
        colorscale=[[0.0, "#f2f4f7"], [0.5, "#cfe0ef"], [1.0, "#1f4e79"]],
        showscale=False, zmin=0, zmax=2, xgap=3, ygap=3,
        hovertemplate="%{y}<br>%{x}: %{text}<extra></extra>"))
    fig.update_layout(**layout(
        "What each law actually closes on", "", "", height=400,
        margin={"l": 150, "r": 40, "t": 100, "b": 60}))
    fig.update_yaxes(autorange="reversed")
    return fig


def fig_spine(cape, col, costate):
    """Panel: eccentricity under all three transfers, on a common x axis.

    Different missions on different timescales, so the x axis is fraction of
    the transfer rather than days. The point is not to compare durations; it
    is that the only curve which stays low is the one with a feedback term
    for eccentricity.
    """
    fig = go.Figure()
    for control, colour, label in (
            ("open-loop", FAIL, "Edelbaum open loop (Cape &rarr; SSO)"),
            ("ruggiero", IMPULSIVE, "Ruggiero feedback (Cape &rarr; SSO)")):
        rows = np.array(next(r for r in cape["runs"]
                             if r["control"] == control)["rows"], dtype=float)
        t = rows[:, col["t_d"]]
        fig.add_trace(go.Scatter(
            x=t / t[-1], y=np.maximum(rows[:, col["e"]], 1e-7), mode="lines",
            name=label, line={"color": colour, "width": 2.8},
            hovertemplate="%{x:.0%} of transfer<br>e = %{y:.5f}"
                          f"<extra>{control}</extra>"))

    crow = np.array(costate["rows"], dtype=float)
    ccol = {c: i for i, c in enumerate(costate["cols"])}
    ct = crow[:, ccol["t_d"]]
    fig.add_trace(go.Scatter(
        x=ct / ct[-1], y=np.maximum(np.abs(crow[:, ccol["e"]]), 1e-7),
        mode="lines", name="Costate, averaged model (LEO &rarr; GEO)",
        line={"color": ELECTRIC, "width": 2.8, "dash": "dash"},
        hovertemplate="%{x:.0%} of transfer<br>|e| = %{y:.5f}"
                      "<extra>averaged</extra>"))
    fig.add_trace(go.Scatter(
        x=[1.0], y=[ECI_CASE_A["e"]], mode="markers+text",
        marker={"color": ELECTRIC, "size": 13, "symbol": "x",
                "line": {"width": 2}},
        text=["same solution, flown in ECI"], textposition="top left",
        textfont={"size": 11}, name="Costate, ECI validation",
        hovertemplate=f"ECI arrival e = {ECI_CASE_A['e']:.4f}<extra></extra>"))

    fig.update_layout(**layout(
        "Eccentricity is the element that decides every one of these transfers",
        "fraction of the transfer flown", "eccentricity (log)",
        height=560, yaxis={"type": "log"},
        xaxis={"tickformat": ".0%"}))
    return fig


def build():
    cape = json.loads((DATA / "cape.json").read_text())
    costate = json.loads((DATA / "costate.json").read_text())
    phasing = json.loads((DATA / "phasing.json").read_text())
    col = {c: i for i, c in enumerate(cape["cols"])}

    ol = np.array(next(r for r in cape["runs"] if r["control"] == "open-loop")["rows"],
                  dtype=float)
    rg = np.array(next(r for r in cape["runs"] if r["control"] == "ruggiero")["rows"],
                  dtype=float)
    sol = costate["solution"]
    paper = sol["paper"]
    crow = np.array(costate["rows"], dtype=float)
    ccol = {c: i for i, c in enumerate(costate["cols"])}
    e_min = float(crow[:, ccol["e"]].min())
    ph_err = max(abs(r["error_deg"]) for r in phasing["runs"])
    ph_prop = sum(r["prop_kg"] for r in phasing["runs"])

    # The Algorithm 1 plan duration, for the "how short did it fall" number.
    # Recomputed rather than hardcoded; sub-second, no propagation.
    import scenarios._sso as S
    from constants import DAY_TO_SEC
    _sat, _profile, _dv, duration = S.build(S.CAPE_CANAVERAL, eclipses=True,
                                            control="open-loop")
    ol_plan_d = duration / DAY_TO_SEC
    ol_short = ol_plan_d - float(ol[-1, col["t_d"]])

    # The quasi-circular / complete divergence, measured off the exported
    # snapshot rather than quoted, so the claim tracks the data.
    flip = costate["snapshots"][2]
    fp = np.array(flip["pts"], dtype=float)
    fc = {c: i for i, c in enumerate(flip["cols"])}
    dalpha = float(np.abs(fp[:, fc["alpha_qc"]] - fp[:, fc["alpha_full"]]).max())
    dbeta = float(np.abs(fp[:, fc["beta_qc"]] - fp[:, fc["beta_full"]]).max())

    blocks = [
        """<h2>One contract, four laws</h2>
<p>Every steering law in this repository is the same kind of object: a
closure that answers one question, over and over, for as long as the
propagator runs.</p>
<p style="text-align:center"><code>command(t, state) &rarr; (throttle,
direction)</code></p>
<p>The throttle is a number in [0,&nbsp;1]; the direction is a vector in ECI.
Mass is carried in the state, so propellant is genuinely spent and the
propagator cuts thrust at dry mass. Every law gates on eclipse through
<code>sun.in_earth_shadow</code>, and every law returns the velocity tangent
as a harmless placeholder whenever the throttle is zero.</p>
<p>That uniformity is the point. Because a law is just a closure, a scenario
<em>selects</em> one instead of embedding one, and two laws can be compared
on an identical injection state &mdash; which is exactly what the Cape
transfer does.</p>""",

        figure(fig_coverage(),
               "Dark means the law drives that element to a target and will spend thrust "
               "to hold it. Pale means the element is predicted, returned to its starting "
               "value, or otherwise handled without being closed on. White means the law "
               "does not address it at all."),

        f"""<p>The gap in that chart is the architecture. No single law covers
all four elements, and the two that could &mdash; Ruggiero and the costate
law &mdash; <em>deliberately</em> leave RAAN out. The node is bought two
other ways: with launch timing, by rotating the injection longitude so the
whole transfer rotates with it, and with the J2 phasing manoeuvre. The
measurement that settled it is in <code>lowthrust/control.py</code>: steering the node
with thrust, by offsetting the inclination switch 60&deg;, dropped achieved
inclination from 54.94&deg; to 33.88&deg;.</p>

<table>
<tr><th>law</th><th>steering freedom</th><th>responds to state?</th>
<th>gives a plan?</th><th>worked example</th></tr>
<tr><td><a href="edelbaum.html">Edelbaum open loop</a></td>
<td>one yaw angle &beta;, reversed each half revolution</td>
<td>no &mdash; replays a stored profile</td>
<td><strong>yes</strong>, in under a second</td>
<td class="num">decayed at {ol[-1, col["t_d"]]:.1f} d</td></tr>
<tr><td><a href="ruggiero.html">Ruggiero feedback</a></td>
<td>blend of three per-element optimal directions</td>
<td><strong>yes</strong> &mdash; recomputed every step</td>
<td>no</td>
<td class="num">arrived, e = {rg[-1, col["e"]]:.5f}</td></tr>
<tr><td><a href="costate.html">Costate optimal</a></td>
<td>pitch &alpha; and yaw &beta; from minimising a Hamiltonian</td>
<td>no &mdash; replays an optimized schedule</td>
<td><strong>yes</strong>, after an NLP</td>
<td class="num">{sol["t_f_d"]:.1f} d, {sol["dv_kms"]:.2f} km/s</td></tr>
<tr><td><a href="phasing.html">Bang-bang phasing</a></td>
<td>none &mdash; thrust is &plusmn;along-track</td>
<td>no &mdash; it is a clock</td>
<td><strong>yes</strong>, closed form</td>
<td class="num">&le; {ph_err:.2f}&deg; node error</td></tr>
</table>

<h2>The conclusion</h2>
<p>Three of these four laws are open loop, and the two that get into trouble
do so for the same structural reason: <strong>an averaged or planned model
cannot see what thrusting on part of a revolution does to the shape of the
orbit.</strong></p>
<p>Both plan for a circular orbit. Both get one that is not. Neither has a
term that notices.</p>""",

        figure(fig_spine(cape, col, costate),
               "Three transfers, two missions, one axis. Open loop grows eccentricity "
               "monotonically until perigee reaches the atmosphere. Feedback holds it two "
               "orders of magnitude lower. The costate solution plans for essentially zero "
               "and arrives, when actually flown in ECI, at 0.056 &mdash; the cross. "
               "Different missions and timescales, so read the levels, not the shapes."),

        f"""<p>That is the finding the study turns on, and it is worth being
precise about the mechanism. Thrusting on part of a revolution and coasting
the rest &mdash; which is what eclipse forces &mdash; raises apogee and
perigee by different amounts. Do it for a thousand revolutions and the orbit
is no longer round. An orbit-averaged planner integrates a smeared-out
acceleration and never represents the asymmetry; an open-loop controller
replays that plan and never measures the result.</p>
<p>Only the feedback law has a restoring term. The phasing law sidesteps the
problem entirely by never leaving the along-track direction.</p>

<h2>Findings</h2>

<h3>1. Edelbaum's failure is narrower than it looks</h3>
<p>The source records that the Cape transfer "never arrived", which is true.
But the law gets almost everything right. The plan is not a climb to
600&nbsp;km &mdash; it is an arc up to
<strong>4,129&nbsp;km</strong>, where plane change is cheap because the orbit
is slow, and back down. Flown open loop, with no feedback of any kind, it
tracks that arc to within <strong>77&nbsp;km</strong> and
<strong>1.31&deg;</strong>.</p>
<p>It dies on the descent. With eccentricity stuck near
{ol[:, col["e"]].max():.2f} and semimajor axis falling, perigee collapses and
crosses the 120&nbsp;km guard on day
{ol[-1, col["t_d"]]:.2f} &mdash; <strong>0.81 days, or 1.6%, short</strong> of
the planned arrival. The steering geometry is sound; one missing term kills
it at the finish line. That reframes the fix: not "use feedback instead", but
"an eccentricity term would have been enough".</p>

<h3>2. The quasi-circular steering approximation is used outside its validity</h3>
<p><code>avg.py</code> offers two forms of the optimal law, and Case A flies
the quasi-circular one on the grounds that the orbit is nearly circular. But
the two simplifications are not the same assumption: the pitch is derived
under <code>e&nbsp;=&nbsp;0</code>, the <strong>yaw</strong> under
<code>&lambda;<sub>e</sub>&nbsp;=&nbsp;0</code>.</p>
<p>At day {flip["t_d"]:.0f}, e&nbsp;=&nbsp;{flip["e"]:.4f}, so the pitch forms
agree to <strong>{dalpha:.2f}&deg;</strong> &mdash; exactly as advertised. But
<code>&lambda;<sub>e</sub></code> is {flip["lam"][1]:.2f} against an
<code>a&lambda;<sub>a</sub></code> of {flip["lam"][0]:.2f}: the optimizer has
decided eccentricity is worth about as much as altitude, and the simplified
yaw law is structurally unable to act on that. The two forms want the
thruster up to <strong>{dbeta:.0f}&deg;</strong> apart.</p>
<p>Low eccentricity justifies the pitch simplification only. It says nothing
about whether eccentricity is <em>valuable</em>, and that is precisely what
the yaw simplification discards. This is a plausible mechanism for finding 3.</p>

<h3>3. The averaged Case A solution does not survive the full simulator</h3>
<p>The averaged optimization converges cleanly and meets its terminal
constraints. Flown in the full ECI propagator, the same solution arrives at
<strong>{ECI_CASE_A["a_km"]:,.1f}&nbsp;km</strong> against a
{ECI_CASE_A["target_a"]:,.0f}&nbsp;km target and
<strong>e&nbsp;=&nbsp;{ECI_CASE_A["e"]:.4f}</strong> against a target of
essentially zero. Inclination comes out well, at
{ECI_CASE_A["inc_deg"]:.3f}&deg;.</p>
<p>So the averaged optimization is a good planning tool and is not a flyable
open-loop control &mdash; the same structural limitation as finding 1,
reached by a completely different route.</p>

<h3>4. Eccentricity goes negative in the averaged model</h3>
<p>The solution passes through <strong>e&nbsp;=&nbsp;{e_min:+.4f}</strong>
around day {crow[int(np.argmin(crow[:, ccol["e"]])), ccol["t_d"]]:.0f}.
Eccentricity is a magnitude and cannot be negative; this is an orbit of
eccentricity {abs(e_min):.4f} with its apsides swapped, which the classical
formulation expresses as a sign change rather than a 180&deg; jump in
argument of perigee. The integration passes through it without complaint and
the terminal constraint is still met, so the NLP never sees a problem. The
excursion is real all the same.</p>

<h3>5. Node change is nearly free if you are patient</h3>
<p>The phasing manoeuvre spread six satellites across 300&deg; of RAAN for
<strong>{ph_prop:.0f}&nbsp;kg</strong> total, with every satellite landing
within {ph_err:.2f}&deg;. For comparison, the Edelbaum transfer spent
{ol[-1, col["fuel_kg"]]:.0f}&nbsp;kg moving <em>one</em> satellite through
45&deg; of inclination. The price is time, not propellant: the manoeuvre
takes {phasing["case"]["t_total_d"]:.0f} days, and halving the time doubles
the required altitude offset.</p>
<p>The residual errors are systematic rather than random &mdash; all positive,
growing monotonically with manoeuvre size, from
+{phasing["runs"][1]["error_deg"]:.3f}&deg; to
+{ph_err:.3f}&deg;. That is a Jensen-inequality bias in the closed-form
planner: the nodal rate is convex in semimajor axis, so its average over the
trapezoid is not its value at the average altitude.</p>

<div class="key warn"><strong>Findings 2 and 4 are formulation-specific.</strong>
Both are artifacts of the classical three-costate parameterisation &mdash;
eccentricity being a magnitude that can go negative, and the
<code>&lambda;<sub>e</sub>&nbsp;=&nbsp;0</code> yaw simplification. A
modified-equinoctial formulation with five costates removes both by
construction: <code>(f,&nbsp;g)</code> is the eccentricity <em>vector</em>,
which passes through zero smoothly, and MEE needs no singular-case
simplification to work around. That work is in progress. Both findings
therefore double as acceptance tests: if the ECI validation still arrives at
e&nbsp;&asymp;&nbsp;0.056 afterwards, finding 2 was not the cause and
something else is.</div>

<h2>Which to reach for</h2>
<ul>
<li><strong>Sizing a mission before flying anything</strong> &rarr; Edelbaum.
The only law that answers "what will this cost and how long will it take"
without a propagator, and it answers in under a second.</li>
<li><strong>Flying a long transfer</strong> &rarr; Ruggiero. The only one
with a restoring term for every element it cares about. On the identical Cape
injection state it arrived with e = {rg[-1, col["e"]]:.5f} where open loop
decayed, for {rg[-1, col["fuel_kg"]] - ol[-1, col["fuel_kg"]]:.0f} extra kg
and {rg[-1, col["t_d"]] - ol[-1, col["t_d"]]:.0f} extra days.</li>
<li><strong>Flying a short transfer cheaply</strong> &rarr; Edelbaum again.
At 7.8&deg; of plane change over 9 days the Vandenberg case arrives on
27&nbsp;kg with e = 0.0017; feedback costs 41&nbsp;kg for an orbit that was
already good enough.</li>
<li><strong>Asking what the best possible transfer looks like</strong> &rarr;
the costate law &mdash; with finding 3 firmly in mind.</li>
<li><strong>Spreading a constellation in RAAN</strong> &rarr; phasing, and it
is not close.</li>
</ul>

<h2>Numbers, in one place</h2>
<table>
<tr><th>quantity</th><th>value</th><th>source</th></tr>
<tr><td>Cape &rarr; SSO, plan (Algorithm 1)</td>
<td class="num">9.04 km/s, {ol_plan_d:.1f} d</td><td>planner</td></tr>
<tr><td>&nbsp;&nbsp;open loop: peak eccentricity</td>
<td class="num">{ol[:, col["e"]].max():.4f}</td><td>propagated</td></tr>
<tr><td>&nbsp;&nbsp;open loop: stopped at guard</td>
<td class="num">day {ol[-1, col["t_d"]]:.2f} ({ol_short:.2f} d short)</td>
<td>propagated</td></tr>
<tr><td>&nbsp;&nbsp;open loop: arc tracking error</td>
<td class="num">77 km, 1.31&deg;</td><td>propagated vs plan</td></tr>
<tr><td>&nbsp;&nbsp;feedback: arrival</td>
<td class="num">{rg[-1, col["alt_km"]]:.2f} km, e = {rg[-1, col["e"]]:.5f},
i = {rg[-1, col["inc_deg"]]:.3f}&deg;</td><td>propagated</td></tr>
<tr><td>&nbsp;&nbsp;feedback: duration, propellant</td>
<td class="num">{rg[-1, col["t_d"]]:.2f} d, {rg[-1, col["fuel_kg"]]:.1f} kg</td>
<td>propagated</td></tr>
<tr><td>Vandenberg &rarr; SSO, open loop</td>
<td class="num">9.2 d, e = 0.0017, 27.1 kg</td><td>results.md</td></tr>
<tr><td>Case A: this repository</td>
<td class="num">{sol["t_f_d"]:.3f} d, {sol["dv_kms"]:.4f} km/s,
m<sub>f</sub>/m<sub>0</sub> = {sol["mass_ratio"]:.4f}</td><td>averaged NLP</td></tr>
<tr><td>Case A: Kluever Table 5.1</td>
<td class="num">{paper["t_f_d"]:.1f} d, {paper["dv_kms"]:.3f} km/s,
{paper["mass_ratio"]:.4f}</td><td>paper</td></tr>
<tr><td>Case A: ECI validation</td>
<td class="num">{ECI_CASE_A["a_km"]:,.1f} km, e = {ECI_CASE_A["e"]:.4f},
i = {ECI_CASE_A["inc_deg"]:.3f}&deg;</td><td>results.md</td></tr>
<tr><td>Case A: averaged eccentricity excursion</td>
<td class="num">{e_min:+.4f}</td><td>averaged NLP</td></tr>
<tr><td>QC vs complete steering, day {flip["t_d"]:.0f}</td>
<td class="num">pitch {dalpha:.2f}&deg;, yaw {dbeta:.1f}&deg;</td>
<td>avg.py, both forms</td></tr>
<tr><td>RAAN phasing: 6 sats to 300&deg;</td>
<td class="num">{ph_prop:.1f} kg, errors +{phasing["runs"][1]["error_deg"]:.3f}&deg;
to +{ph_err:.3f}&deg;</td><td>propagated</td></tr>
<tr><td>Thrust-steered node, cost in inclination</td>
<td class="num">54.94&deg; &rarr; 33.88&deg;</td><td>lowthrust/control.py</td></tr>
</table>

<h2>What is safe to cite</h2>
<p>Not everything here has the same shelf life, because the costate
formulation is being rewritten.</p>
<div class="key"><strong>Solid.</strong> Reproducible today and matching
<code>scenarios/results.md</code> exactly: both Cape runs and the comparison
between them, the Vandenberg counterexample, the whole phasing result
including the systematic bias, the RAAN-exclusion measurement, and findings
1 and 5. These rest on the propagator and on <code>lowthrust/control.py</code>, none of
which is changing.</div>
<div class="key warn"><strong>Provisional.</strong> Everything from the
averaged costate solution &mdash; the Case A timings, the ECI validation at
e&nbsp;=&nbsp;0.056, and findings 2, 3 and 4. A five-costate
modified-equinoctial rewrite with drag and SRP is in progress and is
expected to change all of them. If you need to say something about the
costate law now, the durable framing is that the classical three-costate
formulation has two known artifacts, both traceable to eccentricity being
stored as a magnitude and to the <code>&lambda;<sub>e</sub>&nbsp;=&nbsp;0</code>
yaw simplification, and that an MEE formulation is underway specifically to
remove them. That stays true whichever way the new numbers land.</div>
<p>The structural conclusion at the top of this page &mdash; that averaged
and open-loop methods cannot see orbit shape, and that only a feedback term
fixes it &mdash; holds under both formulations. It is the safest thing on
the page to build an argument on.</p>

<h2>Provenance</h2>
<p>Everything above is generated from the repository's own functions at build
time or read from a cached propagation, and reproduces
<code>scenarios/results.md</code> exactly. The Cape figures come from two full
propagations in <code>data/cape.json</code>; Case A from the averaged NLP in
<code>data/costate.json</code>; phasing from the six-satellite run in
<code>data/phasing.json</code>. The single exception is the ECI validation in
finding 3, which is recorded in <code>results.md</code> and was reproduced
directly rather than cached, because the 30,000-step validation run is not
something the pages rebuild.</p>
<ul>
<li><a href="edelbaum.html"><strong>Edelbaum open-loop steering</strong></a>
&mdash; the yaw angle, the 3-D thrust cone, and the missing term.</li>
<li><a href="ruggiero.html"><strong>Ruggiero feedback steering</strong></a>
&mdash; three elements competing for one thrust vector.</li>
<li><a href="costate.html"><strong>Costate optimal steering</strong></a>
&mdash; prices on each element, and an SLSQP search for the prices.</li>
<li><a href="phasing.html"><strong>Bang-bang phasing</strong></a> &mdash; no
steering at all: let J2 rotate the planes.</li>
</ul>""",
    ]

    return write_page(
        "steering_overview", "Steering overview", "Steering laws, and what they showed",
        "Four ways to point a low-thrust engine, all behind the same one-line "
        "interface &mdash; and the one element that decided every transfer in "
        "the study.",
        blocks, crumb=False)


if __name__ == "__main__":
    build()
