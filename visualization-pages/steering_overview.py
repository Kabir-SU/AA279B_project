"""The steering overview: the shared contract, and which law to reach for.

Numbers in the comparison table are read from the same cached runs the four
detail pages draw, so this page cannot quote a figure none of them show.
"""

import json
import pathlib

import numpy as np
import plotly.graph_objects as go
from _style import figure, layout, write_page

DATA = pathlib.Path(__file__).parent / "data"

LAWS = ["Edelbaum<br>open loop", "Ruggiero<br>feedback",
        "Costate<br>optimal", "Bang-bang<br>phasing"]
ELEMENTS = ["semimajor axis", "eccentricity", "inclination", "RAAN"]
# 2 = controlled, 1 = incidental or planned only, 0 = not addressed.
COVERAGE = [
    [2, 0, 2, 1],   # Edelbaum: a and i by design, RAAN predicted not controlled
    [2, 2, 2, 0],   # Ruggiero: a, e, i closed; RAAN deliberately excluded
    [2, 2, 2, 0],   # Costate: a, e, i constrained at t_f; RAAN drifts free
    [1, 0, 0, 2],   # Phasing: RAAN is the product, a is the means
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
    ph_err = max(abs(r["error_deg"]) for r in phasing["runs"])
    ph_prop = sum(r["prop_kg"] for r in phasing["runs"])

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
as a harmless placeholder direction whenever the throttle is zero.</p>
<p>That uniformity is the point. Because a law is just a closure, a scenario
<em>selects</em> one instead of embedding one, and two laws can be compared on
an identical injection state &mdash; which is exactly what the Cape transfer
does on two of the pages below.</p>
<p><code>control.py</code> is explicit that this is an execution layer, not a
planning result: turning a plan into ECI thrust is its business, and the
planners upstream do not know how it is done.</p>""",

        figure(fig_coverage(),
               "Dark means the law drives that element to a target and will spend thrust "
               "to hold it. Pale means the element is predicted, returned to its starting "
               "value, or otherwise handled without being closed on. White means the law "
               "does not address it at all."),

        f"""<p>The gap in that chart is the whole architecture. No single law
covers all four elements, and the two that could have &mdash; Ruggiero and the
costate law &mdash; <em>deliberately</em> leave RAAN out. The repository buys
the node two other ways: with launch timing, by rotating the injection
longitude so the entire transfer rotates with it, and with the J2 phasing
manoeuvre on the fourth page. The measurement that settled it is recorded in
<code>control.py</code>: steering the node with thrust, by offsetting the
inclination switch 60&deg;, dropped achieved inclination from 54.94&deg; to
33.88&deg;.</p>

<h2>The four</h2>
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

<h2>Which one to reach for</h2>
<ul>
<li><strong>Sizing a mission before flying anything</strong> &rarr; Edelbaum.
It is the only law that answers "what will this cost and how long will it
take" without a propagator, and it answers in under a second. The Cape
transfer's 9.04&nbsp;km/s and 49.9-day estimate came from it, and both were
roughly right even though the open-loop flight failed.</li>
<li><strong>Actually flying a long transfer</strong> &rarr; Ruggiero. It is
the only one of the four with a restoring term for every element it cares
about. On the identical Cape injection state, open loop grew eccentricity to
{ol[:, col["e"]].max():.3f} and hit the decay guard; feedback arrived with
{rg[-1, col["e"]]:.5f}, at a cost of {rg[-1, col["fuel_kg"]] - ol[-1, col["fuel_kg"]]:.0f}
extra kg and {rg[-1, col["t_d"]] - ol[-1, col["t_d"]]:.0f} extra days.</li>
<li><strong>Flying a short transfer cheaply</strong> &rarr; Edelbaum again.
With only 7.8&deg; of plane change over 9 days, the Vandenberg case arrives on
27&nbsp;kg with e&nbsp;=&nbsp;0.0017. Feedback also works there and costs
41&nbsp;kg for an orbit that was already good enough.</li>
<li><strong>Asking what the best possible transfer looks like</strong> &rarr;
the costate law. It is the only one that claims optimality. It is also the
slowest to run and, as its page shows, the least ready to fly as-is &mdash;
the averaged answer validates in the full simulator at e&nbsp;=&nbsp;0.056.</li>
<li><strong>Spreading a constellation in RAAN</strong> &rarr; phasing, and it
is not close. {ph_prop:.0f}&nbsp;kg moved six satellites across 300&deg; of
node. Thrusting the node directly would cost more than the transfers
did.</li>
</ul>

<div class="key"><strong>The recurring lesson.</strong> Three of these four
laws are open loop, and two of the three get into trouble for the same
structural reason: an averaged or planned model cannot see what thrusting on
part of a revolution does to the <em>shape</em> of the orbit. Edelbaum's
eccentricity grows until perigee hits the atmosphere; the costate solution
validates at e&nbsp;=&nbsp;0.056 in ECI having planned for zero. Only the
feedback law has a term that pushes back, and the phasing law sidesteps the
problem entirely by never leaving the along-track direction.</div>

<p>Each page below opens with the mechanism &mdash; what the law does to an
orbit, built from the repository's own functions &mdash; and then shows what
it did in a real propagation.</p>
<ul>
<li><a href="edelbaum.html"><strong>Edelbaum open-loop steering</strong></a>
&mdash; one yaw angle, a reversal every half revolution, and a 3-D look at
the thrust cone that makes plane change accumulate.</li>
<li><a href="ruggiero.html"><strong>Ruggiero feedback steering</strong></a>
&mdash; three elements competing for one thrust vector, resolved by weighting
each by how long it would take to fix.</li>
<li><a href="costate.html"><strong>Costate optimal steering</strong></a>
&mdash; prices on each element, a Hamiltonian minimised in closed form, and
an SLSQP search for the prices.</li>
<li><a href="phasing.html"><strong>Bang-bang phasing</strong></a> &mdash; no
steering at all: let J2 rotate the planes and just pay for the altitude
change.</li>
</ul>""",
    ]

    return write_page(
        "steering_overview", "Steering overview", "Steering laws",
        "Four ways to point a low-thrust engine, all behind the same "
        "one-line interface. What each one does to an orbit, what it closes "
        "on, and which to reach for.",
        blocks, crumb=False)


if __name__ == "__main__":
    build()
