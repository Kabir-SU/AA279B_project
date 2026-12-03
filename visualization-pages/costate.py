"""Costate optimal steering: pitch and yaw from minimising a Hamiltonian.

Everything is read from data/costate.json (see export_costate.py), which is
the Kluever Case A solution the repository already records in
scenarios/results.md.
"""

import json
import pathlib

import numpy as np
import plotly.graph_objects as go
from _style import ELECTRIC, FAIL, IMPULSIVE, MUTED, RULE, figure, layout, write_page
from plotly.subplots import make_subplots

DATA = pathlib.Path(__file__).parent / "data" / "costate.json"
# Light to dark as the transfer proceeds, so the sequence reads without a legend.
RAMP = ["#a8c4dd", "#6f9bc4", "#3f74a5", "#1f4e79", "#102d47"]


def fig_angles(snaps):
    """Panel: pitch and yaw over one revolution, at five points in the transfer."""
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
        subplot_titles=("pitch &alpha; &mdash; in plane, from along-track",
                        "yaw &beta; &mdash; out of plane"))
    for j, s in enumerate(snaps):
        p = np.array(s["pts"], dtype=float)
        sc = {c: i for i, c in enumerate(s["cols"])}
        name = f'day {s["t_d"]:.0f} &middot; {s["alt_km"]:,.0f} km &middot; {s["inc_deg"]:.0f}&deg;'
        for row, key in ((1, "alpha_qc"), (2, "beta_qc")):
            fig.add_trace(go.Scatter(
                x=p[:, sc["theta_deg"]], y=p[:, sc[key]], mode="lines", name=name,
                line={"color": RAMP[j], "width": 2.4},
                legendgroup=name, showlegend=(row == 1),
                hovertemplate="&theta; = %{x:.0f}&deg;<br>%{y:.1f}&deg;"
                              f"<extra>{name}</extra>"), row=row, col=1)
    for row in (1, 2):
        fig.add_hline(y=0.0, line={"color": RULE}, row=row, col=1)
    fig.update_layout(**layout(
        "The law rotates from pushing forward to pushing sideways",
        "", "", height=700))
    fig.update_xaxes(title_text="true anomaly &theta;, deg", row=2, col=1,
                     dtick=90, range=[-180, 180])
    fig.update_yaxes(title_text="&alpha;, deg", row=1, col=1)
    fig.update_yaxes(title_text="&beta;, deg", row=2, col=1)
    return fig


def fig_costates(rows, col, nodes):
    """Panel: the three costates along the transfer."""
    t = rows[:, col["t_d"]]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for key, colour, label, second in (
            ("a_lam_a", IMPULSIVE, "a&middot;&lambda;<sub>a</sub> (altitude)", False),
            ("lam_e", FAIL, "&lambda;<sub>e</sub> (eccentricity)", False),
            ("lam_i", ELECTRIC, "&lambda;<sub>i</sub> (inclination)", True)):
        fig.add_trace(go.Scatter(
            x=t, y=rows[:, col[key]], mode="lines", name=label,
            line={"color": colour, "width": 2.6},
            hovertemplate="%{x:.0f} d<br>%{y:.2f}<extra>" + label + "</extra>"),
            secondary_y=second)
    fig.add_hline(y=0.0, line={"color": RULE})
    fig.update_layout(**layout(
        "What each element is worth to the optimizer, over the transfer",
        "mission time, days",
        "a&middot;&lambda;<sub>a</sub> and &lambda;<sub>e</sub>", height=520))
    fig.update_yaxes(title_text="&lambda;<sub>i</sub>", secondary_y=True,
                     showgrid=False)
    return fig


def fig_elements(rows, col, case):
    """Panel: the averaged solution's own element histories."""
    t = rows[:, col["t_d"]]
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05,
        subplot_titles=("semimajor axis", "eccentricity", "inclination", "mass"))
    fig.add_trace(go.Scatter(
        x=t, y=rows[:, col["a_km"]], mode="lines", line={"color": IMPULSIVE, "width": 2.6},
        hovertemplate="%{x:.0f} d<br>%{y:,.0f} km<extra></extra>"), row=1, col=1)
    fig.add_hline(y=case["a_f"], line={"color": MUTED, "dash": "dot"}, row=1, col=1,
                  annotation_text="GEO", annotation_position="bottom right")
    fig.add_trace(go.Scatter(
        x=t, y=rows[:, col["e"]], mode="lines", line={"color": FAIL, "width": 2.6},
        hovertemplate="%{x:.0f} d<br>e = %{y:+.4f}<extra></extra>"), row=2, col=1)
    fig.add_hline(y=0.0, line={"color": RULE}, row=2, col=1)
    fig.add_trace(go.Scatter(
        x=t, y=rows[:, col["inc_deg"]], mode="lines",
        line={"color": ELECTRIC, "width": 2.6},
        hovertemplate="%{x:.0f} d<br>%{y:.2f}&deg;<extra></extra>"), row=3, col=1)
    fig.add_trace(go.Scatter(
        x=t, y=rows[:, col["m_kg"]], mode="lines", line={"color": MUTED, "width": 2.6},
        hovertemplate="%{x:.0f} d<br>%{y:.1f} kg<extra></extra>"), row=4, col=1)
    fig.update_layout(**layout(
        "The averaged solution &mdash; and the eccentricity excursion in the middle of it",
        "", "", height=820, showlegend=False))
    fig.update_xaxes(title_text="mission time, days", row=4, col=1)
    fig.update_yaxes(title_text="km", row=1, col=1)
    fig.update_yaxes(title_text="e", row=2, col=1)
    fig.update_yaxes(title_text="deg", row=3, col=1)
    fig.update_yaxes(title_text="kg", row=4, col=1)
    return fig


def fig_forms(snap):
    """Panel: the quasi-circular steering law against the complete one."""
    p = np.array(snap["pts"], dtype=float)
    sc = {c: i for i, c in enumerate(snap["cols"])}
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.09,
                        subplot_titles=("pitch &alpha;", "yaw &beta;"))
    for cl, (qc, full) in enumerate((("alpha_qc", "alpha_full"),
                                     ("beta_qc", "beta_full")), start=1):
        fig.add_trace(go.Scatter(
            x=p[:, sc["theta_deg"]], y=p[:, sc[qc]], mode="lines",
            name="quasi-circular (flown)", line={"color": IMPULSIVE, "width": 2.6},
            legendgroup="qc", showlegend=(cl == 1),
            hovertemplate="%{x:.0f}&deg;<br>%{y:.2f}&deg;<extra>QC</extra>"),
            row=1, col=cl)
        fig.add_trace(go.Scatter(
            x=p[:, sc["theta_deg"]], y=p[:, sc[full]], mode="lines",
            name="complete eccentric form", line={"color": ELECTRIC, "width": 2.2,
                                                  "dash": "dash"},
            legendgroup="full", showlegend=(cl == 1),
            hovertemplate="%{x:.0f}&deg;<br>%{y:.2f}&deg;<extra>complete</extra>"),
            row=1, col=cl)
    fig.update_layout(**layout(
        f'The two forms of the law, one revolution on day {snap["t_d"]:.0f} '
        f'(e = {snap["e"]:.4f})', "", "", height=420,
        margin={"l": 60, "r": 20, "t": 110, "b": 70}))
    for cl in (1, 2):
        fig.update_xaxes(title_text="true anomaly, deg", row=1, col=cl,
                         dtick=90, range=[-180, 180])
    fig.update_yaxes(title_text="deg", row=1, col=1)
    fig.update_layout(legend={"x": 0.5, "y": -0.3, "xanchor": "center",
                              "orientation": "h"})
    return fig


def build():
    d = json.loads(DATA.read_text())
    col = {c: i for i, c in enumerate(d["cols"])}
    rows = np.array(d["rows"], dtype=float)
    case, sol, snaps = d["case"], d["solution"], d["snapshots"]
    paper = sol["paper"]
    e_min = float(rows[:, col["e"]].min())
    k_emin = int(np.argmin(rows[:, col["e"]]))
    flip = snaps[2]

    # How far apart the two forms of the law actually are at that snapshot.
    # Measured rather than asserted: the pitch agrees, the yaw does not.
    fp = np.array(flip["pts"], dtype=float)
    fc = {c: i for i, c in enumerate(flip["cols"])}
    dalpha = float(np.abs(fp[:, fc["alpha_qc"]] - fp[:, fc["alpha_full"]]).max())
    dbeta = float(np.abs(fp[:, fc["beta_qc"]] - fp[:, fc["beta_full"]]).max())

    blocks = [
        """<h2>The idea</h2>
<p>The first two laws were heuristics: Edelbaum from a closed-form geometry
argument, Ruggiero from a table of per-element best directions blended by a
sensible rule. Neither claims to be optimal. This one does.</p>
<p>Write down the rate of change of each element under thrust &mdash; the Gauss
variational equations &mdash; and attach a price <code>&lambda;</code> to each.
The Hamiltonian is the total value being bought per second:</p>
<p style="text-align:center"><code>H = &lambda;<sub>a</sub>&middot;da/dt +
&lambda;<sub>e</sub>&middot;de/dt + &lambda;<sub>i</sub>&middot;di/dt</code></p>
<p>At every instant, point the thruster wherever minimises <code>H</code>. That
is the whole law, and because the thrust direction enters the Gauss equations
only through sines and cosines of the pitch angle &alpha; and yaw angle &beta;,
the minimisation has a closed-form answer. <code>avg.py</code> writes it as</p>
<p style="text-align:center"><code>H &prop; C&#8321;&nbsp;cos&alpha;&nbsp;cos&beta;
+ C&#8322;&nbsp;sin&alpha;&nbsp;cos&beta; + C&#8323;&nbsp;sin&beta;</code></p>
<p>&mdash; three coefficients built from the costates and the current state, so
the optimal direction is just that vector, normalised. No search at
runtime.</p>
<p>The costates are the interesting part. They are not physical; they are
<em>prices</em>, and they say what the optimizer currently thinks a unit of
each element is worth. A large <code>&lambda;<sub>i</sub></code> means
inclination is the binding constraint and the law will give up altitude to get
it.</p>

<h2>What the steering looks like</h2>
<p>Unlike Edelbaum's slowly-varying &beta;, these angles vary <em>within</em>
every revolution, because the Gauss equations do: thrust is more effective at
some true anomalies than others. So the right way to look at this law is one
revolution at a time.</p>""",

        figure(fig_angles(snaps),
               "Pitch and yaw across one revolution, sampled at five points in the "
               "transfer. Light to dark is early to late. Generated by calling "
               "<code>avg._steering_qc</code> at the solution's own states and costates."),

        f"""<p>The sequence tells the story of the transfer.</p>
<p><strong>Early (lightest trace), the law is almost pure pitch.</strong>
&alpha; stays within a few degrees of zero and &beta; within about ten: the
thruster points essentially along-track, all revolution long, because at
549&nbsp;km the cheapest thing to buy is energy and the way to buy energy is to
push forward.</p>
<p><strong>Late (darkest), it is almost pure yaw.</strong> &beta; swings to
&plusmn;{max(abs(np.array(snaps[-1]["pts"], dtype=float)[:, 2])):.0f}&deg;,
reversing sign once per revolution in exactly the pattern the Edelbaum page
showed in three dimensions &mdash; the same physics, arrived at from a
completely different direction. By day {snaps[-1]["t_d"]:.0f} the orbit is
nearly at GEO radius and the only thing left to buy is the last couple of
degrees of inclination, which is bought out of plane.</p>
<p>The law is not following a rule that says "raise first, then rotate". It
discovers that ordering, revolution by revolution, from the prices.</p>

<div class="key"><strong>The pitch flip on day
{flip["t_d"]:.0f}.</strong> The middle trace does something the others do not:
&alpha; jumps the full &plusmn;180&deg;. That is not a numerical glitch. The
pitch is
<code>atan2(&minus;&lambda;<sub>e</sub>&nbsp;sin&theta;,
&minus;2(a&lambda;<sub>a</sub> + &lambda;<sub>e</sub>&nbsp;cos&theta;))</code>,
and at this point in the transfer <code>a&lambda;<sub>a</sub></code> and
<code>&lambda;<sub>e</sub></code> are close in magnitude
({flip["lam"][0]:.2f} against {flip["lam"][1]:.2f}), so the second argument
changes sign partway round the orbit. Where it does, the optimal thrust
direction reverses: the law spends part of each revolution deliberately
thrusting backwards, trading energy for a better orbit shape. It is the
continuous-thrust analogue of choosing which side of the orbit to burn
on.</div>

<h2>The prices, and how they are found</h2>
<p>In a textbook indirect method the costates are integrated backwards from
the terminal conditions, and getting them right is notoriously the hard part
&mdash; the solution is hypersensitive to the initial guess. This repository
does not do that. <code>optimize.py</code> <em>parameterises</em> them
instead: {case["n_nodes"]} node values of
(<code>a&lambda;<sub>a</sub></code>, <code>&lambda;<sub>e</sub></code>,
<code>&lambda;<sub>i</sub></code>), linearly interpolated, and hands the whole
thing to SLSQP with final time as one more variable.</p>
<p>The interpolation is in <strong>normalised semimajor-axis progress</strong>,
<code>p = (a&nbsp;&minus;&nbsp;a&#8320;)/(a<sub>target</sub>&nbsp;&minus;&nbsp;a&#8320;)</code>,
not in time or node index. That matters: <code>a</code> is monotone over this
transfer, so the interpolation stays monotone and bounded no matter what the
optimizer does to the final time.</p>""",

        figure(fig_costates(rows, col, d["nodes"]),
               "The three prices over the transfer. Inclination is on its own axis "
               "because it ends two orders of magnitude above the other two."),

        f"""<p><code>&lambda;<sub>i</sub></code> climbs from
{rows[0, col["lam_i"]]:.1f} to {rows[-1, col["lam_i"]]:.0f} &mdash; by the end,
inclination is worth vastly more than anything else, which is why the yaw angle
takes over. That is the quantitative version of the picture in the first
figure.</p>
<p>It is worth being straight about what these curves are, though. They are
<strong>not</strong> the smooth adjoint trajectory an indirect method would
produce. They are five optimized control points with straight lines between
them, and they wander &mdash; <code>a&lambda;<sub>a</sub></code> is
non-monotonic and <code>&lambda;<sub>i</sub></code> has a visible kink. SLSQP
found <em>a</em> good solution; nothing here proves it found the global one,
and the costate history should be read as a parameterised control schedule
rather than as prices with physical meaning at every instant.</p>

<h2>What it produces</h2>""",

        figure(fig_elements(rows, col, case),
               "The averaged solution. Semimajor axis climbs monotonically to GEO, "
               "inclination comes off steadily, mass falls linearly while the thruster "
               "is on."),

        f"""<div class="key warn"><strong>The eccentricity goes
negative.</strong> It reaches {e_min:+.4f} around day
{rows[k_emin, col["t_d"]]:.0f} before returning to
{rows[-1, col["e"]]:.4f} at arrival. Eccentricity is a magnitude and cannot be
negative; what this actually represents is an orbit of eccentricity
{abs(e_min):.4f} with the apsides swapped, which the averaged formulation
expresses as a sign change rather than a 180&deg; jump in argument of perigee.
It integrates through it without complaint, and the terminal constraint is met,
so the NLP never sees a problem. It is a real excursion all the same &mdash;
the transfer passes through a measurably eccentric orbit in the middle, and the
averaged model is the only place it looks harmless.</div>

<h2>Two forms of the law</h2>
<p><code>avg.py</code> implements the steering twice.
<code>_steering_complete</code> minimises the Hamiltonian under the full
eccentric Gauss equations. <code>_steering_qc</code> does it under
simplifying assumptions &mdash; <code>e&nbsp;=&nbsp;0</code> for the pitch,
<code>&lambda;<sub>e</sub>&nbsp;=&nbsp;0</code> for the yaw &mdash; and
collapses to the same thing in that limit. This solution flies the
quasi-circular form.</p>""",

        figure(fig_forms(flip),
               f'Both forms evaluated at exactly the same state and costates, day '
               f'{flip["t_d"]:.0f}, where e = {flip["e"]:.4f}. The pitch curves lie on top '
               f'of each other. The yaw curves do not.'),

        f"""<p>That figure is not the one I expected to get, and it is the most
useful thing on this page.</p>
<p><strong>Pitch agrees to {dalpha:.2f}&deg;.</strong> At
e&nbsp;=&nbsp;{flip["e"]:.4f} the <code>e&nbsp;=&nbsp;0</code> assumption
behind the quasi-circular pitch is essentially exact, exactly as advertised.</p>
<p><strong>Yaw disagrees by up to {dbeta:.0f}&deg;.</strong> That is not a
small correction; at some true anomalies the two forms want the thruster
pointed in substantially different places. The reason is in the derivation:
the quasi-circular yaw is derived under
<code>&lambda;<sub>e</sub>&nbsp;=&nbsp;0</code>, not under
<code>e&nbsp;=&nbsp;0</code>. Those are different assumptions, and at this
point in the transfer the second holds while the first badly does not &mdash;
<code>&lambda;<sub>e</sub></code> is {flip["lam"][1]:.2f} against an
<code>a&lambda;<sub>a</sub></code> of {flip["lam"][0]:.2f}. The optimizer has
decided eccentricity is worth about as much as altitude, and the simplified
yaw law is structurally unable to act on that.</p>
<p>So the usual shorthand &mdash; "the orbit is nearly circular, so the
quasi-circular form is fine" &mdash; does not actually follow. Low
eccentricity justifies the pitch simplification only. It says nothing about
whether eccentricity is <em>valuable</em>, and that is what the yaw
simplification throws away. This is a plausible contributor to the ECI
validation below arriving with e&nbsp;=&nbsp;0.056: for a good part of the
transfer, the law being flown is not steering out of plane the way the
Hamiltonian says it should.</p>
<p>None of which makes the simpler form the wrong choice here &mdash; it is
chosen for numerics, not accuracy. The complete form is stiffer, and the
source records the specific failure mode: SLSQP with finite-difference
gradients hits <em>"Singular matrix in LSQ subproblem"</em> on
low-eccentricity transfers. It earns its keep on GTO&nbsp;&rarr;&nbsp;GEO and
other genuinely eccentric cases. But the cost of the substitution is larger
than "negligible at small e", and this figure is what that cost looks
like.</p>

<h2>How good is the answer?</h2>
<p>Case A is a reproduction, so there is something to check against. The
comparison is honest rather than flattering:</p>
<table>
<tr><th>quantity</th><th>this repository</th><th>Kluever Table 5.1</th><th>gap</th></tr>
<tr><td>transfer time</td><td class="num">{sol["t_f_d"]:.2f} d</td>
<td class="num">{paper["t_f_d"]:.1f} d</td>
<td class="num">+{100 * (sol["t_f_d"] / paper["t_f_d"] - 1):.1f}%</td></tr>
<tr><td>&Delta;v</td><td class="num">{sol["dv_kms"]:.3f} km/s</td>
<td class="num">{paper["dv_kms"]:.3f} km/s</td>
<td class="num">+{100 * (sol["dv_kms"] / paper["dv_kms"] - 1):.1f}%</td></tr>
<tr><td>m<sub>f</sub>/m<sub>0</sub></td><td class="num">{sol["mass_ratio"]:.4f}</td>
<td class="num">{paper["mass_ratio"]:.4f}</td>
<td class="num">&minus;{100 * (1 - sol["mass_ratio"] / paper["mass_ratio"]):.1f}%</td></tr>
</table>
<p>Within four percent on every number, and in the conservative direction on every one of them.
The residual is what you would expect from a {case["n_nodes"]}-node control
parameterisation against the paper's, plus a different eclipse model.</p>
<div class="key warn"><strong>The averaged answer does not survive contact
with the full simulator.</strong> <code>scenarios/results.md</code> records the
ECI validation of this exact solution: it arrives at
<strong>42&#8239;206.8&nbsp;km</strong> against a 42&#8239;164&nbsp;km target
and <strong>e&nbsp;=&nbsp;0.0561</strong> against a target of essentially zero.
Inclination comes out well, at 0.072&deg;. So the averaged optimization is a
good <em>planning</em> tool and is not a flyable open-loop control: replaying
these angles in a real propagator leaves a visibly eccentric orbit, for the
same structural reason the Edelbaum page ended badly &mdash; an averaged model
cannot see what thrusting on part of a revolution does to orbit shape.</div>

<h2>Where this one fits</h2>
<p>This is the optimality reference of the four. It answers "what is the best
this vehicle could do", which is the question you want answered before
committing to a design. It is also the most expensive to run (an NLP over
averaged dynamics, about a hundred seconds here), the most fragile, and, by the
validation above, the least ready to fly as-is. In practice the sensible
pairing is this law to size the transfer and a feedback law to fly it.</p>
<p><a href="phasing.html">Next: bang-bang phasing &rsaquo;</a></p>""",
    ]

    return write_page(
        "costate", "Costate steering", "Costate optimal steering",
        "Attach a price to each orbital element, point the thruster wherever "
        "minimises the total, and let an optimizer find the prices. The only "
        "one of the four laws that claims to be optimal &mdash; and the one "
        "that survives the real propagator least well.",
        blocks)


if __name__ == "__main__":
    build()
