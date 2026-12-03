# Report outline

Working structure for the write-up. Joint report: the costate sections are
Kabir's, everything else is Colin's. Target 15–25 pages; the budget below
sums to about 20.

The organising idea: the project answers one question at two levels —
**which architecture**, and then **within it, which steering law**. Sections
4 and 5 develop each branch on its own terms; section 6 is where they meet.

| § | section | pages | owner |
|---|---|---|---|
| 1 | Problem and approach | 1.5 | Colin |
| 2 | Models and common interfaces | 2 | Colin |
| 3 | Validation against published cases | 2 | split |
| 4 | Impulsive branch | 3 | Colin |
| 5 | Electric branch: steering laws | 6 | split |
| 6 | The comparison | 3 | Colin |
| 7 | Findings | 2 | Colin |
| 8 | Limitations and further work | 1 | split |

---

## 1. Problem and approach (1.5 p)

Deploy a GPS-like Walker 24/6/1 shell from a shared 300 km parking orbit.
Two candidate architectures — chemical impulsive and low-thrust electric —
compared at **equal delivered payload**, not equal wet mass.

State the question in the form the study answers it: *what does each
architecture cost to put a satellite on station by a given deadline?* Flag
the two rules that make the comparison honest, both of which were learned
the hard way and are recorded in `branch_comparison.py`:

1. Delivered payload is held fixed. Burnout mass is not payload — tanks,
   engine and power system arrive too.
2. Each branch pays for speed in its own currency. This is the key
   asymmetry and it should be stated here, not saved for §6.

Do **not** give the crossover number here; §6 earns it.

## 2. Models and common interfaces (2 p)

- Seven-state propagator: position, velocity, mass. J2, drag, cylindrical
  eclipse. Mass in the state means propellant is genuinely spent and thrust
  cuts at dry mass.
- Propulsion models: chemical at Isp 320 s with inert fraction 0.12;
  electric at Isp 3000–3300 s, η 0.65, with the specific-mass power chain.
- **The steering contract.** Every law is a closure
  `command(t, state) -> (throttle, direction)`. Worth its own short
  subsection, because it is what makes §5 a controlled comparison rather
  than four anecdotes: two laws can be flown from an identical injection
  state with nothing else changed.

Keep this section plumbing-only. Resist putting results here.

## 3. Validation against published cases (2 p)

Place before any result. The argument is that the tools are trustworthy
*before* anything is claimed with them.

- **3.1 Apa test case 1** (Colin, ~1 p) — validates `lowthrust/planner.py`
  (`algorithm_1`/`algorithm_2`). Re-walks the paper's published optimal
  visiting sequence; the combinatorial half is skipped deliberately because
  Table 6 publishes the sequence.
- **3.2 Kluever Case A** (Kabir, ~1 p) — validates the averaged optimizer.
  Current classical-formulation numbers: 204.638 d, Δv 5.8946 km/s,
  m_f/m_0 0.8335, against the paper's 199.0 / 5.675 / 0.8392 — within 4%
  and conservative on every one. Kabir should re-run under MEE and quote
  whichever formulation the report ships.

**Both subsections must say what agreement does and does not prove.** The
`apa_reproduction` docstring has the right wording: both sides are the same
averaged, quasi-circular model, so agreement shows the code matches the
paper, not that the model matches reality. This sentence sets up §7 and is
the single most important line in the section.

Also cite here: the repository's own low-thrust run reaches **e = 0.15**,
three times outside Apa's Assumption 1 of e ≤ 0.05. That is validation
finding out a modelling limit, and it is the first appearance of §7's
theme.

## 4. Impulsive branch (3 p)

- Planner and the deployment architecture (`impulsive/planner.py`,
  `transfers.py`, `burns.py`, `impulsive/deployment.py`).
- The Pareto front over deadlines from `impulsive_pareto` — the table is
  already in `results.md`.
- **The mechanism:** chemical buys a tighter deadline with Δv. 6.352 km/s
  at 20 days against 4.004 at 240, because a tight deadline means departing
  without waiting for the relative node to line up and paying the full
  plane change. Note the asymptote near 4.00 km/s and the single-stage
  ceiling of 7009 m/s at Isp 320, which is what makes the 1-day column
  return negative payload.
- Worked case: `gps_impulsive` full Hohmann, 5139.5 m/s, 402.8 kg per
  satellite, constellation complete at 4.97 days.

Figures: Pareto front; one deployment trajectory or ground-track set.

## 5. Electric branch: steering laws (6 p)

Four laws, organised by **the job each one does**, not by chronology:
Edelbaum plans, Ruggiero flies, the costate law bounds the optimum, phasing
buys the node.

### Subsection template — use this for all four

So the section reads as one argument rather than four write-ups, and so the
seam with Kabir's subsection is invisible, each of 5.1–5.4 covers, in order:

1. **What it controls** — which elements it closes on, which it ignores.
2. **How it steers** — the law itself, in two or three equations.
3. **What it cost** — the flown numbers from a real propagation.
4. **When it is the right tool** — and when it is not.

Open the section with the coverage matrix (which law closes on which
element) so the reader has the map before the detail. `steering_overview.html`
has it.

- **5.1 Edelbaum open loop** (Colin, 1.5 p). One yaw angle β buys altitude
  and plane change together; the normal component reverses each half
  revolution, on the *planned* node, or the plane change cancels. Flown
  result: tracks a 4,129 km climb-and-return arc to within 77 km and 1.31°,
  then misses by 0.81 d (1.6%) when perigee reaches the guard on the
  descent. Contrast Vandenberg: 7.8° over 9.2 d arrives on 27 kg at
  e = 0.0017. The contrast between the two sites is the finding.
- **5.2 Ruggiero feedback** (Colin, 1.5 p). Per-element optimal directions
  blended by time-to-go — and say why not by relative error, since the
  target eccentricity is zero. Arrives at 596.61 km, e = 9.2e-4, i = 97.793°
  on 168.4 kg. Mention the eccentricity penalty and the throttle taper; the
  taper has a measured justification (a 10-day segment went from 7 s to
  over 16 min without it) and that kind of number is worth keeping.
- **5.3 Costate optimal** (Kabir, 1.5 p). Hamiltonian minimisation giving
  pitch and yaw in closed form; costates parameterised at nodes and found
  by SLSQP rather than integrated. Written against whichever formulation
  ships. Must state what the law closes on and what it leaves free (RAAN
  and argument of perigee drift).
- **5.4 Bang-bang phasing** (Colin, 1.5 p). The law with no steering in it:
  thrust is ±along-track and the control is *when*. Differential J2 nodal
  regression, closed form, no optimizer. Six satellites to 300° of spread
  for 152.5 kg, errors +0.249° to +1.374°. **Say explicitly that this is
  low-thrust electric** (0.80 N, 20 kW, Isp 3300 s, burns of 1.9–13.4 days)
  — "bang-bang" refers to the throttle saturating, not to impulsive burns,
  and it reads as impulsive if unqualified.

Close 5.x with why RAAN is deliberately excluded from 5.2 and 5.3: it is
cheaper to buy with launch timing or with 5.4, and the measurement that
settled it is a 60° switch offset dropping achieved inclination from 54.94°
to 33.88°.

Figures: coverage matrix; Edelbaum yaw/arc; Ruggiero element histories;
costate steering angles; phasing trapezoids and RAAN spread.

## 6. The comparison (3 p)

The payoff section.

- The sizing model: for the electric branch the vehicle closes in one step,
  and the denominator going non-positive is a **hard deadline floor** —
  below it no vehicle of any size closes, because the power plant needed to
  hit the date outweighs everything it could carry. Give the closed form;
  it is short and it is the whole argument.
- The crossover table at 400 kg delivered (from `results.md`): infeasible
  at 20/30/40 d, impulsive wins at 60 d (2,110 vs 4,890 kg), electric wins
  from 90 d (1,356 vs 2,087 kg), and by 240 d it is 713 vs 2,076 kg —
  **2.91×**.
- The point worth making explicitly: electric spends roughly **twice** the
  Δv (8.42 against 4.00 km/s) and still wins on mass by nearly 3×, purely
  on specific impulse. Δv is the wrong currency for this comparison, and
  saying so is a result.
- Sensitivity: the headline depends on one unsourced constant, the power
  chain specific mass. Across the realistic 10–30 kg/kW band the crossover
  *date* moves but the floor does not. `crossover.html` is built precisely
  to make that dependence visible, so cite it rather than hiding the
  assumption.

Figures: crossover curves with the specific-mass family; the table.

## 7. Findings (2 p)

Lead with the structural conclusion, because it is the one that generalises
and it holds under both costate formulations:

> Three of the four steering laws are open loop, and the two that fail do
> so for the same reason: **an averaged or planned model cannot see what
> thrusting on part of a revolution does to the shape of the orbit.**
> Partial-revolution thrust raises apogee and perigee unequally; after a
> thousand revolutions the orbit is no longer round. Only the feedback law
> has a restoring term, and the phasing law sidesteps the problem by never
> leaving the along-track direction.

Three independent lines of evidence, which is what makes it a finding
rather than an anecdote:

1. Edelbaum grows e to 0.102 and walks perigee into the guard, 1.6% short
   of arrival.
2. The Case A averaged solution plans for e ≈ 0 and validates in full ECI
   at **e = 0.0561**.
3. The Apa reproduction reaches **e = 0.15**, three times outside the
   source paper's own stated validity assumption.

Then the secondary findings, with their status marked:

- Node change is nearly free if you are patient — 152.5 kg for 300° of
  spread against 130 kg to move one satellite 45° in inclination. The
  phasing planner's residual bias is systematic (Jensen effect), not noise.
- *(Formulation-dependent, flag as such)* the quasi-circular yaw law
  diverging from the complete one by 52° at λ_e ≈ a·λ_a, and the averaged
  eccentricity passing through −0.0816. Both are artifacts of the classical
  three-costate parameterisation and should vanish under MEE.

## 8. Limitations and further work (1 p)

- MEE rewrite in progress: five costates, drag and SRP (Kabir).
- What is not modelled: third-body, SRP in the current runs, higher-order
  gravity, collision avoidance during deployment, launch dispersion.
- The specific-mass constant is unsourced and the headline depends on it.
- Only one satellite in the Walker shell carries flight data through the
  phase stage; the other 23 slots are exact geometry, not flown.

---

## Writing notes

**The seam.** §3.2, §5.3 and the MEE half of §8 are Kabir's; everything
else is Colin's. The risk in a split report is that §5 reads as two
documents — the subsection template above exists to prevent that. Agree the
notation for the Gauss variational equations once, before either of you
writes §5, since all four laws are derived from them and three different
conventions would be worse than any one of them.

**Validation is not a mission result.** Case A and the Apa case prove the
code works; they are not findings about constellation deployment. Keeping
that distinction sharp in §3 means the in-progress MEE rewrite cannot
undermine the report's actual argument, which rests on §4, §5.1/5.2/5.4 and
§6.

**Provenance.** Every number above is reproducible from this repository and
matches `scenarios/results.md`. The interactive figures under
`visualization-pages/` are generated from the same functions, so a report
figure and an HTML figure cannot disagree. `steering_overview.html` carries
the §5 and §7 material with a numbers table and a solid-versus-provisional
citation split.
