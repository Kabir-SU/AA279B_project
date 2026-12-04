# Using the papers for low-thrust constellation deployment

This assessment treats “constellation development” as deploying or reconfiguring satellites from injection orbits into a prescribed constellation. Choosing the constellation geometry itself could become an outer design problem, but is a larger scope. The recommendations below are a proposed synthesis, not a method already demonstrated by all seven papers.

## Main recommendation

Build a hierarchical optimizer: choose drift orbits, deployment times, and satellite-to-slot assignments in an outer problem; generate and refine continuous low-thrust transfers in an inner problem. Validate the resulting trajectories with the existing Cartesian J2 + drag + thrust simulator.

The central research opportunity is **jointly controlling differential nodal drift and along-track phasing during finite-thrust deployment**. Reaching an orbit is insufficient: each spacecraft must occupy its assigned slot at the required epoch. This matters especially for a circular Walker constellation, where argument of periapsis is undefined and cannot serve as an independent terminal requirement.

## What each paper contributes

| Paper | Useful contribution | Application here | Important limit |
|---|---|---|---|
| [Apa, Hudson, Romano (2026), drift orbit optimization](../papers/apa-drift-optimization.pdf), §§3–5 | Thrust–drift–thrust strategy; optimize drift altitude and inclination; account for secular J2, drag, eclipse availability, and mass depletion; tabulate time- and mass-dependent transfer costs | Primary architecture for spreading satellites between orbital planes, and for inexpensive evaluation of deployment alternatives | Nearly circular orbits, e ≤ 0.05. Main optimization neglects phasing cost; §6.5.2 estimates its impact afterward. Multi-client servicing is sequential; independent satellite deployment requires a different assignment/scheduling problem. |
| [Ruggiero et al. (2011), efficient orbital element correction](../papers/pergola-correction.pdf), §§II–III | Gauss-equation steering laws for individual and combined element changes; efficiency thresholds introduce coasts | First feedback baseline, checks on thrust direction, and transfer initial guesses | Two-body + thrust model. Explicitly omits true-anomaly targeting. Instantaneously optimal element correction does not establish a globally optimal coupled transfer. |
| [Varga and Sánchez Pérez, equinoctial Q-law](../papers/varga-many-rev-low-thrust.pdf), §§2–4 | Nonsingular treatment near circular/equatorial orbits; feedback guidance with J2 and eclipse effects; NSGA-II tuning for time/propellant tradeoffs | General orbit-acquisition controller and source of initial trajectories | Q targets five orbit variables and leaves final anomaly free. A separate or extended phasing formulation is needed. The feedback result is a heuristic, not proof of global optimality. Standard prograde equinoctial elements still have a retrograde singularity. |
| [Leomanni et al. (2021), direct approach](../papers/leomanni-direct-approach.pdf), §§II–V | Regularized ideal-element dynamics; Lyapunov initial guess; direct collocation with eclipse constraints and time/fuel tradeoff | Strong reference for refining deployment transfers with mass dynamics and explicit endpoint constraints | More implementation work than feedback guidance. Demonstrations use GPOPS-II. Equation (27) permits fixed terminal longitude and time, but constellation slots must be propagated to that time rather than treated as static targets. |
| [Tracy and Manchester (2021), KS transformation](../papers/ks_low_thrust.pdf), trajectory optimization and numerical experiments | Regularized dynamics with favorable linearization; ALTRO optimization; demonstrated GTO–GEO convergence from zero-thrust initial controls | Alternative state representation to benchmark if long, eccentric transfers make refinement expensive | Demonstrations use a quadratic control/orbit-error objective, not the full deployment fuel objective. Add mass, physical-time endpoint constraints, slot targeting, and mission constraints. Reported convergence is scenario-specific. |
| [Kim (2005), dissertation](../papers/kim-low-thrust-optimization.pdf), abstract and symmetry/homotopy development | Cascaded global/local solution strategy, continuation, and symmetry reuse across related optimal-control problems | Reuse solved transfers across nearby slots, inclinations, epochs, thrust levels, and deployment deadlines | Earth J2 preserves axial rotational symmetry, but Sun-dependent eclipse conditions break arbitrary RAAN reuse at a fixed epoch. Reused solutions need validation and often refinement. |
| [Kluever, Edelbaum's method with Earth-shadow eclipses](../papers/kluever-edelbaum-method.pdf); and "Low-Thrust Trajectory Optimization Using Orbital Averaging and Control Parameterization", in Conway (ed.), *Spacecraft Trajectory Optimization*, Ch. 5 | Edelbaum powered arcs with eclipse-reduced duty cycle; orbital averaging with costate/control parameterization; the quasi-circular steering laws (Eqs. 5.24, 5.30) | The basis of `avg.py` and `optimize.py`, and cited by `lowthrust.planner.algorithm_1` for its powered arcs. Its Case A is the one published low-thrust result this repo reproduces (`leo_to_geo_case_a`, 204.6 d / 0.8335 against 199.0 d / 0.8392) | Quasi-circular steering does not control eccentricity — Kluever himself notes the Edelbaum solution "does not accurately predict the eccentricity history", which is exactly what the ECI validation shows (e = 0.056 against a planned 0.0001). Scalar `e` is also singular at zero, where circular-to-circular transfers live. |
| [Sumanth R M, eclipse time for LEO small satellites](../papers/sumanth-eclipse.pdf), Eqs. (5), (7), (10)–(13) | Closed-form orbit-averaged sunlit fraction for a circular orbit under a cylindrical shadow | `lowthrust.planner.make_w_ecl`, which supplies the duty-cycle factor to the Edelbaum arcs in `algorithm_1`; the same cylindrical assumption appears in `sun.in_earth_shadow` | Averages availability over a revolution: it does not locate instantaneous eclipse entry/exit and does not model penumbra. Orbit-averaging a duty cycle is what biases the closed-form trapezoid in `lowthrust/phasing.py`. |
| [Morante et al. (2021), survey](../papers/morante-survew-on-low-thrust.pdf), §§2–7, 9 | Framework covering continuous/discrete decisions, direct/indirect methods, feedback, averaging, and hybrid optimal control | Justify separating constellation architecture from continuous trajectory optimization; guide later method comparisons | Background and taxonomy, not a ready deployment algorithm. |

## Why drift orbits connect these papers

For first-order secular J2 dynamics,

$
n=\sqrt{\mu/a^3},\quad p=a(1-e^2),\qquad
\dot\Omega=-\frac32 J_2 n\left(\frac{R_E}{p}\right)^2\cos i.
$

Changing altitude or inclination changes nodal precession. A spacecraft can enter a drift orbit and accumulate a relative RAAN change against a moving target plane. The relevant prediction is

$
\Delta\Omega(t_f)=\Delta\Omega(t_0)+
\int_{t_0}^{t_f}(\dot\Omega_s-\dot\Omega_{\mathrm{target}})\,dt.
$

Include both powered arcs in this integral. Precession does not stop while thrusting, and the target plane also precesses.

Altitude changes simultaneously change mean motion. For nearby circular orbits, the leading Keplerian contribution to relative along-track phase rate is

$
\Delta\dot\theta\simeq\Delta n\simeq-\frac32 n\frac{\Delta a}{a}.
$

Thus the same drift-altitude choice affects both plane separation and slot spacing. J2 corrections and changing inclination must be included in the actual mean-angle propagation. Treat these equations as planning approximations, then validate with the Cartesian model. Large plane separations may demand long drift durations; near polar inclination, altitude-driven nodal drift is weak because of the cosine factor. Feasibility depends on the actual launch geometry, thrust, and deadline.

For circular inclined orbits use a consistent mean argument of latitude or nonsingular longitude for phasing, together with the plane orientation. Do not independently constrain argument of periapsis and mean anomaly at zero eccentricity. Define whether terminal targets are mean or osculating elements; short-period J2 oscillations otherwise create misleading endpoint errors.

## Proposed optimization

Start with a prescribed Walker target and known injection states. Let the outer variables include satellite-to-slot assignment, drift semi-major axis and inclination, coast duration, departure time, and arrival time. Initially keep inclination fixed if the launch and final planes permit useful altitude-driven drift; add inclination as a design variable when needed.

For each candidate, solve or approximate an inner transfer with thrust magnitude/direction as controls. In the existing km–s–kg convention, with thrust force T in newtons,

$
\dot r=v,\qquad
\dot v=a_{2b}+a_{J2}+a_D+10^{-3}\frac{T}{m},\qquad
\dot m=-\frac{\|T\|}{I_{sp}g_0}.
$

Enforce thrust limits, available propellant, safe perigee, allowed transfer duration, and target orbit plus slot tolerances at arrival. Add eclipse restrictions if the power system requires them. A later joint validation must assess separation between deploying spacecraft; independent single-satellite feasibility does not establish constellation-wide feasibility.

Use total propellant versus time until the last satellite is operational as the initial tradeoff. For example,

$
J=w_m\frac{\sum_s(m_{s,0}-m_{s,f})}{m_{\mathrm{ref}}}
+w_t\frac{\max_s(t_{s,f}-t_0)}{t_{\mathrm{ref}}}.
$

Normalization makes the weights interpretable. Alternatively minimize propellant for a sequence of deployment deadlines. If operational coverage during deployment is important, add a coverage-time objective later; terminal geometry alone does not measure that benefit.

Adapt Apa's transfer tables into costs from injection states to moving constellation slots. Store dependence on departure epoch, mass, deadline, and relative phase as needed. Do not discard phase merely to keep the tables small. Interpolation can misrepresent feasibility boundaries, so re-solve selected candidates with the underlying transfer model.

## Suggested implementation sequence

1. **Establish one-satellite baselines.** Implement Ruggiero-style steering for a small circular orbit raise and a plane change; verify steering signs, units, and propellant accounting. Existing `Satellite.thrust_command(t, state)` already offers an integration point. A feedback controller can convert the Cartesian state to its chosen elements and rotate local radial/transverse/normal thrust into ECI.
2. **Build a two-satellite drift/phasing case.** Start from nearby injection states, target one final altitude/inclination and specified relative RAAN/along-track phase, and optimize drift altitude plus maneuver timing. Use averaged dynamics for the search and Cartesian propagation for acceptance.
3. **Refine continuous controls.** Use the direct-collocation architecture in Leomanni, initialized by feedback or the drift plan. Begin with two-body dynamics, then continue into J2, drag, and eclipse constraints. Compare against the unrefined plan at identical endpoint tolerances.
4. **Expand to a small Walker deployment.** Introduce assignment and shared deployment deadlines. Cache transfer evaluations and reuse nearby solutions. Use symmetry only under the assumptions that preserve it.
5. **Benchmark KS if needed.** Compare equal endpoint accuracy, physical constraints, propellant objective, and runtime. The published eccentric GTO result does not establish that KS is preferable for near-circular LEO deployment.

Report fuel per satellite and total fuel, last arrival time, final plane and phase errors, failures to converge, and runtime. Validate with a tighter integration and finer control discretization, then perturb injection state and thrust execution. A controller that uses less fuel but misses its assigned slot is not an improved deployment solution.

## Findings in the current repository

- `sim.py` and `dynamics.py` already support finite thrust, mass depletion, dry-mass cutoff, J2, and drag. ~~README's deferred low-thrust statement is outdated.~~ **Resolved:** the README now lists both planners and no longer defers low-thrust actuation.
- ~~`lowthrust/planner.py:12` uses `OMEGA_EARTH` in the secular J2 coefficient.~~ **Resolved:** `lowthrust.planner.algorithm_1` step 21 uses `np.sqrt(mu / a[j] ** 3)`. Earth's spin now appears only in the atmosphere-relative velocity, as it should. The argument-of-latitude rate used for slot targeting carries the Keplerian `n` term via `astro.latitude_rate`.
- `plan.md` describes selecting element offsets to obtain desired relative rates. This is a useful reduced planning problem, but finite burn durations, mass depletion, coupled RAAN/phase evolution, and moving terminal slots must be included before it represents low-thrust deployment.
- ~~The inspected model has no Sun/eclipse availability calculation.~~ **Resolved:** `sun.py` carries a Vallado Alg. 29 ephemeris and a cylindrical shadow test, used by the controller, both planners and the eclipse-gated averaged model. ~~`Thruster.min_thrust` is stored but `force()` currently scales continuously from zero to maximum.~~ **Resolved:** `Thruster.force()` now applies `min_thrust` as a deadband. Discrete throttle levels would still need explicit implementation.

This section was an assessment only; the items marked **Resolved** were fixed in the later audit pass.

## Focused research question

**For deployment from a common launch into a prescribed LEO constellation, how much propellant can be saved at a fixed deployment deadline by jointly optimizing J2 drift and along-track phasing, relative to separate orbit acquisition and phasing?**

Compare sequential acquisition/phasing, a coupled drift plan, and a collocation-refined coupled plan. Keep injection conditions, available thrust, perturbations, terminal tolerances, and deadline identical. This combines the supplied papers into a testable contribution without claiming novelty from the literature review alone.

### Why only the sequential arm was built

The coupled and collocation-refined arms are **not explored**, and the reason
is a sensitivity result rather than a lack of time.

Comparing the two thrust directions at *equal propellant* — the fair
comparison, since that is what a coupled plan would be reallocating — an
along-track impulse moves semimajor axis by `da = 2a·dv/v`, and through it
eccentricity and along-track phase; a normal impulse moves inclination by
`di = dv/v` and the node by `dOm = dv/(v·sin i)`. Per 1 m/s:

| | along-track | normal |
|---|---|---|
| GPS, a = 26578 km, over 40 d | phase **−22.35°**, RAAN 0.0028° | incl 0.0148°, RAAN 0.0186° |
| LEO, a = 6878 km, over 140 d | phase **−302.28°**, RAAN 0.5649° | incl 0.0075°, RAAN 0.1244° |

Phase responds **1200x** (GPS) to **2429x** (LEO) more strongly per m/s than
the node does. The elements therefore separate cleanly into a cheap, highly
sensitive group (phase, `a`, `e`, all driven along-track) and an expensive,
weakly sensitive one (`Omega`, `i`, driven normal), with almost no
interaction between them.

That bounds what coupling could win. Measured on the GPS satellite the budget
is 168.4 kg for the transfer, 56.9 kg for the RAAN stage and **0.18 kg** for
the slot-phase stage — so a coupled plan that absorbed phasing *entirely for
free* would save **0.08%** of the total. Collocation buys the same bounded
prize for Leomanni-scale machinery.

Stated as a result: the sequential architecture is near-optimal here not by
assumption but because the Gauss sensitivities make the two corrections
nearly independent.

Two obvious objections do not survive checking.

**A tighter deadline does not create the competition.** Electric is
infeasible below about 50 days on power-system mass alone, and at the
shortest feasible deadline (60 d) a 10-day phasing stage is 17% of the
schedule, falling to 4% at 240 d. The regime where electric is flyable but
cannot absorb a phasing stage is empty: the same floor that rules out short
deadlines already excludes it. Choosing electric propulsion has committed
the mission to months before phasing is considered.

**A larger plane change does not either.** It raises the normal-direction
cost, which widens the asymmetry rather than making the two groups compete.

Coupling would matter where the along-track knob is unavailable: a repeat
ground track, altitude box or frozen orbit that pins `a` and so removes the
cheap phase correction. It would also matter where the satellites' drift
stages have to be deconflicted against one another — Apa notes that
independent single-satellite feasibility does not establish
constellation-wide feasibility, and nothing here checks separation between
deploying spacecraft.

Reading priority: Apa for architecture and assumptions; Ruggiero for the first controller; Varga for nonsingular feedback; Leomanni for refinement; Kim for solution reuse; KS as a representation benchmark; the survey throughout for context.

Source scope: the original seven PDFs were reviewed through extracted text (the Kluever and Sumanth rows above were added later, from the citations already carried in `lowthrust/planner.py`, `avg.py` and `leo_to_geo_case_a.py` rather than from a fresh read), with emphasis on formulations and assumptions. One page of the Apa PDF did not extract; its principal assumptions, formulation, and conclusions were readable. Selected primary online copies were also checked: [Apa publisher version](https://link.springer.com/article/10.1007/s40295-026-00580-4), [Leomanni author copy](https://www.giannibi.net/research/papers/jsr21.pdf), [KS author copy](https://rexlab.ri.cmu.edu/papers/ks_low_thrust.pdf), and [KS accompanying implementation](https://github.com/RoboticExplorationLab/KSLowThrust).

---

## Next branch: work items

Written 2026-12-01, at the close of the `const-deployment` audit, for whoever
opens the low-thrust branch. One line each, ordered by what blocks what.
Evidence for every claim is cited inline; nothing here is speculative.

### 1. Low-thrust steering — the blocker

1. ~~Replace the open-loop beta interpolation with Gauss-variational feedback.~~ **Done.** `lowthrust.control.ruggiero_feedback`, selected by `gps_deployment --control {open-loop,ruggiero}`. Converges a, e and i by day 60 (20198 km, e = 1e-4, i = 54.94 deg) for 134 kg against the open-loop law's 124 kg over 48.7 days.
2. ~~Bring eccentricity into the controlled set: runs end at e = 0.12-0.15 against Apa's Assumption 1 of e <= 0.05.~~ **Done** by item 1: `ruggiero_feedback` reaches e = 1e-4, and the SSO scenarios now use it where it is needed.

   `cape_canaveral_sso` was the clearest failure: 46 degrees of plane change
   over 50 days, e growing to 0.10 and perigee hitting the 120 km guard on
   day 49 without ever arriving. Under feedback it reaches **596.6 km,
   e = 9.2e-4, i = 97.793 deg, RAAN error 0.132 deg** for 168 kg.

   Two things had to come with it. The scenario needs a horizon past the
   plan's nominal duration (1.7x), because a law spending thrust on
   eccentricity climbs more slowly than the Edelbaum arc assumes. And the
   launch node needed recalibrating: `build`'s launch-time iteration closes
   on `algorithm_1`'s predicted nodal drift, but Omega-dot goes as
   cos(i)/a^3.5, so a feedback trajectory through different (a, i) arrives
   **140 degrees** away. `LaunchSite.node_offset` carries the measured
   correction (+122.1783 deg for Cape), converging ~3x per pass over five
   flights.

   `vandenberg_sso` deliberately keeps the open-loop law. Its 7.8 degree
   plane change takes 9 days, too short for eclipse to build eccentricity,
   so it already arrives at e = 0.0017 on 27 kg; feedback reaches e = 5e-4
   but costs 41 kg. Open-loop failing on one transfer and sufficing on the
   other, for a reason that is just exposure time, is the finding.
3. Handle eclipse inside the controller rather than by zeroing throttle (Kluever). `ruggiero_feedback` still zeroes throttle in shadow; it recovers because it redirects afterwards, not because the blackout is modelled.
4. ~~Benchmark Varga's equinoctial Q-law against Ruggiero.~~ **Tried and removed.** It closed the node well (0.06 deg against Ruggiero's ~44) but its weights did not transfer between target planes, and the node is cheaper to buy with launch timing than with thrust. Kept out of the tree rather than carried unused; see git history if it is wanted back.
5. ~~Retire `control.circularization_weight`.~~ **Removed.** It was a throttle weight, never a steering change, so it could only subtract: measured on satellite 4 it bought 10% in e and cost 32 deg of inclination, 2700 km of altitude, and 48 kg of unburnt propellant, having zeroed the throttle for the final 13 days. The eccentricity-barrier idea survives as `ruggiero_feedback`'s `eccentricity_gain`, which redirects thrust instead of withholding it.
6. Keep `lowthrust.planner.algorithm_1` as the plan generator: it hits its own endpoints to 5e-11 km and 3e-14 deg over eight raise/lower cases, so the failure is execution, not the averaged arc.

### 2. Low-thrust phasing — a second, independent failure

7. ~~Add a slot-targeting layer; the planner states it does not target final phase. Open-loop finishes 141 deg out, `ruggiero` 162 deg — closing a, e and i does not help the phase, and costs some of it.~~ **Done.** `lowthrust.phasing.plan_phase_trapezoid`, run from `gps_deployment --phase-days`. On satellite 4 the 162.31 deg error closes to **0.28 deg over 40 days for 0.182 kg** of a 500 kg vehicle.

   Two things make it cheap. Phase and RAAN ride the same drift-altitude
   knob, but at GPS altitude the along-track rate 1.5·n·Δa/a is ~500x the
   nodal rate, so a stage sized for 162 deg of phase perturbs the node by
   hundredths of a degree. And Δv scales with Δa, so a longer window is both
   more accurate and cheaper: 40 days costs 0.182 kg and lands at 0.28 deg,
   where 10 days costs 0.739 kg and lands at 1.03 deg — the short window
   needs Δa = 412 km, whose burn is a fraction of one 12-hour revolution and
   so pumps e to 2.4e-2 instead of staying circular.

   The drift correction must use a **mean** semimajor axis. Sampling the
   osculating value once at the end of the transfer reads J2 short-period
   oscillation — the same order as the real SMA error, which findings Sect. 4
   puts at 1.67 km — and converts it into a fictitious secular drift worth
   3.6 deg over a 40-day stage, larger than the error being corrected.
   Averaging over the last two revolutions took the residual from 3.01 deg
   to 0.28 deg.
8. ~~Decide whether phase is closed inside the controller or by a terminal drift, the low-thrust counterpart of `impulsive.deployment.plan_phasing`.~~ **Decided for RAAN, open for slot phase.** `lowthrust/phasing.py` buys RAAN by a terminal differential-J2 drift, sequentially rather than inside the controller. The same trapezoid should give slot phase through the mean-motion term, which is not implemented.
9. Note that fixing eccentricity will not move the phase error: they are separate defects bundled in one output line.

### 2b. RAAN phasing — mostly solved, one cheap fix left

Merged from the `kabir` branch: `lowthrust/phasing.py` buys RAAN by a differential-J2
trapezoid in semimajor axis, `lowthrust/phasing_ms.py` solves the same per satellite
against the real sim (`raan_phasing --ms`).

| ΔΩ | closed form, was | closed form, now | `--ms` |
|---|---|---|---|
| 60° | 0.386° | **0.249°** | 0.060° |
| 180° | 1.619° | **0.788°** | 0.015° |
| 300° | **3.444°** | **1.374°** | **0.119°** |

7b. ~~**Make `plan_trapezoid` mass-aware — the cheap two-thirds.**~~ **Done.**
   The error split was measured with `--constant-accel`, which then
   reproduced the originating branch's massless propagator: worst case
   1.264° there against 3.444° with real mass depletion. So **1.264° was
   Jensen's inequality on the convex Ω̇(a) and 2.18° was a
   planner/propagator inconsistency this repo introduced** by depleting
   mass while `plan_trapezoid` assumed a constant `a_T`.

   `plan_trapezoid` now carries m(t) = m_0 − ṁt. For tangential thrust with
   u = a^(−1/2), du/dt = −F/(√μ·m) integrates to u₀ − u_f =
   (v_ex/√μ)·ln(m₀/m_f) — the rocket equation, since Δ(a^(−1/2)) = Δv/√μ —
   so a leg takes T = (m_start − m_end)/(duty·ṁ) and the second leg, starting
   lighter, is genuinely quicker. The Ω̇ integral is 32-point Gauss-Legendre
   in u rather than the old quartic, costing microseconds. Worst case
   **3.444° → 1.374°**, which lands on the Jensen-only reference: 95% of the
   predicted 2.18° recovered, and the residual is the Jensen bias alone.

   Note `--constant-accel` no longer reproduces the originating branch, since
   that needed a constant-mass planner too. It is now inconsistent the other
   way and its errors change sign; they are smaller only because the
   mismatch cancels part of the Jensen bias.
7c. Extend the same trapezoid to slot phase through its mean-motion term;
   that is item 7's missing layer, and the mechanism is already written.

### 3. Apa validation — after the steering works

10. Re-read Apa §4 and §6.1 to find why the paper's per-leg times sit below the 150 d cap while `algorithm_2` pins to it (findings §7.5). Independent corroboration now exists from a different direction: `avg.py` + `optimize.py` (Kluever averaged VOP + SLSQP over costates, merged from `kabir`) reproduce Kluever Case A at **204.6 d / m_f/m_0 0.8335** against the paper's **199.0 d / 0.8392** — 2.8% and 0.7%. That is a second averaged model hitting a *published* case, which `lowthrust/planner.py` still has not done.
10b. Carry eccentricity through the ECI validation. Case A's averaged plan ends at e = 0.0001 but the propagated trajectory reaches **e = 0.0561**: quasi-circular steering does not control `e`, and bang-bang thrust with eclipse drives it up — the same mechanism that defeats `cape_canaveral_sso`. This is the concrete case for pairing `optimize.py` as planner with `ruggiero_feedback` as executor.
10c. Fold `_lowthrust_plots._plot_eci_elements` and `_plot_trajectory_3d` into `plots.plot_elements` / `plot_trajectories_3d`; they duplicate panels this repo already has. Its other four panels (averaged elements, costates, averaged-vs-ECI overlay, illuminated fraction) have no equivalent and are why the module was kept.
11. Resolve the Apa Eq. (15) phasing factor of 2 against Edelbaum (1961), which the repo currently takes un-doubled.
12. Treat this as blocking only the thrust-drift-thrust outer loop (`low_thrust_drift.py`), not `gps_deployment.py`, which uses `algorithm_1` alone.

### 4. The comparison — the deliverable

13-15. ~~Lay the impulsive front over the low-thrust branch; give the
   low-thrust side an inert-mass model; hold delivered payload fixed.~~
   **Done** — `scenarios/branch_comparison.py`, on
   `sizing.ElectricStage`.

   **Superseded 2026-12-04 by the 500 km / 55° scenario**, see the end of
   this item. The table below is the Cape (300 km / 28.5°) case.

   Wet mass per satellite for the same delivered payload:

   | deadline | impulsive Δv | impulsive wet | electric wet | |
   |---|---|---|---|---|
   | 20 d | 6.352 km/s | 14297 kg | **infeasible** | |
   | 40 d | 4.755 | 3172 | **infeasible** | |
   | 60 d | 4.035 | 2110 | 4890 | impulsive |
   | 90 d | 4.014 | 2087 | **1356** | electric |
   | 240 d | 4.004 | 2076 | **713** | electric, 2.91x |

   The two branches buy a deadline in different currencies. A chemical
   stage pays in Δv — the transfer leaves off the relative node and pays
   the full plane change — so its front rises steeply at the tight end,
   to 14.3 t per satellite at 20 days. An electric stage's Δv barely
   moves, because the Edelbaum cost follows the orbit change and not the
   clock; it pays in thrust, hence power, hence power-chain mass. Below
   about 40 days that cost exceeds the whole vehicle and **no size
   closes** — a floor the impulsive branch has no analogue for, since a
   chemical stage merely gets expensive.

   Both branches size linearly in delivered payload: a deadline fixes
   thrust per kilogram, so the power chain scales with the vehicle rather
   than sitting on it as flat overhead. The ~73 day crossover and the
   2.91x ratio are therefore the same for a 100 kg payload and a 1630 kg
   one. What moves them is `ELECTRIC_SPECIFIC_MASS`: every electric number
   scales directly with that 20 kg/kW assumption, which — like
   `INERT_FRACTION` in item 18 — has no source in `papers/` and needs one.

   This also prices `gps_deployment`'s own vehicle. At a fixed 1 N and
   500 kg its transfer runs about 42 days, inside the infeasible band, and
   counting the 453 kg power chain leaves it ~92 kg short of closing. The
   repo's low-thrust configuration sits in the regime where electric
   loses.

   **500 km / 55° (current).** Parking and target share an inclination, so
   Edelbaum reduces to V_park − V_GPS = 3.740 km/s, against 3.377 km/s
   impulsive at long deadlines: electric no longer spends twice the Δv, it
   wins on Isp alone. The comparison also now charges the electric branch
   for RAAN, which the Cape version never did. It does so in time: identical
   spirals, staggered departures, the worst plane waiting 69.0 d in parking
   for 300° of relative regression, the spiral sized to the rest of the
   deadline. Bang-bang phasing would buy the same RAAN with Δv as well as
   time, so the stagger dominates it.

   | deadline | impulsive Δv | impulsive wet | electric wet | |
   |---|---|---|---|---|
   | 40 d | 7.225 km/s | above the ceiling | infeasible | |
   | 60 d | 4.804 | 3270 kg | infeasible (inside the stagger) | impulsive |
   | 90 d | 3.404 | 1547 | infeasible (power) | impulsive |
   | 100 d | 3.394 | 1540 | 1803 | impulsive |
   | 110 d | 3.389 | 1536 | **1048** | electric |
   | 240 d | 3.377 | 1528 | **527** | electric, 2.90x |

   Electric Isp is now 3300 s, the shared bus of `mee/constellation.py`
   (it was 3000 s). The crossover moves from ~73 d to between 100 and 110 d, and the electric
   floor is now the 69 d stagger plus the power floor, not the power floor
   alone.

### 5. Noise — thrust execution error done, the rest not started

16. Add injection dispersion and burn execution error. Thrust execution
    error is in (see "Thrust execution noise" below); injection dispersion
    is not.
17. Re-run slot assignment under dispersion: `linear_sum_assignment` is currently untested because even parking spacing makes every pair cost the same.

### 6. Carried over from the impulsive branch

18. Cite or measure `sizing.INERT_FRACTION = 0.12`; every payload number in findings §3 and §6.6 scales directly with it.
19. Replace the empirical `axis_offset` with a Brouwer mean-element transform, or define constellation targets in osculating elements at a stated argument of latitude.
20. Widen the `a_D` search below 300 km altitude or state that the parking altitude is the binding constraint, since the optimum now sits on that bound.
21. Reconcile Apa's analytic drift drag compensation with the 2.6x larger flown station-keeping, which is the term that should have produced an interior `a_D`.

## Thrust execution noise

`scenarios/thrust_noise.py` flies Vandenberg -> SSO 24 times per noise level
under each law, with the delivered thrust corrupted by
`lowthrust.control.with_thrust_noise`: a 1-sigma throttle error and a
per-axis pointing error, each held for 300 s. Both laws fly the same seeds.
Vandenberg was chosen because both laws reach SSO with no noise, so any
difference comes from the noise. Elements are per-revolution means, since
J2 short-period motion (~10 km in a, ~1e-3 in e) is larger than the errors
being measured. Figures: `scenarios/plots/thrust_noise/`.

Arrival, mean ± std over 24 seeds (worst in brackets):

| Noise (throttle, pointing) | Law | Mean altitude - 600 km | Mean e | i error [deg] | Propellant [kg] |
|---|---|---|---|---|---|
| none | open loop | -5.7 | 6.0e-4 | +0.006 | 27.07 |
| none | Ruggiero | +5.3 | 6e-7 | +0.002 | 41.35 |
| 2%, 1° | open loop | -8.7 ± 1.0 (10.5) | 6.0e-4 ± 1.2e-4 (7.8e-4) | -0.064 ± 0.002 | 26.85 |
| 2%, 1° | Ruggiero | +5.32 ± 0.04 (5.39) | 5e-6 ± 3e-6 (1.5e-5) | +0.002 ± 0.0001 | 41.13 |
| 5%, 3° | open loop | -13.5 ± 2.8 (18.8) | 6.6e-4 ± 3.2e-4 (1.4e-3) | -0.182 ± 0.005 | 26.52 |
| 5%, 3° | Ruggiero | +5.32 ± 0.06 (5.47) | 1.3e-5 ± 6e-6 (2.8e-5) | +0.002 ± 0.0003 | 40.81 |

What this shows:

- **Feedback rejects the noise; open loop integrates it.** Ruggiero's
  arrival spread barely changes with noise: 0.06 km in altitude and
  0.0003 deg in inclination at the stressed level. Open loop's altitude
  spread grows to 2.8 km and its worst-case eccentricity more than doubles,
  to 1.4e-3.
- **Open loop also gets a bias, not just a spread.** The thruster clips at
  full throttle, so zero-mean throttle noise lowers the mean thrust delivered,
  and pointing error moves thrust off the planned direction. Open loop flies
  a fixed duration and cannot make up the shortfall, so it arrives lower
  (-8.7 km, then -13.5 km) and burns slightly less propellant. The
  inclination shortfall is the same effect on the out-of-plane component.
- **The eccentricity Ruggiero holds is set by the noise.** With no noise it
  drives mean e to 6e-7. Under noise it holds a 1e-5 floor, rising with the
  noise level, because each held draw kicks e and the law removes the kick
  only over the following revolutions.
- **Ruggiero's +5.3 km altitude bias and 14 kg of extra propellant do not
  come from the noise.** Both are present with no noise. After arriving at
  about 9.5 days the law keeps thrusting until the 1.7x horizon at 15.7 days
  (see the propellant panel in `elements.png`). Its deadband (2 km, 1e-4)
  is tested against osculating elements, and J2 short-period motion at
  600 km is larger than that band, so it never coasts. That makes the
  41 kg vs 27 kg feedback cost quoted for Vandenberg in `_sso.py` mostly
  holding cost over a horizon that is longer than needed. Testing the
  deadband on mean elements, or stopping thrust on arrival, would remove
  both effects; neither change has been made.

Not covered yet: a fixed per-run thrust bias, navigation (state-knowledge)
error, model mismatch in Cd·A or density, injection dispersion, and the
longer Cape transfer, where open loop already fails without noise.
