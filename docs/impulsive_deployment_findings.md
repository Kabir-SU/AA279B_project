# Optimal impulsive constellation deployment: findings and provenance

Companion to [low_thrust_constellation_research.md](low_thrust_constellation_research.md),
covering the `const-deployment` branch: impulsive deployment from a shared
parking orbit into a prescribed Walker shell, implemented in `burns.py`,
`transfers.py`, `sizing.py`, `impulsive/deployment.py`, and `scenarios/gps_impulsive.py`.

Every claim below is labelled with where it comes from, because the two halves
of this work have very different support. The deployment *architecture* follows
a paper in `papers/`. The transfer *design* does not, and cannot: none of the
nine papers in `papers/` is about impulsive transfers.

| Tag | Meaning |
|---|---|
| **[P]** | Supported by a paper in `papers/`, with the section cited |
| **[T]** | Standard textbook result. Not yet in `papers/` — see [Reading to add](#reading-to-add) |
| **[C]** | Course material (AA279B), citable indirectly |

§7 attempts to validate `lowthrust/planner.py` (the low-thrust side) against the paper's
own published test case. It does not succeed, and says why.
| **[M]** | Measured in this repository. No external source; reproduce with the command given |

Reference scenario throughout: 300 km circular **equatorial** parking orbit,
500 kg, 5 m², to a GPS-like Walker 24/6/1 shell at 20200 km altitude and 55°
inclination. Chemical insertion at `Isp` = 320 s.

---

## 1. Coverage gap: what the current papers do not support

Counts over the extracted text of all nine PDFs in `papers/`:

| Term | Occurrences |
|---|---|
| "Hohmann" | **0** |
| "bi-elliptic" / "bielliptic" | **0** |
| "Walker" | **0** |
| "two-impulse" / "three-impulse" | 2 (both incidental) |
| "impulsive" | 6 — 5 in Morante as hybrid-system *event* formalism and the Kepler model's impulsive approximation of low-thrust arcs; 1 in Ruggiero as a cost comparison |
| "phasing" | 18 — **all in Apa** |
| "drift orbit" | 30 — **all in Apa** |

So the impulsive transfer core of this branch — two- versus three-impulse
transfers, and the optimal split of a plane change between burns — is **not
informed by this paper set**, and should not be presented as if it were. It is
standard astrodynamics that needs its own citations.

The architecture around it *is* supported, almost entirely by Apa.

One useful cross-reference: **Vallado's *Fundamentals of Astrodynamics and
Applications* is already cited by five of the nine papers** (Ruggiero/Pergola
cite the 1997 edition; Leomanni the 2007 2nd edition, pp. 903–905; Morante as
McClain & Vallado; Kluever cites Neta & Vallado for umbra/penumbra entry/exit).
`constants.py` and `dynamics.py` already cite Vallado for the J2 acceleration
and the piecewise-exponential atmosphere. Leaning on Vallado for the impulsive
transfer results is therefore consistent with both this literature and this
codebase, not a departure from either.

---

## 2. Deployment architecture

### 2.1 RAAN is free from an equatorial parking orbit **[M]** — *superseded by §6*

A burn on the equator places the line of nodes through the burn point, so the
RAAN of the resulting orbit equals the inertial longitude of the departure
burn. Measured gain is exactly 1.000 and independent of longitude: departing
at 0°, 1° and 37° gives final RAAN differing from the departure longitude by
an identical −0.10406°, the transfer's own J2 nodal regression (§4). In
two-body dynamics the match is exact to five decimal places.

**RAAN therefore costs no propellant.** It is bought with waiting time, and
the wait never exceeds one parking revolution (90.1 min). That is what makes
the impulsive case structurally different from the low-thrust case, where Apa
must spend a dedicated drift phase to move RAAN.

Superseded because an equatorial park is impractical from Cape Canaveral —
reaching i = 0 from 28.5° costs about 3.8 km/s by itself — and §6 finds the
realistic inclined case is *cheaper*, not more expensive. Retained because
§6.1 needs it to explain why the equatorial geometry is degenerate.

*Reproduce:* `python -m example` → "impulsive transfer" block.

### 2.2 Slot phase is not free, and RAAN and phase over-determine the departure **[M]**

An apsis-to-apsis transfer arrives a whole number of half revolutions after
departure, so the arrival argument of latitude is pinned: 180° for a two-burn
transfer, 0° for a three-burn one. Matching RAAN *and* slot phase at the same
epoch is therefore two conditions on one unknown (departure time).

They close only at a beat between the parking/target node repeat and the slot
period. Measured for this scenario:

| Quantity | Value |
|---|---|
| RAAN repeat period | 5407.11 s |
| Slot period | 43120.62 s |
| Ratio | 7.9748 |
| Slot-phase shift per admissible departure | 45.1422° |

### 2.3 Pure waiting is not physical from 300 km **[M]**

Walking the departure ladder until the residual falls inside tolerance on its
own takes **34 to 243 days per slot** at 0.05° tolerance (median 55 days, worst
case 376 days over random initial residuals). The 300 km parking orbit decays
through 150 km in **15.5 days** (500 kg, 5 m², Cd 2.2).

The strategy is therefore infeasible, not merely expensive, and
`scenarios/gps_impulsive.py --wait-only` now raises an error saying so rather
than failing inside the integrator.

### 2.4 Phasing removes the residual almost for free **[P]** + **[M]**

Apa, §6.5.2, Eq. (15) gives the phasing cost as

$\Delta V_{RV} = \dfrac{4\,\hat a\, \Delta\theta}{3\,\Delta t_{RV}}$

attributed to **Edelbaum (1961)** (Apa ref. [28]). Apa's Assumption 2 neglects
phasing cost entirely, citing **Edelbaum (1964)** (ref. [25]) that the
transfer-versus-rendezvous difference is negligible for low thrust; §6.5.2 then
checks that assumption after the fact, over $\Delta t_{RV} \in [5, 10]$ days and
$\Delta\theta$ up to a 180° worst case, and finds total fuel errors below 5% and
3% for its two test cases.

**This branch does the opposite and makes phasing the primary mechanism**, since
§2.3 removes waiting as an option. That inverts Apa's assumption rather than
applying it, and the inversion is a consequence of the equatorial parking
geometry: RAAN is free here, so phasing is the only thing left to buy.

The implemented two-burn phasing (`impulsive.deployment.plan_phasing`) agrees with the
standard analytic two-impulse cost $2\hat a\,\Delta\theta/(3\Delta t)$ to four
significant figures across $\Delta\theta \in [0.1°, 180°]$.

The drift must close on an integer number of *phasing* orbit revolutions, not
of target revolutions, or the closing burn fires away from the apsis the
opening burn created and circularizes at the wrong radius.

**Discrepancy worth resolving:** Apa Eq. (15) is **exactly 2×** that value
(ratio 2.000 measured at six $(\Delta\theta, \Delta t)$ combinations). Either
Eq. (15) counts a round trip, or uses a different $\Delta t_{RV}$ convention, or
is deliberately conservative — Apa does call its estimates conservative. Worth
checking against Edelbaum (1961) directly before quoting either number. The
repo uses the un-doubled value.

Measured costs (GPS altitude, two burns):

| Δθ | 1 rev | 3 rev | 10 rev | 30 rev |
|---|---|---|---|---|
| 0.5° | 3.59 | 1.20 | 0.36 | 0.12 m/s |
| 5° | 36.4 | 12.0 | 3.59 | 1.20 m/s |
| 45° | 369 | 112 | 32.7 | 10.8 m/s |

### 2.5 Drift orbits and RAAN matching **[P]**

Apa's Algorithm 2 is the three-phase thrust–drift–thrust maneuver
$(a_i, i_i, \Omega_i) \to (a_f, i_f, \Omega_f)$ on a two-parameter circular
drift orbit $(a_D, i_D)$, with $\Delta\Omega_{tot} = \Delta\Omega_1 +
\Delta\Omega_2 + \Delta\Omega_3$ and the drift time $\Delta t_2$ chosen to match
the final client RAAN, exploiting differential secular J2 precession (Apa Eq.
(1)). Apa attributes the formulation to earlier work, extended as the "RAAN
matching method" to include drag.

**Not used on this branch**, because §2.1 makes RAAN free. It is recorded here
because it is the correct comparison point: the drift phase that dominates Apa's
architecture has no impulsive counterpart in the equatorial-parking case, and
that asymmetry should be stated when the two branches are compared.

Apa's §6.5.1 result — that neglecting drag and eclipse misestimates fuel by
about 16 kg in test case 1 — is the direct precedent for calibrating plans
against a perturbed propagator rather than trusting the analytic plan (§4).

---

## 3. Transfer design — **[T]**, not supported by `papers/`

All of the following is standard and needs textbook citations.

| Result | Measured value | Status |
|---|---|---|
| Hohmann, plane change split optimally | **5139.48 m/s**, 3.97° at perigee / 51.03° at apogee | **[M]** computed by bounded minimization; **[T]** for the underlying result |
| Hohmann, all plane change at apogee | 5222.52 m/s | **[T]** |
| Saving from splitting | **83.04 m/s** | **[M]** |
| Bi-elliptic, apoapsis capped at 5×r₂ | **4868.9 m/s**, ToF 2.36 d | **[M]** |
| Bi-elliptic saving over Hohmann | **270 m/s (5.3%)** | **[M]** |

Two points worth making explicitly, because they are easy to state wrongly:

- **Bi-elliptic wins here, and not for the usual reason.** The radius ratio is
  only r₂/r₁ = 3.98, far below the ~11.94 threshold at which bi-elliptic beats
  Hohmann for a *coplanar* transfer. It wins because the 55° plane change is
  cheap at a distant, slow apoapsis. **[T]** for the coplanar threshold, **[M]**
  for this case.
- **The bi-elliptic optimum is unbounded.** With a plane change, cost decreases
  monotonically in the intermediate apoapsis toward a finite limit (~4.80 km/s
  as r_b → ∞), so the unconstrained optimum is at infinity and an unbounded
  optimizer runs away. `optimal_bielliptic` therefore *requires* a cap, and the
  meaningful question is cost versus bounded time of flight. **[M]**

| r_b / r₂ | Δv | ToF |
|---|---|---|
| 1.5 | 4995 m/s | 0.55 d |
| 3 | 4904 m/s | 1.22 d |
| 10 | 4840 m/s | 6.11 d |
| 100 | 4808 m/s | 178 d |

### Mass model and feasibility **[M]**

5139 m/s at `Isp` = 320 s needs **402.9 kg of a 500 kg** spacecraft, a mass
ratio of 5.14. The 97 kg left over is not payload: it is burnout mass, payload
*plus* the tanks, engine, pressurant and structure that carried the
propellant, all of which arrive at the target orbit and none of which is a
satellite. `sizing.ChemicalStage` splits the two, charging inert mass at
`INERT_FRACTION = 0.12` of propellant — representative of a storable
bipropellant apogee stage, where 0.10-0.15 is the usual band. That fraction is
an engineering assumption with no source in `papers/`, and the payload numbers
scale directly with it.

| Vehicle | Δv | Propellant | Inert | **Payload** |
|---|---|---|---|---|
| 500 kg (§5) | 5139 m/s | 403 kg | 48 kg | **49 kg** |
| 1630 kg, 60 d deadline | 4035 m/s | 1179 kg | 142 kg | **309 kg** |
| 1630 kg, 1 d deadline | 7188 m/s | 1465 kg | 176 kg | **−11 kg** |

Two consequences:

- **The tight end of the §6.6 front is not flyable at all.** The single-stage
  ceiling is $\Delta v_{max} = I_{sp} g_0 \ln(1 + 1/f) = 7009$ m/s
  (`sizing.max_stage_delta_v`), and the 1-day point's 7188 m/s sits past it:
  the vehicle is entirely propellant and tankage.
- **Inverted, the architecture does not close for a real payload.** Delivering
  a GPS IIF-class 1630 kg satellite through the 60-day front's 4004 m/s needs
  **8.5 t per satellite, 203 t for the shell** — which is why real GPS
  launches inject far higher and carry a dedicated upper stage.

The comparison against low thrust is now *definable*, both sides stated as
delivered payload for a given launch mass. The low-thrust branch now reaches
its target `a`, `e` and `i`; what it still lacks is slot phasing (open item 9).

---

## 4. Plan-to-flight corrections (shooting) — **[C]** + **[M]**

Differential correction / shooting is course material **[C]**; Morante also
surveys single and multiple shooting (§6.1–6.2) as the standard transcriptions
**[P]**, so the technique is citable both ways. The *specific corrections* below
are measured here **[M]**.

A patched-two-body plan does not fly as planned. Each correction is obtained by
propagating the transfer under J2 + drag, measuring the miss, and biasing the
aim point (identity Jacobian; converges in ~4 iterations because an apsis target
moves its own apsis nearly one-for-one). `impulsive.deployment.calibrate_transfer`.

| Correction | Magnitude | Error if skipped |
|---|---|---|
| Apsis aim bias — J2 lowers the transfer apogee | **+86.24 km** | 86 km in `a`, growing to **16° of phase** over a 4.5 d drift |
| Transfer nodal regression during coast | **+0.0928°** | 0.36° RAAN |
| Argument-of-latitude advance during coast | **+0.0259°** | 0.2° phase |
| Osculating − mean semimajor axis at arrival | **+1.668 km** | 0.068°/day slot drift; phasing delivers **43%** of its sizing |

Notes on three of these:

- **The apogee deficit is J2, not drag.** Two-body reproduces the target apogee
  to 0.00 km; adding J2 costs 85.93 km; adding drag on top costs a further
  0.15 km. The transfer departs from 300 km where J2 is strongest.
- **The node bias must be measured after the insertion burn, not before.** J2
  advances the argument of latitude 0.026° during the coast, so the 51° plane
  change no longer happens exactly on the line of nodes and drags the node with
  it. Measuring before the closing burn gives −0.104° and applying it makes the
  error *worse*; measuring after gives +0.093° and nulls it.
- **The osculating/mean distinction is the subtle one.** Drift rate is set by
  the *mean* semimajor axis; a burn commands the *osculating* one. At GPS
  altitude they differ by 1.67 km, which both leaves a deployed satellite
  walking out of its slot at 0.068°/day and causes a phasing maneuver to deliver
  under half the drift it was sized for.

  This is exactly the hazard flagged in
  [low_thrust_constellation_research.md](low_thrust_constellation_research.md):
  *"Define whether terminal targets are mean or osculating elements;
  short-period J2 oscillations otherwise create misleading endpoint errors."*
  It cost real debugging time on this branch. The repo resolves it empirically
  rather than with a mean-element theory — see [Open items](#open-items).

  Related, from `papers/`: Kluever notes that Edelbaum's quasi-circular solution
  supplies *osculating* elements for shadow-arc computation while not accurately
  predicting the eccentricity history; Varga's Q-law likewise measures proximity
  on the *osculating* orbit. Both treat the distinction as something to be
  explicit about. **[P]**

---

## 5. End-to-end result, equatorial parking **[M]** — *superseded by §6.6*

`python -m scenarios.gps_impulsive --mode full --deadline 5` — 24 satellites,
Hohmann, phasing allowed, J2 + drag throughout, 8.8 s runtime.

| Metric | Value |
|---|---|
| Deployment complete | **4.97 days** |
| Worst RAAN error | **0.066°** |
| Worst slot phase error | **0.131°** |
| Δv per satellite | 5147.1 m/s |
| Bare transfer | 5139.4 m/s |
| Overhead for RAAN + phasing | **7.7 m/s (0.15%)** |

Twenty-two of twenty-four land inside **0.01°**. The two that do not take no
phasing at all: they arrive inside tolerance and then drift for the remaining
4.6 days on the residual osculating/mean axis error of open item 3.

Single-satellite accuracy after full calibration: mean altitude error 0.02 km,
e = 1×10⁻⁵, inclination 55.000°, RAAN +0.001°, phase −0.008°. Held for 30 days
after deployment: phase −0.0065°, RAAN +0.0024°.

**Headline for the comparison with low thrust:** impulsive constellation
deployment costs essentially the bare transfer. RAAN is free, and slot phasing
adds under 0.2% even at a 5-day deadline.

---

## 6. Inclined parking and the drift architecture

Supersedes §2.1 and the §5 headline. Parking orbit is now 300 km at **28.5°**
(Cape Canaveral, no launcher plane change), one launch carrying all 24
satellites, wet mass 1630 kg (GPS IIF class).

### 6.1 Why the equatorial result was degenerate **[M]**

From the spherical law of cosines (`astro.plane_angle`),

$\cos\theta = \cos i_p \cos i_f + \sin i_p \sin i_f \cos \Delta\Omega$

With $i_p = 0$ the $\Delta\Omega$ term vanishes and $\theta = i_f$ for every
target plane. An equatorial orbit has no line of nodes, so all six planes are
equidistant — that degeneracy *is* the "RAAN is free" result. For any other
parking inclination $\theta$ runs from $|i_f - i_p|$ to $i_f + i_p$.

| Parking | θ range (ΔΩ = 0 → 180°) | Δv range | Spread |
|---|---|---|---|
| 0° | 55° → 55° | 5139 m/s flat | 0 |
| 28.5° | 26.5° → 83.5° | 3986 → 6319 m/s | 2333 m/s |
| 55° | 0° → 110° | 3460 → 7247 m/s | 3787 m/s |

Equatorial is not *best*, it is *uniform*. At ΔΩ = 0 from Cape the transfer
costs **3986 m/s, cheaper than equatorial's 5139 m/s**.

### 6.2 Transfers must be made on the relative node **[M]**

With $i_p \neq 0$ the parking plane is fixed and RAAN cannot be chosen by
timing within an orbit. A burn can only rotate one plane into another where the
spacecraft lies in both — on the intersection line
$\hat\ell = \hat n_p \times \hat n_f$ (`astro.relative_node`). Both burns of a
two-impulse transfer fall on that line, at $+\hat\ell$ and $-\hat\ell$, which is
the direct generalization of the equatorial line-of-nodes case.

Verified in two-body against the propagator over four parking/target RAAN
combinations: **inclination error 0.00000°, RAAN error 0.00000°**, e ~ 1e-16,
arrival argument of latitude matching $u_f + 180°$ exactly.
`burns.target_plane` performs the exact plane-targeting insertion and refuses
to execute off the intersection line, where no burn could reach the target plane
at any cost.

### 6.3 Impulsive mirror of Apa's Algorithms 1 and 2 **[P]** + **[M]**

`impulsive/planner.py` mirrors `lowthrust/planner.py` function for function. The
three-phase thrust–drift–thrust decomposition, the RAAN-matching drift time, the
drift drag compensation, and the drift-orbit optimization are **Apa's**; only the
powered arc is swapped, patched-conic impulsive in place of averaged Edelbaum.
Holding the architecture fixed is what makes the comparison attributable to the
propulsion model rather than to two unrelated mission designs.

`optimize_drift_orbit` implements **Apa's Problem 2** verbatim:

$\min_{a_D,\, i_D} \Delta V \quad\text{s.t.}\quad a_{D,\min} \le a_D \le a_{D,\max},\;\; i_{D,\min} \le i_D \le i_{D,\max},\;\; \mathrm{ToF} \le \mathrm{ToF}_{\max}$

Sweeping $\mathrm{ToF}_{\max}$ traces the Pareto front, so the trade curve is the
paper's own constraint rather than an invention of this branch.

Result, per target plane (one launch, $i_p = 28.5°$, bounds
$a_D \in [300, 2500]$ km altitude, $i_D \in [20°, 60°]$):

| Plane | ΔΩ | a_D alt | i_D | Δv (drift) | ToF | Δv (direct) |
|---|---|---|---|---|---|---|
| p0 | 0° | 343 km | 28.55° | 4002.6 | 49.8 d | 3985.9 |
| p1 | 60° | 304 km | 28.50° | 3999.9 | 41.3 d | 4739.2 |
| p2 | 120° | 304 km | 28.50° | 3998.0 | 32.8 d | 5858.8 |
| p3 | 180° | 304 km | 28.50° | 3996.1 | 24.4 d | 6319.0 |
| p4 | 240° | 304 km | 28.50° | 3994.3 | 16.3 d | 5858.8 |
| p5 | 300° | 304 km | 28.50° | 3992.4 | 8.2 d | 4739.2 |

**24-satellite total: 95.9 km/s over 49.8 days, against 126.00 km/s in hours
for direct transfers — the drift architecture saves 23.9%.**

Two sub-results:

- **The 2-D search validates the inclination choice rather than assuming it.**
  Every plane selects $i_D \approx 28.42°$, the parking inclination: nodal drift
  scales with $\cos i$, so staying low drifts fastest *and* costs nothing. Doing
  the full Apa two-parameter optimization proves this instead of asserting it.
- **$a_D$ sits on the lower bound, not at an interior optimum.** A grid-only
  scan returns 375.9 km and looks like an interior minimum; it is an artefact
  of 30 samples across 300-2500 km putting a point at exactly that altitude.
  With a Nelder-Mead polish the minimum goes to **303.7 km, against the
  300 km bound**. That moves this case from the *interior* column of the §7.4
  contrast table to the *boundary* column alongside Apa's own: drag does not
  buy an interior $a_D$ here.
- **Δv is nearly constant at ~3996 m/s across all six planes.** Once drift
  supplies the alignment, every transfer is the same 26.5° plane change, and
  RAAN becomes a pure time cost.

### 6.4 Artifact inherited from Apa Algorithm 2, step 4 **[M]**

Step 4 selects the RAAN wrap in the direction of relative precession:

```python
Delta_t_2 = (gap % 2pi)/rate if rate > 0 else -((-gap) % 2pi)/rate
```

The modulo cannot represent "already aligned". When $\Delta\Omega \approx 0$ the
gap is near zero, the wrap returns a *full* $2\pi$ of relative precession, and
the planner drifts an entire revolution to achieve nothing. Plane 0 above shows
it: **50.6 days of drift to save nothing**, when departing immediately costs
3986 m/s in 0.2 days.

`lowthrust/planner.py:algorithm_2` carries the identical convention, so the **low-thrust
branch has this too** and its drift times should be re-checked wherever a target
plane starts nearly aligned.

Resolution adopted: `impulsive.planner.algorithm_2` is left **faithful to the
paper**, so it stays diffable against `lowthrust/planner.py`, and the caller takes
`min(direct, drift)` per plane. That alone drops deployment from **50.6 to 42.2
days at the same total Δv**, because plane 0 departs immediately and plane 1
(needing 300° of retrograde drift) becomes the critical path.

### 6.5 Propagator validation of the drift architecture **[M]**

`python -m scenarios.gps_impulsive_drift --plane 3` (ΔΩ = 180°, the worst
plane), flown under J2 + drag with explicit station-keeping during the drift.

| Quantity | Planned | Flown |
|---|---|---|
| Departure epoch | 25.347 d | **25.335 d** |
| Drift orbit altitude | 375.9 km | 375.9 km held |
| Drift orbit inclination | 28.42° | 28.499° |
| Raise to drift orbit | 43.7 m/s (analytic) | **43.6 m/s** |
| Drift drag compensation | **2.6 m/s** (Apa step 6–7) | **13.7 m/s** |
| Final inclination | 55° | 54.9981° |
| Final RAAN error | 0 | +0.095° |
| Final altitude | 20200 km | 20118 km |

Four things this run establishes:

- **The drift phase is predictable.** Departure lands within 0.013 days of the
  plan over a 24-day drift, and the station-kept orbit holds its altitude, so
  the RAAN-matching drift time transfers from the secular model to the
  propagator essentially intact. The comparison is against the planned
  departure, `tof - Delta_t_3`, not the total time of flight.
- **Apa's analytic drag compensation underestimates flown station-keeping by
  about 2.6×** (9.6 against 25.0 m/s; it was 5× at the old 376 km drift
  orbit, where both numbers were smaller). The gap is *not* a flaw in the formula,
  which correctly gives the instantaneous drag deceleration: the flown orbit
  carries e ≈ 1.7e-3 left over from the raise, so drag acts at a perigee some
  8 km below the mean altitude, and the finite station-keeping cadence lets
  the orbit sag between burns. Worth either damping the eccentricity or
  accounting for it before quoting a drift budget. It is a small absolute
  number here (13.7 m/s on a 4007 m/s total) but scales with drift duration.
- **Station-keeping must be tangential.** An earlier implementation restored
  the semimajor axis with `target_axis`, which also zeroes radial velocity and
  so re-circularizes the orbit at every burn. That cost 83.5 m/s instead of
  13.7 — more than 30× the drag it was compensating — purely as an artifact of
  the burn choice. `burns.target_energy` adds energy along the velocity
  instead. A reminder that a station-keeping budget can be dominated by how
  the burn is specified rather than by the perturbation.
- **Both branches are calibrated.** The direct path, which `--plane 0`
  selects, reaches 20201.7 km osculating (20200.0 mean) and -0.018° of RAAN.
  Uncalibrated it landed 83.7 km low at +0.083°, which is the J2 apogee droop
  and transfer nodal regression of §4 arriving intact.
- **Both drift parameters are flown.** The raise targets `i_D` as well as
  `a_D`, so the run validates both halves of Apa's Problem 2 -- which matters
  because §6.3's headline sub-result is that the inclination is optimized
  rather than assumed.

### 6.6 The Pareto front **[M]**

`python -m scenarios.impulsive_pareto`. One launch, 24 satellites, 300 km /
28.5° parking, 1630 kg wet, Isp 320 s. Each plane independently takes the
cheaper of a direct transfer and Apa's drift maneuver, priced complete with the
slot phasing its arrival time forces.

| Deadline | Total Δv | Mean Δv | Worst Δv | Last arrival | Complete | Propellant | Inert | **Payload** | Planes |
|---|---|---|---|---|---|---|---|---|---|
| 1 d | 136.54 km/s | 5689 | 7188 | 0.12 d | 1.00 d | 1465 kg | 176 kg | **−11 kg** | `......` |
| 5 d | 127.63 km/s | 5318 | 6455 | 0.12 d | 4.99 d | 1422 kg | 171 kg | 38 kg | `......` |
| 10 d | 124.47 km/s | 5186 | 6385 | 8.20 d | 9.98 d | 1417 kg | 170 kg | 43 kg | `.....D` |
| 20 d | 116.30 km/s | 4846 | 6352 | 16.29 d | 19.96 d | 1415 kg | 170 kg | 46 kg | `....DD` |
| 25 d | 115.98 km/s | 4832 | 6345 | 16.29 d | 24.95 d | 1414 kg | 170 kg | 46 kg | `....DD` |
| 35 d | 99.82 km/s | 4159 | 4758 | 32.82 d | 34.94 d | 1272 kg | 153 kg | 205 kg | `..DDDD` |
| 45 d | 96.52 km/s | 4022 | 4200 | 41.27 d | 44.99 d | 1202 kg | 144 kg | 283 kg | `.DDDDD` |
| 60 d | **96.08 km/s** | 4004 | 4035 | 41.27 d | 59.99 d | 1179 kg | 142 kg | **309 kg** | `.DDDDD` |

Mass columns follow **Worst Δv**, the costliest single satellite; **Mean Δv**
is the 24-satellite average and sizes nothing. The 1-day row is **infeasible**,
past the 7009 m/s single-stage ceiling of §3.

`last arrival` is the final *insertion*; `complete` adds the slot phasing that
follows it and is when the constellation is actually on station, up to 18 days
later.

The mass columns describe **one** vehicle of 1630 kg wet, the worst case of
transfer plus slot phasing, with payload separated from inert mass as in §3.

`.` = direct transfer, `D` = drift maneuver, planes 0 through 5.

Reading the front:

- **Deployment time buys delivered mass.** Payload per satellite rises from
  38 kg to 309 kg — a factor of **8.2** — across the feasible part of the
  front, 5 to 60 days, while total Δv falls 30%. Inert mass penalises the
  tight end twice, because it scales with the propellant a short deadline
  demands, so counting burnout as payload understates the effect by more than
  half.
- **Planes convert one at a time.** As the deadline relaxes each plane
  independently crosses over from direct to drift, in order of how much RAAN it
  needs. The deployment time is set by whichever plane converts last.
- **Plane 0 never drifts.** Already aligned at ΔΩ = 0, its direct transfer
  costs 3986 m/s in hours; drifting would take a full 360° of relative
  precession to save nothing (§6.4).
- **Plane 1 is the critical path.** Needing 300° of *retrograde* relative
  drift, it fixes the 41.27 d insertion floor on the fully-drifted deployment,
  even though its RAAN offset is only 60°.
- **Pricing phasing inside the plane decision matters.** Choosing each plane
  on transfer Δv alone makes the front non-monotonic, because a later arrival
  leaves less of the deadline for phasing and phasing cost rises steeply as
  drift time shrinks.

Costs here come from the planner. `scenarios.gps_impulsive_drift` validates a
representative plane against the full J2 + drag propagator (§6.5); evaluating
every point of the sweep by propagation would cost hours without changing the
conclusion, and Apa likewise builds cost arrays analytically and validates
separately.

---

### 6.7 Switch to the 500 km / 55° parking orbit **[M]**

On 2026-12-04 the impulsive scenarios moved to the parking orbit the
low-thrust side already used (500 km, 55°, 1200 kg wet), so the whole report
describes one mission. §§6.1–6.6 above are the 300 km / 28.5° Cape case and
stay as they were; `impulsive_pareto --plot` still draws both fronts.

What changes when parking and target share 55°:

- **The plane angle runs from 0° to 110°** (§6.1 table, last row). Direct
  transfers are coplanar for one plane and impossible for the rest: below
  45 days the worst satellite needs more than the 7009 m/s ceiling.
- **The optimal drift orbit is the parking orbit.** Problem 2 returns
  a_D = 500 km, i_D = 55°: parking already regresses 4.35°/day faster than
  GPS, so "drift" means wait. The plane needing 300° of relative regression
  fixes the floor at **69.08 d** (41.27 d from the Cape).
- **The relaxed end is cheaper:** 3.377 km/s at 240 d against 4.004, the
  coplanar Hohmann cost with no plane change left. Payload 314 kg of 1200.
- **The drift flight check regresses in altitude.** `gps_impulsive_drift
  --plane 3` departs within 0.001 d of plan, RAAN error −0.0014°, but arrives
  at **20348 km mean, 148 km high** (Cape: 20199.5). The insertion is
  calibrated at the relative node of drift and target planes, which is
  ill-defined once they coincide, so the calibration and the flown departure
  sit at different arguments of latitude. About 11 m/s to trim at GPS. Fix:
  calibrate from the actual departure state rather than the relative node.
- **Drag make-up:** 11.7 m/s flown against Apa's analytic 0.6 m/s.

## 7. Attempting to validate `lowthrust/planner.py` against Apa's test case 1

`python -m scenarios.apa_reproduction --samples 20 181`

**Outcome: `lowthrust/planner.py` is not validated.** The reproduction runs end to end but
does not match the paper, and the reason is now narrow and checkable.

### 7.1 The paper's data extracts cleanly **[P]**

`pdftotext -layout` recovers Tables 1–9 intact; the default mode does not,
because of the two-column layout. Table 1 gives 20 satellites as `(a, i, Ω)`
with no eccentricity, consistent with Assumption 1. Table 2 is the servicer
(NEXT ion thruster, Isp 4170 s, T_max 0.236 N, C_D 2, S 1.5 m²). Table 3 is the
NLP data (ρ₀ 2.34e-13 kg/m³, H₀ 687 km, a_D ∈ [6728.14, 7378.14] km,
ToF_max 150 d, N 100). Table 4 is the mission setup (M₀ 700 kg, M_dry 300 kg,
ΔT_M 1650 d).

Two readings worth recording:

- **Table 3 prints `i_D,max = 360°`.** Inclination is physically [0, 180], so
  the bound is never active; the search is clamped and the entry treated as
  "unbounded".
- **Table 6's 115.43 kg and Table 9's 119.3 kg are the same result.** Table 6
  is the bilinear-interpolated surrogate carrying its own 3.27% error:
  115.43 × 1.0327 = 119.2. A direct computation should target **119.3 kg /
  1437.6 d**.

**The combinatorial half of the paper does not need reproducing.** Table 6
publishes the optimal sequence, so the genetic algorithm and the 36,432-point
cost array can be skipped and the eleven legs evaluated directly. Apa's
reported 1.8 h becomes about 70 s.

### 7.2 Result **[M]**

| | Reproduced | Apa Table 9 | Error |
|---|---|---|---|
| Total propellant | 134.50 kg | 119.3 kg | **+12.7%** |
| Total ToF | 1261.4 d | 1437.6 d | **−12.3%** |

Grid-only, 1° in `i_D`:
`python -m scenarios.apa_reproduction --no-polish`. With the Nelder-Mead
polish the per-leg costs fall sharply — leg 2 from 330.5 to 84.2 m/s — but
the sequence then dead-ends, see §7.4.

> **These numbers moved on 2026-12-01**, from 139.90 kg / +17.3% and 1259.8 d,
> when the scenario's hand-rolled circular Sun was replaced by the
> low-precision ephemeris in `sun.py` (Vallado 4e Alg. 29). The old model
> assumed the Sun moves at a constant rate; Earth's orbital eccentricity
> swings its apparent longitude by up to 3.5° over a year, and the mission
> runs 1261 days.
>
> The shift is not small and not gradual. Leg 11 switched drift orbit
> outright — 452.6 km at 78° and 3406 m/s became 350.0 km at 79° and
> 3013 m/s — because the changed eclipse fraction moved which cell of the
> `i_D` grid wins. Every other leg is unchanged to the printed digit. That is
> worth recording as a property of the method rather than of this run: the
> answer is quantised by the grid, so a perturbation either does nothing at
> all or relocates a whole leg, and §7.3's narrow feasible pocket is why.
>
> It moved *toward* the paper. That is not evidence of correctness — Apa does
> not state its ephemeris, so neither Sun model can be matched to it, and a
> 4.6-point improvement in an error that is still 12.7% does not change the
> conclusion in §7.5.

> The `--no-polish` flag exists because of this table. The polish had become
> unconditional, so the command printed at the head of §7 dead-ended at leg 11
> and produced no totals at all — the numbers above were not reproducible from
> the committed code. `lowthrust.planner.optimize_drift_orbit` now takes `polish`, and
> the dead-end path reports its partial totals and why it stopped instead of
> returning `None` silently. The default grid is also `(20, 181)` now: the
> old `(25, 15)` default is a 12.9° scan in `i_D` against a feasible pocket
> about 1.4° wide, so the documented default invocation found nothing on
> leg 1.

### 7.3 The optimizer was badly under-converged, and that was not the cause **[M]**

The feasible region is extremely narrow. For leg 1→2 the time of flight runs
from 70 to over 40,000 days across 1.4° of `i_D`. Consequences:

| `i_D` grid spacing | Outcome |
|---|---|
| 22.5° (9 points over 0–180°) | **no feasible drift orbit found at all** |
| 1° | feasible, but ~10% of the delta-v left on the table |
| 0.05°, leg 11 | 3034 m/s against the 1° grid's 3406 m/s |

`lowthrust.planner.optimize_drift_orbit` therefore uses a grid for globality — a local
method started on the wrong side of the modulo discontinuity in the drift time
converges to the wrong branch — followed by a Nelder-Mead polish seeded inside
the pocket the grid located. Apa uses `fmincon` interior-point.

### 7.4 The real finding: boundary versus interior optima **[M]**

With the polish, every leg lands on **ToF = 150.00 d exactly** — the cap, to
the hundredth, on ten consecutive legs. Sweeping the entire feasible set for
leg 1→2 shows this is correct, not a numerical artifact:

| ToF cap | Cheapest ΔV | ToF at that minimum |
|---|---|---|
| 100 d | 454.0 m/s | 98.8 d |
| 150 d | 313.3 m/s | 148.8 d |
| 500 d | 150.5 m/s | 481.9 d |
| 1200 d | 116.6 m/s | 1156.6 d |

**There is no interior optimum.** The minimum rides the constraint at every
cap, so `min ΔV s.t. ToF ≤ 150` returns ToF = 150 by construction.

The mechanism is the `cos i` factor in nodal precession. Apa's clients sit at
~86.4°, where precession is nearly dead, so a drift orbit must *leave* the
client inclination to drift at all — and every degree it leaves costs delta-v
in both powered legs. More time always buys a smaller inclination excursion, so
delta-v falls without limit. Drag is the only thing that could punish a long
drift, and at 600–900 km under Apa's own atmosphere fit it is far too weak.

That greedy time consumption is what kills the run: ten legs at 150 d is 1500
of the 1650-day budget, and leg 11 (10→12, needing 265° of RAAN by then) has no
feasible drift orbit left.

**This behaviour is not universal, and the contrast is the useful part:**

| | Apa test case 1 | Impulsive GPS (§6.3) |
|---|---|---|
| Source / target inclination | ~86.4° → ~86.4° | 28.5° → 55° |
| Precession at source inclination | ≈ 0 | 7.46°/day, **free** |
| Faster drift costs | inclination delta-v | nothing |
| Optimum | **boundary**, ToF = cap | **interior**, 25.35 d under both a 30 d and a 60 d cap |
| Drag sets an interior `a_D`? | no (600–900 km) | yes (chose 376 km, not the 300 km bound) |

So the drift architecture pays off cleanly when the parking orbit already
precesses relative to the target for free, and degenerates into "spend all the
time you are allowed" when differential precession has to be bought with
inclination. That is a design rule worth carrying into any constellation whose
planes sit near polar.

### 7.5 Why this means the paper has been mis-read **[M]**

Apa reports **1437.6 d over 11 legs — 130.7 d average, below the 150 d cap, and
1437.6 against a 1650 d budget.** Both constraints are slack. If their
Problem 2 were what §7.4 implements, their legs would pin at 150 d as mine do.
They do not.

So the residual is not optimizer quality and not grid resolution — both were
eliminated above. Either Problem 2 carries a term that penalises long drifts
which is not in `lowthrust.planner.algorithm_2`, or the `ToF_opt` that reaches Problem 4
is not the quantity computed here. The place to look is §4 (cost-array
computation) and §6.1 of the paper, in how `ΔV_opt` and `ToF_opt` are defined
and fed to Problem 4.

The diagnosis sharpened in three steps, which is worth recording as method:
*"17% off, cause unknown"* → *"optimizer under-converged"* → *"the formulation
yields boundary solutions where the paper's yields interior ones."*

---

## Audit

Three independent reads of the code and docs found nine defects, five of which
had been shaping the numbers published above. They are listed here because the
corrections are part of the result, not because the history matters: the
quantities most affected were the slot-phase error of §5, the tight end of the
§6.6 front, and §6.3's claim of an interior drift-orbit optimum, which is
withdrawn.

| Defect | Effect |
|---|---|
| Phasing drift timed on the target's period, closing off-apsis | §5 worst slot phase 0.187° → 0.131°; ten of twenty-four had been outside tolerance while reporting `slot_error = 0.0` |
| Slot separations never wrapped to ±π | §6.6 total Δv at 1 d: 149.85 → 136.54 km/s |
| Phasing revolutions sized on the target period, overrunning the deadline | §6.6 gained a `complete` column, up to 18 d after `last arrival` |
| `optimize_drift_orbit` grid-only, without the polish its twin had | §6.3 `a_D` 376 → 304 km; interior optimum **withdrawn** as a grid artefact |
| Burnout mass reported as delivered payload | §3 payload is 49 kg of 500, and the 1 d Pareto point is unflyable |
| `gps_impulsive_drift` flew `a_D` but discarded `i_D` | §6.5 now validates both halves of Apa's Problem 2 |
| Direct branch never calibrated | `--plane 0` 83.7 km low, +0.083° → 0.0 km, −0.018° |
| Departure anchored on total ToF, not planned departure | §6.5 measured the wrong quantity |
| `_leg_node_drift` used `min(i_i, i_f)` | latent; 38% error on an inclination-lowering leg |

A set of robustness gaps was closed alongside — stranded burns, an unenforced
`min_thrust`, unvalidated Walker phasing, non-elliptic states accepted by
`cart_to_coe`, drag vanishing below the surface, and infeasible
spacecraft/slot pairs aborting the whole assignment. `tests/` now holds 77
assertions covering all of it; `example.py` remains a printed demonstration.

---

## Reading to add

To cite §3 properly. None of these are in `papers/` yet.

| Need | Suggested source |
|---|---|
| Two-impulse transfer | Hohmann (1925), *Die Erreichbarkeit der Himmelskörper* |
| Three-impulse / bi-elliptic | Hoelker & Silber (1959); also credited to Sternfeld (1934) |
| Combined plane change, optimal split; phasing maneuvers | Vallado, *Fundamentals of Astrodynamics and Applications*, orbit-transfer chapter (Ch. 6 in most editions) — **already cited by five papers in `papers/`** |
| Same, alternative treatment | Curtis, *Orbital Mechanics for Engineering Students*, Ch. 6 |
| Optimality of impulsive maneuvers (primer vector) | Lawden (1963), *Optimal Trajectories for Space Navigation*; Marec (1979), *Optimal Space Trajectories* |
| Impulsive **and** low-thrust element-change requirements; source of Apa Eq. (15) | **Edelbaum (1961)**, "Propulsion Requirements for Controllable Satellites," *ARS Journal* 31(8), 1079–1089. Covers high-thrust chemical as well as low thrust, and minimum-fuel small simultaneous changes to quasi-circular elements — the single best bridge between `papers/` and the impulsive side |
| Apa's Assumption 2 | Edelbaum (1964), "Optimum Low-Thrust Rendezvous and Station Keeping," *AIAA J.* 2(7), 1196–1201 |
| Walker constellation definition (used in `sim.walker`, cited nowhere) | Walker (1984), "Satellite Constellations," *JBIS* |
| Stage inert mass fraction (`sizing.INERT_FRACTION`, assumed 0.12) | Humble, Henry & Larson, *Space Propulsion Analysis and Design*, stage sizing chapter; or Wertz & Larson, *SMAD*, mass budget tables. Needed to put §3's payload numbers on a citable footing |
| Mean vs osculating elements (§4) | Brouwer (1959), *Astronomical Journal*; Kozai (1959) |

Priority: **Edelbaum (1961)** first — it is already in Apa's bibliography, it
covers both propulsion regimes, and it is the source of the phasing formula
whose factor of 2 is unresolved. Vallado second, since it is already a shared
reference across this literature and the codebase.

---

## Open items

Also carried one line each, with the low-thrust work, in
[low_thrust_constellation_research.md § Next branch](low_thrust_constellation_research.md#next-branch-work-items).

1. **Resolve the Apa Eq. (15) factor of 2** against Edelbaum (1961). §2.4.
2. **Justify the stage inert fraction.** `sizing.INERT_FRACTION = 0.12` has
   no source in `papers/`, and every payload number in §3 and §6.6 scales
   directly with it.
3. **Replace the empirical osculating/mean offset** with a Brouwer
   mean-element transformation, or state explicitly that constellation targets
   are defined in osculating elements at a specified argument of latitude. The
   current `axis_offset` is a single calibrated scalar and assumes the offset
   is constant around the orbit. §4.
4. **Drift-orbit eccentricity accepted, not fixed.** Flown station-keeping is
   ~2.6x the analytic drag compensation because drag acts at a perigee below
   the mean altitude: 25.0 m/s against 9.6 on a 3996 m/s total. It scales with
   drift duration. §6.5.
5. **The drift-orbit optimum sits on the `a_D` lower bound.** Every plane
   selects 300-343 km, the bottom of the search interval, so the bound is
   choosing rather than the physics. Items 4 and 5 are one question: the
   analytic drag model is too weak to locate the interior optimum it implies,
   and it is the term that should push `a_D` up. §6.3.
6. **Launch-count trade.** Compare one 24-satellite launch against 2, 4 or 6
   smaller ones, where extra launches buy RAAN free through launch timing.
   Needs a launch-cost model on top of the delta-v model.
7. **Assignment is underexercised.** With satellites evenly spread in parking,
   per-pair costs are nearly identical, so `linear_sum_assignment` in
   `plan_constellation` has little to choose between. It will matter under a
   realistic injection dispersion.
8. **Resolve the Apa reproduction.** Re-read the paper's Sects. 4 and 6.1 to
   find why its per-leg times sit below the cap when the formulation
   implemented here pins them to it. Until that is settled `lowthrust/planner.py` is
   unvalidated, and every low-thrust number in this repository rests on it.
   §7.5.
9. **Compare against low thrust.** §6.6 is the curve to lay over the
   low-thrust branch. The orbit is no longer the obstacle:
   `lowthrust.control.ruggiero_feedback` closes to 20198 km, e = 1e-4, i = 54.94 deg by
   day 60, against the open-loop law's e = 0.15 and i = 50.7 deg. What blocks
   the comparison now is **slot phase**, still uncontrolled at 162 deg, and
   the absence of an inert-mass model on the low-thrust side.
10. ~~**Validating `lowthrust/planner.py` would not fix that.**~~ **Borne out.** The
   e = 0.15 failure was model adequacy, not implementation: the averaged
   quasi-circular model has no eccentricity state to get wrong, and
   closed-loop steering fixed it without touching `lowthrust/planner.py`. Item 8 stands
   on its own terms, but `avg.py` now supplies independent corroboration —
   an unrelated averaged model reproducing a *different* paper's published
   case (Kluever Case A, 2.8% on time, 0.7% on mass ratio).

Closed during the audit: the mass model (§3), `calibrate_transfer` on both
branches of `gps_impulsive_drift` (§6.5), the deadline sweep
(`scenarios/impulsive_pareto.py`, §6.6), and propagator validation of all six
planes (§6.5).
