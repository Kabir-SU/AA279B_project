# Optimal impulsive constellation deployment: findings and provenance

Companion to [low_thrust_constellation_research.md](low_thrust_constellation_research.md),
covering the `const-deployment` branch: impulsive deployment from a shared
parking orbit into a prescribed Walker shell, implemented in `maneuver.py`,
`deployment.py`, and `scenarios/gps_impulsive.py`.

Every claim below is labelled with where it comes from, because the two halves
of this work have very different support. The deployment *architecture* follows
a paper in `papers/`. The transfer *design* does not, and cannot: none of the
nine papers in `papers/` is about impulsive transfers.

| Tag | Meaning |
|---|---|
| **[P]** | Supported by a paper in `papers/`, with the section cited |
| **[T]** | Standard textbook result. Not yet in `papers/` — see [Reading to add](#reading-to-add) |
| **[C]** | Course material (AA279B), citable indirectly |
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

### 2.1 RAAN is free from an equatorial parking orbit **[M]**

A burn on the equator places the line of nodes through the burn point, so the
RAAN of the resulting orbit equals the inertial longitude at which the departure
burn occurs. Measured gain is exactly 1.000 and independent of longitude:
departing at 0°, 1°, and 37° gives final RAAN differing from the departure
longitude by an identical −0.10406° (the transfer's own J2 nodal regression,
§4.2). In two-body dynamics the match is exact to 5 decimal places.

Consequence: **RAAN costs no propellant.** It is bought with waiting time, and
the wait never exceeds one parking revolution (90.1 min).

This is a geometric consequence of the equatorial choice rather than a result
from any paper. It is worth stating explicitly because it is what makes the
impulsive case structurally different from the low-thrust case, where Apa must
spend a dedicated drift phase to move RAAN.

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

The implemented two-burn phasing (`deployment.plan_phasing`) agrees with the
standard analytic two-impulse cost $2\hat a\,\Delta\theta/(3\Delta t)$ to four
significant figures across $\Delta\theta \in [0.1°, 180°]$.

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

### Feasibility caveat **[M]**

5139 m/s at `Isp` = 320 s needs **402.9 kg of a 500 kg** spacecraft, leaving
97 kg. The mass ratio is 5.14. A single chemical stage with a realistic dry mass
cannot fly this; the runs model a stage, not a satellite. **This must be settled
before any propellant comparison against the low-thrust branch is meaningful** —
the low-thrust case spends 124 kg at `Isp` = 3000 s for the same geometry.

---

## 4. Plan-to-flight corrections (shooting) — **[C]** + **[M]**

Differential correction / shooting is course material **[C]**; Morante also
surveys single and multiple shooting (§6.1–6.2) as the standard transcriptions
**[P]**, so the technique is citable both ways. The *specific corrections* below
are measured here **[M]**.

A patched-two-body plan does not fly as planned. Each correction is obtained by
propagating the transfer under J2 + drag, measuring the miss, and biasing the
aim point (identity Jacobian; converges in ~4 iterations because an apsis target
moves its own apsis nearly one-for-one). `deployment.calibrate_transfer`.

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

## 5. End-to-end result **[M]**

`python -m scenarios.gps_impulsive --mode full --deadline 5` — 24 satellites,
Hohmann, phasing allowed, J2 + drag throughout, 8.8 s runtime.

| Metric | Value |
|---|---|
| Deployment complete | **4.97 days** |
| Worst RAAN error | **0.066°** |
| Worst slot phase error | **0.187°** |
| Δv per satellite | 5148.3 m/s |
| Bare transfer | 5139.4 m/s |
| Overhead for RAAN + phasing | **8.9 m/s (0.17%)** |

Single-satellite accuracy after full calibration: mean altitude error 0.02 km,
e = 1×10⁻⁵, inclination 55.000°, RAAN +0.001°, phase −0.008°. Held for 30 days
after deployment: phase −0.0065°, RAAN +0.0024°.

**Headline for the comparison with low thrust:** impulsive constellation
deployment costs essentially the bare transfer. RAAN is free, and slot phasing
adds under 0.2% even at a 5-day deadline.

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
| Mean vs osculating elements (§4) | Brouwer (1959), *Astronomical Journal*; Kozai (1959) |

Priority: **Edelbaum (1961)** first — it is already in Apa's bibliography, it
covers both propulsion regimes, and it is the source of the phasing formula
whose factor of 2 is unresolved. Vallado second, since it is already a shared
reference across this literature and the codebase.

---

## Open items

1. **Resolve the Apa Eq. (15) factor of 2** against Edelbaum (1961). §2.4.
2. **Settle the mass model.** 97 kg of 500 kg survives at `Isp` = 320 s. Until
   this is fixed the propellant comparison against low thrust is not meaningful.
   §3.
3. **Replace the empirical osculating/mean offset** with a Brouwer mean-element
   transformation, or state explicitly that constellation targets are defined in
   osculating elements at a specified argument of latitude. The current
   `axis_offset` is a single calibrated scalar and assumes the offset is
   constant around the orbit. §4.
4. **No deadline-sweep script in the repo.** The Pareto (2 d → +52 m/s,
   10 d → +0.3 m/s) exists only in ad-hoc runs. This is the natural artifact for
   comparing against low thrust.
5. **Assignment is underexercised.** With satellites evenly spread in parking,
   per-pair costs are nearly identical, so the `linear_sum_assignment` in
   `plan_constellation` has little to choose between. It will matter with a
   realistic injection dispersion.
6. **Launch geometry is idealized.** An equatorial parking orbit is what makes
   RAAN free; a real launch site gives a fixed non-zero inclination and this
   advantage largely disappears. Quantifying that loss is the most important
   sensitivity study not yet run, and it is what makes the comparison with the
   low-thrust drift architecture (§2.5) fair.
