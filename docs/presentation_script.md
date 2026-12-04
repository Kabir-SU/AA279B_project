# AA279B presentation — what to say, slide by slide

For `AA279B Project! (4).pptx`. Every number here is reproducible from the
repository and matches `scenarios/results.md` or `mee/RESULTS.md`.

**The one sentence the talk builds to:**

> **Plan with an optimizer, fly with feedback, and let the deadline pick the engine.**

**Credit, so nobody is misattributed:** the MEE optimizer and its radiation
results (slides 5, 8–10) are Kabir's. The Edelbaum and Ruggiero flights, the
impulsive comparison and the crossover analysis are Colin's. Everything is
flown in the same 7-state ECI propagator.

---

## Still to fix in the deck

| slide | issue | fix |
|---|---|---|
| 12, 13 | Two slides make the same point | Merge them; use the merged bullets below |
| 16 | Placeholder "AAAA" | Use the conclusions and future work below |
| 15 | Image is the older setup (300 km equatorial, 500 kg) | Replace with `scenarios/plots/impulsive_pareto/pareto.png` (the scenario) |
| 12 | Older setup (300 km equatorial) | Delete; its point is covered by the merged slide on the scenario |
| 18 (hidden) | "Apa — normal low thrust planner" implies it validates | Apa is **not** reproduced; Kluever is the validation that holds |
| 7–10, 15 | No text | One caption line each, below |
| 1 | Subtitle "Imagine" | Either finish it or remove it |

---

## Slide by slide

### 1 · Title
Open with the question: *a navigation constellation has to get from one
launch orbit into 24 slots. What should push it there, and how should it be
steered?*

### 3 · Problem statement
- GPS Walker 24/6/1 (6 planes × 4 satellites) from a single LEO parking orbit.
- Three approaches compared on the **same problem**: impulsive (chemical),
  low-thrust with feedback steering (Ruggiero), and orbit-averaged optimal
  control (MEE costates).
- Three things to minimize, which conflict: **time, propellant, radiation**.
- Say up front that MEE and Edelbaum produce **plans** in a simplified
  (orbit-averaged) model, while Ruggiero is **feedback** with no plan. All of
  them are **flown** in the same full propagator. That's where the main
  finding comes from: every plan drifts when flown open loop (Edelbaum in e,
  MEE in a and phase, needing 31–227 m/s of trim), and feedback fixes the shape.

### 4 · Radiation overview
- Inner belt mostly protons, outer mostly electrons.
- **TID** (ionizing dose) damages electronics: MOS/CMOS, insulators.
- **DDD** (displacement damage) damages solar cells, optical sensors and
  bipolar transistors.
- Why it matters for low thrust specifically: a slow spiral spends **weeks**
  inside the belts, while an impulsive transfer crosses them in hours.

### 5 · Low-thrust trajectory optimization (MEE)
- Modified equinoctial elements: no singularity at e = 0 or i = 0, which both
  the LEO start and the GPS target sit near.
- Orbit-averaged dynamics with J2 and cylindrical eclipse. Steering is the
  primer vector û = Aᵀλ / ‖Aᵀλ‖ (5 costates, 6 nodes).
- Solved with SLSQP; exact JAX gradients made it ~8× faster.
- Say plainly: **this produces a plan** in the averaged model.

### 6 · Steering approaches
One line each:
- **MEE:** the optimum, from the Hamiltonian / PMP.
- **Edelbaum:** one yaw angle, closed form, plans in under a second; flown
  open loop.
- **Ruggiero:** feedback. Blends each element's best thrust direction,
  weighted by time-to-go.
- **Impulsive:** Hohmann burns, with any plane change split between them.

### 7 · The scenario
Caption: *500 km, 55° circular parking → GPS Walker 24/6/1 (26,560 km, 55°).
1,200 kg bus, 20 kW, Isp 3,300 s, 0.80 N. J2 and cylindrical eclipse; drag off, to match the MEE base case.*

Say: planes are spread by **waiting in LEO**. J2 turns the node −4.4°/day
there against −0.04°/day at GPS, so waiting costs time but no propellant.

### 8 · MEE: fuel-minimizing *(Kabir)*
Caption: *130.2 kg per satellite, 3,124 kg for all 24; waits of 0–67 days set
the planes.*
- Coasting where thrust is inefficient saves fuel, and lets eccentricity grow
  on the way up (to ~0.27).
- Min-fuel satellites arrive early and sit at GPS, so they collect dose there.

### 9 · MEE: TID-minimizing *(Kabir)*
Caption: *The fuel–dose trade has a sharp knee: −11% dose for +0.4 kg.
Going to −26% costs ~+100 kg.*
- How min-dose flies: it raises inclination while low to slow regression,
  crosses the inner belt at full thrust, then parks near 12,000 km between
  the belts.

### 10 · MEE: DDD-minimizing *(Kabir)*
Caption: *The transfer costs the solar arrays ~13% of their power, about 8 of
their 12 design years.*
- **Minimizing TID does not protect the arrays.** It cuts TID by 26% but
  leaves array power unchanged (0.870 vs 0.871). Cell damage comes from 4–30
  MeV protons that pass through the cover glass, so DDD needs its own objective.
- Assuming constant power overstates the impulse delivered by 6–8%.

### 11 · Ruggiero, full constellation
- Each satellite waits the first-order J2 time (0–69 days) for its plane,
  then Ruggiero raises it.
- **All 24 reach the right orbit shape:** e ≈ 3×10⁻⁴, i = 55.000°.
- **3,345 kg total:** +7% over the MEE optimum's 3,124 kg.
- **But planes miss by up to 31°**, and in-plane phase isn't controlled. The
  first-order wait assumes every satellite flies an identical transfer. They
  don't: departing later changes the eclipse geometry, the transfer, and so
  the J2 drift. That's why the MEE optimizer re-solves each wait.

### 12 + 13 (merged) · Open loop vs. feedback: Edelbaum vs. Ruggiero (the scenario)
Keep the `gps_compare` GIF. Delete the old slide 12 (older setup).
- **Target:** the slot's orbit, whose plane turns slowly under J2.
- **Edelbaum, open loop:** right plane (0.4° off), **wrong shape** (e = 0.048,
  110 km high).
  - **Why:** it plans with only the **average** sunlit fraction. It slows the
    climb by the eclipse fraction but doesn't know *where* the shadow is, so
    the thrust is lopsided every orbit and e builds up uncorrected.
- **Ruggiero, feedback:** **right shape** (e = 3×10⁻⁴), arrives day 74.3 on
  140.7 kg (+7% over the Edelbaum plan), but **wrong plane** (15° off).
  - **Why:** it climbs 5 days slower than the plan, spends longer low where J2
    turns the plane fastest, and ends up behind the target plane.
- **Each gets half the job right.** Shape *and* plane together need feedback
  that also tracks the plan's timing.

### 14 · Impulsive comparison (single satellite)
- Hohmann, two-body: **3.37 km/s in 3 hours**, 790 kg of a 1,200 kg bus at
  Isp 320 s.
- Crossover at equal delivered payload (653 kg):
  - **< 26 days:** low thrust is infeasible. The power system needed to
    arrive in time outweighs everything it could carry.
  - **26–38 days:** impulsive is lighter.
  - **> 38 days:** low thrust is lighter, **3× by 240 days**.
- **Δv is the wrong currency:** impulsive needs *less* Δv than low thrust
  (3.37 vs ~3.7–4.0 km/s), but **6×** the propellant, because 320 s is a
  tenth of 3,300 s.
- Say the caveat: this is **coplanar**. A plane change costs low thrust ~3×
  more than impulsive, so these deadlines are the best case for low thrust.

### 15 · Impulsive comparison, constellation (the scenario)
Replace the image with `scenarios/plots/impulsive_pareto/pareto.png`. Talk about
the **red** curves (the scenario); the grey Cape curves can be cropped or ignored.
Caption: *Impulsive deployment of all 24 slots from 500 km, 55°: Δv per
satellite against the deadline.*
- With a long deadline, impulsive is cheap: **3.38 km/s per satellite**
  (a coplanar Hohmann). It waits **~69 days** in LEO for J2 to turn each
  satellite's node into its plane, the same wait low thrust uses.
- Shorten the deadline and the planes have to be changed with Δv instead.
- **Below ~45 days it can't be done at all:** the worst satellite needs
  ~7.2 km/s, above the 7.0 km/s a single Isp-320 stage can deliver at any size.
- **So impulsive is fast for one satellite (3 hours), not for a constellation:**
  setting up six planes from one launch still costs ~70 days, or a lot of Δv.

---

## 16 · Conclusions and future work — paste-ready

**Conclusions**
1. **Planning:** Edelbaum lands within ~1% of the MEE optimum for minimum
   time, in under a second. The optimizer earns its cost through coasting,
   slot targeting and the fuel-vs-dose trade (−11% dose for +0.4 kg).
2. **Flying:** every open-loop plan drifts. Edelbaum misses (e = 0.048 on
   the scenario), the MEE replay needs 31–227 m/s of trim, and even the
   Hohmann lands 165 km low on GEO. Feedback fixes the shape for ~7% more
   propellant, but not the plane (15° off for one satellite, up to 31° for
   the shell).
3. **Architecture:** low thrust is infeasible below ~26 days and lighter
   beyond ~38 days, 3× by 240 days. Δv is the wrong currency: impulsive
   needs less Δv but 6× the propellant.
4. **Radiation:** the transfer costs the arrays ~13% of their power, and
   minimizing dose does not protect them.

**Future work**
- **Closed-loop tracking of the MEE plan:** feedback that follows the
  optimized trajectory over time, to get both shape *and* plane.
- **A plane-change case** (Cape 28.5° start): coplanar flatters low thrust.
- **Power degradation inside the dynamics**, not post hoc.
- **The full impulsive constellation** on the scenario, deadline by deadline.

**Closing line:**

> Plan with an optimizer, fly with feedback, and let the deadline pick the engine.

---

## Backup slides (hidden) — corrected text

### 17 · Results for the shared scenario
*500 km, 55° → GPS, 1,200 kg bus:*

| method | time | propellant | Δv |
|---|---|---|---|
| MEE optimizer, min-time (plan) | 69.6 d | 132.0 kg | 3.77 km/s |
| MEE optimizer, min-fuel (plan) | 174 d horizon (T_ops) | 130.2 kg | 3.72 km/s |
| Edelbaum (plan) | 69.3 d | 130.9 kg | 3.74 km/s |
| Ruggiero (flown) | 74.3 d | 140.7 kg | 4.04 km/s |
| Impulsive Hohmann (plan) | 3 h | 790 kg | 3.37 km/s |

### 18 · Validation — replace the current text
- **Kluever Case A** (classical costate optimizer): 204.6 d against the
  paper's 199.0 d; Δv 5.89 vs 5.68 km/s. Within 4%, conservative on every number.
- **Apa test case 1** (the Edelbaum / Algorithm 1 planner): runs end to end
  but **does not reproduce** the paper's numbers.
- **MEE package:** verification gates G1–G8 pass (Gauss matrix, J2, drag and
  eclipse against finite differences and the ECI propagator).
- Agreement shows the code matches the method, not that the model matches reality.

### 19 · Steering laws comparison
- **Impulsive:** fastest, but 6× the propellant.
- **Edelbaum:** plans in under a second, ~1% from the optimum; drifts in e
  when flown open loop.
- **Ruggiero:** arrives, ~7% over the optimum; doesn't control RAAN or phase.
- **MEE costate:** the optimum, plus the fuel-vs-dose trade; a plan, not a flight.

---

## Likely questions

**Why doesn't Ruggiero target RAAN?**
Changing the node with thrust is extremely expensive, and it competes with
inclination for the same out-of-plane thrust: when we tried steering the
node, the inclination change collapsed. RAAN comes from J2 waits
and launch timing instead: free in propellant, paid in time.

**Why does Ruggiero still miss the plane?**
The node ends wherever the altitude history takes it. Ruggiero climbs on its
own schedule, slower than the plan, so it spends longer low and drifts further.
The fix is timing: re-time the wait for the flown transfer, or track the plan.

**Why 653 kg of payload?**
It's what the scenario's own 1,200 kg / 20 kW bus delivers once you subtract
propellant, the power system (20 kg/kW) and tanks. Both curves scale linearly
with payload, so **the 26- and 38-day thresholds don't depend on it**; it only
sets the y-axis.

**Isn't impulsive unfairly penalized?**
If anything it's favoured. It's compared at equal delivered payload with
standard stage inert mass, and this scenario has no plane change, which would
hurt low thrust far more.

**Why do your eccentricity curves look noisy and his look smooth?**
His are orbit-averaged (mean elements). Ours are the real orbit-by-orbit
values from the propagator. Same physics, different quantity plotted.

**Is the MEE result flown?**
It's a plan in the averaged model. Replayed open loop in the full propagator,
it lands within ~4% in semi-major axis and 2° in RAAN, needing 31–227 m/s of
trim to clean up. Closed-loop tracking is future work.

**Why is low thrust infeasible below 26 days?**
To arrive sooner it needs more thrust, which means more power, which means a
heavier power system. Below 26 days the power system needed outweighs
everything the vehicle could carry, at any size.

---

## Numbers to have ready

| | |
|---|---|
| Scenario | 500 km, 55° → 26,560 km radius, 55°; 1,200 kg, 0.80 N, Isp 3,300 s, 20 kW |
| LEO vs GPS nodal regression | −4.4°/day vs −0.04°/day |
| MEE min-fuel | 130.2 kg/sat, 3,124 kg total |
| MEE knee / min-dose | −11% dose for +0.4 kg / −26% dose for ~+100 kg |
| Array power lost in transfer | ~13% (≈ 8 of 12 design years) |
| Ruggiero, full shell | 3,345 kg (+7%), e ≈ 3×10⁻⁴, planes off up to 31° |
| Edelbaum vs Ruggiero, one satellite | e 0.048 / plane 0.4° vs e 3×10⁻⁴ / plane 15° |
| Hohmann | 3.37 km/s, 3 h, 790 kg of 1,200 |
| Crossover | infeasible < 26 d · impulsive lighter 26–38 d · low thrust lighter > 38 d (3× by 240 d) |
| Kluever Case A | 204.6 d vs 199.0 d, within 4% |

---

## Citations (main papers)

1. T. N. Edelbaum, "Propulsion Requirements for Controllable Satellites," *ARS Journal* 31(8), 1079–1089, 1961.
2. C. A. Kluever, "Using Edelbaum's Method to Compute Low-Thrust Transfers with Earth-Shadow Eclipses," *J. Guidance, Control, and Dynamics* 34(1), 300–303, 2011.
3. R. Apa, J. Hudson, M. Romano, "Low-Thrust Propulsion and Drift Orbit Optimization for Multi-Client Servicing Missions in Low Earth Orbit," *J. Astronautical Sciences* 73:36, 2026.
4. A. Ruggiero, P. Pergola, S. Marcuccio, M. Andrenucci, "Low-Thrust Maneuvers for the Efficient Correction of Orbital Elements," IEPC-2011-102, 2011.
5. Shannon, orbit-averaged MEE low-thrust optimization, *J. Astronautical Sciences* 71:48, 2024. **← full title and authors from Kabir**
6. F. F. Badavi, *Acta Astronautica* 83, 18–26, 2013 (radiation dose vs altitude). **← title from Kabir**

Entries 1–4 are verified against the PDFs and the repo's docs. 5 and 6 are Kabir's sources and the repo cites them only by journal and volume.
put 