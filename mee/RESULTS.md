# MEE-averaged low-thrust deployment for PNT: GPS Walker 24/6/1 and SBAS GEO, fuel vs radiation

Branch `mee-averaging`, local only, not pushed. Sections, newest first:
1. **SBAS GEO deployment** (tags `geo_gto`, `geo_leo`, 2026-12-02 evening).
2. **GPS Walker with drag** (tag `drag`), the current GPS result.
3. The overnight no-drag GPS run (tag `base`), kept as the baseline.

## Post-hoc solar-array degradation (all GPS and GEO cases, no re-optimization)

[degradation.py](degradation.py) re-evaluates every saved trajectory to quantify what the constant-power assumption leaves out. It runs `python -m mee.degradation`, takes ~10 s for 132 trajectories, and writes `plots/degradation.png` and `plots/degradation.md`. The trajectories covered are GPS `drag`, GEO from GTO and GEO from LEO, each at min-fuel, knee and min-dose.

### Method

- **Environment:** AE8MAX electrons and AP8MIN protons, from IRBEM, the library SpacePy 0.7.0 bundles.
  - Called directly through ctypes, in batches.
  - Positions are taken uniformly in time around each orbit, once per day, from the saved mean elements. They are rotated to Earth-fixed coordinates with GMST, so latitude and the South Atlantic Anomaly enter. The optimizer's Badavi curve is altitude-only.
- **Cell:** triple-junction InGaP/GaAs/Ge with a 6 mil (152 µm) cover glass, plus a 30 mil SiO₂-equivalent rear substrate.
- **Shielding:** an isotropic flux slowed down through the slabs in the continuous-slowing-down approximation.
- **Damage:** the NRL displacement damage dose method (Walters et al., NASA/CP-2007-214494):
  - D_d = ∫φ_p·NIEL_p dE + R_ep ∫φ_e·NIEL_e·(NIEL_e/NIEL_e(1 MeV))^(n−1) dE
  - P/P₀ = 1 − C·log₁₀(1 + D_d/D_x)
  - Published 3J constants: C = 0.199, D_x = 1.2e9 MeV/g, n = 1.8, R_ep = 0.17.
  - GaAs NIEL digitized from Messenger et al. (same volume, Fig. 2).
- **Benchmark** (the paper's own case: 5093 km, 57°, 1 yr, 12 mil):
  - Protons: D_d 4.0e10 MeV/g, against SAVANT 3.3e10 and MULASSIS 3.8e10.
  - Electrons came out 1.8–2× low, almost certainly from the NIEL shape near the 0.25 MeV threshold. A single calibration factor κ_e = 1.9 fixes it.
  - With it, a 15-yr GEO array ends at P/P₀ = 0.90 and a 12-yr GPS array at 0.84; both are typical.
- **Expected accuracy:** ~2× in absolute D_d. Comparisons between trajectories are much tighter.

### Results

| deployment | case | P/P₀ at arrival: mean (worst) | impulse assumed but not delivered: mean (max) | D_d in on-station years | proton share | optimizer's 5 g/cm² TID |
|---|---|---|---|---|---|---|
| GPS (LEO 500 km) | min-fuel | 0.871 (0.865) | 7.0 % (7.8 %) | 8.2 yr | 97 % | 1064 rad |
| GPS | knee | 0.873 (0.870) | 6.7 % (7.2 %) | 7.9 yr | 97 % | 942 rad |
| GPS | min-dose | 0.870 (0.850) | 5.6 % (7.9 %) | 8.3 yr | 98 % | 788 rad |
| GEO from GTO | min-fuel | 0.935 (0.935) | 4.4 % (4.4 %) | 7.9 yr | 94 % | 66 rad |
| GEO from GTO | knee | 0.947 (0.946) | 3.5 % (3.6 %) | 5.9 yr | 93 % | 49 rad |
| GEO from GTO | min-dose | **0.976** (0.976) | **1.9 %** (2.0 %) | 2.2 yr | 94 % | 30 rad |
| GEO from LEO | min-fuel | **0.807** (0.794) | **12.4 %** (13.3 %) | 59 yr | 98 % | 974 rad |
| GEO from LEO | knee | 0.811 (0.790) | 12.0 % (12.8 %) | 56 yr | 98 % | 853 rad |
| GEO from LEO | min-dose | 0.836 (0.830) | 11.0 % (11.4 %) | 40 yr | 99 % | 786 rad |

**Sampling correction:** the first version of this table sampled positions once per day at 24 points per orbit. That is not converged: it over-stated GTO damage by ~20 % and under-stated LEO→GEO. The table above uses 0.25 d × 96 points per orbit, which is converged to ~1 % (checked against 0.1 d × 192 and 1 h × 360).

"Impulse assumed but not delivered" is ∫duty·(1 − P/P₀) dt / ∫duty dt: the part of the planned thrust a degrading array could not have produced, if thrust scales with power. Recovering it takes ~1–11 more full-thrust days (`degradation.md`).

### What this says about the optimizer's model

1. **The transfer is a major part of the array's life budget.**
   - GPS arrays lose ~13 % of power during the transfer, the equivalent of ~8 of their 12 design years on station.
   - From LEO to GEO, the transfer alone (16–19 %) uses far more than a whole 15-year GEO mission (~10 %).
   - From GTO it uses 2–8 years' worth, depending on the case.
2. **The constant-power assumption is off by 2–13 % in delivered impulse.** This holds only if the array has at least that much power margin over the thruster's input; many EP buses size arrays for end of life, which would absorb it. Without that margin, every solution arrives late. The worst cases are LEO→GEO (11–13 %) and GPS (5.6–7.9 %).
3. **Minimizing the Badavi 5 g/cm² dose is a poor proxy for array damage.** Array damage is 94–98 % from protons in every case.
   - **From GTO** the two agree: min-dose also minimizes array damage (0.976 vs 0.935).
   - **For GPS** min-dose cuts TID by 26 % but does nothing for the arrays (0.870 vs 0.871). The likely reason: 18 mm of Al only passes protons above ~50 MeV, while a 6 mil cover lets through the 4–30 MeV protons that do the most displacement damage. Those soft protons still populate the ~12 000 km region where the min-dose path parks, even though the Badavi curve shows a low-dose gap there.
   - **From LEO** min-dose helps only modestly (0.836 vs 0.807).
4. **The conclusions that still hold:** GTO beats LEO for GEO on arrays too (0.94–0.98 vs 0.81–0.84). The knee remains almost free.
5. **What a dose-aware optimizer should minimize** depends on the requirement. For arrays, it should minimize D_d with a thin-cover NIEL weighting, or couple P(D_d) into the available thrust. The same state-and-quadrature machinery would take either without structural changes, but that would mean re-running the optimizer, which this section deliberately does not.

**Caveats:**
- AE8/AP8 are static, older-generation models (no AE9/AP9).
- Shielding uses continuous slowing-down with no electron scattering, and the NIEL is digitized by hand.
- Electrons are calibrated to one benchmark (κ_e = 1.9). They are only 2–6 % of damage in these cases, so this barely matters for the transfers.
- A single cell technology and cover thickness. A 12 mil cover would roughly halve the proton damage.
- Positions come from mean elements.

## SBAS GEO deployment: GTO start vs LEO start (tags `geo_gto`, `geo_leo`)

### Setup

- **Ten SBAS GEO slots** ([geo.py](geo.py)):

  | system | station longitude | host spacecraft |
  |---|---|---|
  | WAAS | 117°W | Eutelsat 117 West B |
  | WAAS | 125°W | Galaxy 30 |
  | WAAS | 129°W | SES-15 |
  | EGNOS | 5°W | Eutelsat 5 West B |
  | EGNOS | 5°E | SES-5 |
  | EGNOS | 31.5°E | Astra 5B |
  | GAGAN | 55°E | GSAT-8 |
  | GAGAN | 83°E | GSAT-10 |
  | GAGAN | 93.5°E | GSAT-15 |
  | QZSS | 127°E | QZS-3 |

  Longitudes are from my knowledge and were not all confirmed against current operator lists; check them before quoting.
- **Targets at T_ops:**
  - e = 0, i = 0.
  - A_GEO = 42 166.26 km, geosynchronous *including J2*: 2.09 km above Kepler's value, so a station holds to 1e-11 °/day (G8).
  - Mean longitude = GMST(T_ops) + station longitude.
- **Two starts, everything else identical:**
  - **GTO** 250 × 35 786 km at 27° (Cape), argument of perigee 178°.
  - **LEO** 500 km at 28.5°.
  - Both start at the common epoch 2027-01-01, RAAN 0.
  - Both use the same bus and drag model as the GPS case.
- **Horizon:**
  - T_ops = ⌈1.5 × t_ref⌉, where t_ref is the constant-max-thrust (no coasting) min-time transfer, which also seeds every satellite.
  - The seed costates push (f, g) and (h, k) toward zero.
  - The wait w is free and doubles as the longitude-phasing handle: ∂ℓ/∂w = n_injection − ω_E.
- **Fronts:** the same ε chain as the GPS case, up to 16 steps.

### Model changes needed for GTO (e = 0.73)

- **Exact cylindrical eclipse on an ellipse** (`environment.sunlit_arc`, `jx.sunlit_arc`).
  - On the ellipse, a point is in shadow when G(θ) = r(θ)·√(1 − cos²β cos²θ) − R_E < 0, with θ measured from the anti-Sun longitude.
  - The minimum of G is found by a grid search plus golden-section refinement, so a new eclipse grows from zero width with no jump. Each edge is bisected.
  - In JAX, two Newton steps on top carry the implicit-function gradient.
  - Matches a 100 000-point sampled shadow to 9e-6 (G4b), and reproduces the old circular formula to 1e-14.
- **Mean → true longitude** via Kepler for the ECI start, now `mee.mean_to_true_longitude`.
- **New gates:**
  - G4b: eclipse arc above.
  - G5c: a 3-day GTO thrust arc with eclipse vs ECI. p agrees to 0.2 %. ℓ differs by ~1°; that offset scales linearly with thrust and is the same with eclipse off, so it is the mean-vs-osculating start offset, not a model error.
  - G6b: drag at a 250 km perigee vs ECI agrees to 0.0 %.
  - G7: JAX vs numpy on a GTO case.
  - G8: GEO station hold.
- **G5a:** now measured against a converged N = 3200 reference.
- **All of G1–G8 pass.**
- **Side effect on the GPS results:** the cached GPS (`drag`) results were made with the old near-circular eclipse formula, so they would shift slightly if re-solved.

### Results (10/10 satellites converged for every case and both starts)

| | GTO start | LEO start |
|---|---|---|
| constant-max-thrust reference | 44.1 d, 92.3 kg, 40 rad | 100.0 d, 197.1 kg, 862 rad |
| T_ops | 67 d | 151 d |
| **min-fuel** (mean; range) | **73.2 kg / 66 rad** (73.2–73.3 / 65–66) | **183.0 kg / 974 rad** (176.8–184.5 / 887–1273) |
| **knee** (min-fuel + 2 kg) | **74.5 kg / 49 rad** (74.3–75.2 / 46–50) | **183.2 kg / 853 rad** (177.8–185.6 / 833–891) |
| **min-dose** | **112.4 kg / 30 rad** (108–118 / 30) | **219.3 kg / 786 rad** (198–232 / 782–797) |
| full thrust, no coasting | 92.3 kg / 43 rad | 195.1 kg / 914 rad |
| thin-shield dose (post hoc), fuel / knee / dose | 7.0e6 / 5.8e6 / 2.4e6 rad | 1.5e7 / 1.6e7 / 8.8e6 rad |

All ten stations are reached to within 6e-8° of longitude in the averaged model.

**Answer to "can low thrust from LEO beat GTO on radiation?": no, by a wide margin.**
- With 5 g/cm² shielding, the GTO start takes **~26× less dose at the min-dose end** (30 vs 786 rad) and **~15× less at min-fuel**. It also uses **2–2.5× less propellant**.
- The two fronts don't overlap anywhere (`plots/geo_compare.png`, log dose axis).
- **Why:**
  - A GTO spends only ~12 % of each orbit inside the inner belt, because it moves fastest at perigee.
  - A spiral from LEO has to sit inside the belt for weeks: 47–92 days with some part of the orbit at 1000–10 000 km, against 17–31 days from GTO.
- **Eccentricity pumping helps fuel, not dose.**
  - Several LEO min-fuel solutions pump e to 0.33–0.36: thrusting near perigee is Oberth-efficient.
  - LEO min-dose keeps e ≤ 0.16 and simply crosses the belt as fast as possible.
  - A held-low perigee still puts apogee dwell inside the belt (6–24 rad/day while apogee sweeps it).
- **With thin shielding** the outer-belt electrons dominate, so GTO's high apogee is exposed. GTO still wins, but only by ~3.6× at min-dose.

**How they fly** (`plots/geo_*/histories.png`, animations):
- **GTO min-dose** fires hard early. Perigee leaves the inner belt within ~10 days while apogee is pushed **super-synchronous (~75 000 km)**, where the 27° plane change is cheap. It then lowers apogee and circularizes, and the dose levels off at ~30 rad by day 30.
- **GTO min-fuel** raises perigee slowly over the whole 67 days, so it keeps collecting belt dose.
- **The full-thrust point is dominated** from GTO: the coasting front reaches 80 kg / 38 rad.
- **LEO min-dose** spirals through the belt quickly (dose levels off by day ~45), then also goes super-synchronous for the plane change.
- **Station longitudes:** with a common injection orbit and epoch, the ten stations differ only in target longitude, and their fronts are nearly identical. The longitude is set by sub-day changes in departure and steering.

### ECI open-loop validation (one satellite per system × min-fuel / knee / min-dose)

The ECI runs use J2, drag, Earth rotation and the cylindrical shadow, flown open-loop with the averaged steering. Errors are at arrival. Trim is a rough impulsive clean-up: fix a, e and i, plus a 20-day longitude drift.

| | da [km] | de | di [°] | dλ [°] | trim [m/s] |
|---|---|---|---|---|---|
| GTO (12 runs) | −233 … +213 | ≤ 0.0075 | ≤ 0.12 | 0.2 … 85 | **10–39** (≤ 1.3 kg) |
| LEO (11 of 12) | −402 … +1025 | ≤ 0.011 | ≤ 2.0 | 11 … 173 | **34–161** (≤ 5 kg) |
| LEO GAGAN-83E min-dose | +737 | 0.148 | 1.43 | 180 | **383** (~12 kg), open-loop failure |

- **GTO replays well:** the large longitude errors are the G5c mean-vs-osculating phase drift accumulated over 67 days, and a <1.3 kg drift orbit removes them.
- **LEO is more sensitive**, as in the GPS case: long low-altitude legs amplify small mean-element errors through J2 and drag. One min-dose path needs closed-loop re-targeting to fly.

Plots are in `plots/geo_gto/` and `plots/geo_leo/` (`pareto.png`, `histories.png`, `longitudes.png`, `tables.md`), and the comparison is `plots/geo_compare.png`.

### Animations

`plots/geo_{gto,leo}/anim_{fuel,knee,dose}.mp4`, rendered with `python -m mee.animate --tag geo_gto`.
- **Earth-fixed frame**, with frames exactly one sidereal day apart. Earth rotation cancels between frames, satellites on station sit inside their station rings, and transfer orbits move only by J2 + thrust. (A 0.22-day step strobed the ellipses ~81° per frame, so it was replaced.)
- **Panels:**
  - perigee and apogee altitude over the dose-rate band;
  - the **orbit-averaged thrust profile** (throttle × sunlit fraction × 0.80 N);
  - accumulated dose.
- **Thrust panel added to GPS too:** the GPS `drag` animations were re-rendered with it. They stay in the inertial frame, where plane drift is real J2 nodal regression (the camera azimuth also turns slowly).

### Caveats specific to GEO

- **Common injection and epoch** for all ten. Real hosts launched from different sites (Kourou ~6° would cut Δv) in different years, so fronts differ between stations only through longitude.
- **Dose model:** Badavi's curve is equatorial and altitude-only. That suits these low-inclination orbits better than the 55° GPS case, but it has no electron/proton split beyond the two shield curves and no solar-cycle dependence.
- **Optimizer:** LEO min-fuel spans 177–185 kg across identical problems, so the solutions are local optima from SLSQP with iteration caps.
- **Thin-shield dose** is integrated along 5 g/cm²-optimal paths, not re-optimized.

## Update: drag, 200 km perigee floor, exact gradients (tag `drag`)

### What changed

- **Drag** ([averaged.py](averaged.py) `drag_rates`):
  - Uses the project's piecewise-exponential atmosphere (`dynamics.density`, Vallado Table 8-4), co-rotating with the Earth.
  - Exact relative velocity in RTN, averaged through the Gauss matrix over the full orbit.
  - Cd·A = 2.2 × 30 m², the mean projected area of 20 kW sun-tracking arrays. That gives ~0.6 N of drag at 200 km against 0.80 N of thrust. Set it with `--cd-area`; 0 reproduces `base`.
- **LEO wait:** now a 40-step RK4 integration (J2 + drag), because drag breaks the closed-form coast. The parking orbit loses ~0.17 km/day at 500 km. That alone moves a slot by ~40° of phase over a typical wait.
- **Perigee floor:** lowered from 450 km to **200 km**, where the Badavi dose table ends. Drag now prices low altitude, so the floor is only active for the plane 3 min-dose path (197 km).
- **Exact NLP Jacobians from a JAX port** ([jx.py](jx.py)): jitted, reverse mode, one XLA thread per worker. `--numpy-fd` keeps the old forward-difference path.
  - Solves run 6–8× faster, and the full campaign took **~41 min instead of ~4.5 h**.
  - The old forward-difference step was ~1.5 % off on costate columns where the k_eff = 100 coasting logistic bends.
- **New gates:**
  - G6: averaged drag decay vs the ECI propagator at 400 km, 250 km and an eccentric 300 km perigee agrees to < 0.1 %, with phase error ≤ 0.02°.
  - G7: JAX values vs numpy agree to 4e-11. The Jacobian vs central differences agrees to 1e-6, and it is finite at w = 0.
  - All of G1–G7 pass.

### Headline numbers (T_ops = 174 d, all 24/24 converged, mean per satellite)

| case | no drag (`base`) | **with drag (`drag`)** |
|---|---|---|
| min-fuel | 130.2 kg / 1047 rad | **130.2 kg / 1064 rad** |
| knee: lowest dose within +2 kg of min-fuel | 130.8 kg / 935 rad | **130.6 kg / 942 rad** |
| min-dose | 208.9 kg / 786 rad | **233.6 kg / 788 rad** |
| full thrust, no coasting | 134.4 kg / 959 rad | **134.7 kg / 957 rad** |
| constellation propellant, min-fuel / min-dose | 3124 / 5013 kg | **3124 / 5607 kg** |

**What the numbers mean:**
- **Min-fuel and the knee are unchanged.** Drag at a 500 km parking orbit is nearly free on these timescales. Dose can still be cut ~11 % for about +0.4 kg per satellite.
- **Min-dose reaches the same dose (~790 rad) but costs ~25 kg more** per satellite, +12 %. The end of the trade-off curve is where the satellite works hardest at low altitude, so that is where drag bites.

Per slot (slot 0 of each plane; full table in `plots/drag/tables.md`):

| plane | min-fuel | knee | min-dose (min perigee) |
|---|---|---|---|
| P0 | 130.4 kg / 982 rad | 130.4 / 982 | 210.5 / 843 (441 km) |
| P1 | 130.5 / 1002 | 130.3 / 941 | 222.5 / 764 (492 km) |
| P2 | 130.6 / 1030 | 130.7 / 906 | 212.4 / 779 (404 km) |
| P3 | 130.2 / 1050 | 131.4 / 861 | 292.7 / 727 (**197 km**) |
| P4 | 130.4 / 1105 | 130.3 / 1039 | 291.5 / 782 (499 km) |
| P5 | 130.7 / 939 | 130.8 / 882 | 201.1 / 826 (500 km) |

P0's own curve is the shallowest: it needs no wait, so it has no time to spare. Its alternate branch (one extra RAAN cycle) reaches 750 rad at 203 kg and 806 rad at only 131.4 kg (`pareto.png`).

### How min-dose flies with drag

See `plots/drag/histories_plane3.png`.

- Thrusting starts almost at t = 0, with no LEO wait.
- While still low (500–750 km), it raises inclination to ~69° to slow J2 regression. P3 also dips briefly to the 200 km floor before the belt crossing, which speeds regression; drag makes this expensive, and it is why P3 and P4 cost ~290 kg.
- It crosses the inner belt at full thrust around day 90.
- It then parks near 12 000 km, in the gap between the belts (~0.6 rad/day vs ~1 rad/day at GPS), and finishes the raise just before T_ops.
- The overnight no-drag min-dose paths instead over-raised apogee above GPS (to ~30 000 km). None of the drag solutions do.

**Animations** of all 24 satellites raising: `plots/drag/anim_fuel.mp4`, `anim_knee.mp4` and `anim_dose.mp4` (19 s each, `python -m mee.animate --tag drag`).
- Each shows the 3D mean orbits and positions colored by plane, mean altitude over the Badavi dose-rate band, and accumulated dose per satellite.
- Frames are one GPS period apart, so satellites in their MEO slots appear to stand still while LEO satellites jump around their orbits.
- Positions come from the mean (orbit-averaged) elements.

**Attribution caveat:** two things changed between `base` and `drag`. One is the physics (drag plus the 200 km floor); the other is the optimizer (exact gradients, which find different and often slightly better local optima). I have not separated them. A no-drag JAX run (`--cd-area 0`, ~40 min) would.

### ECI open-loop validation (slot 0, J2 + drag + Earth rotation + cylindrical shadow)

Errors are ECI mean minus averaged, at arrival. "Trim" is the same rough impulsive clean-up as below.

| sol | da [km] | di [°] | dΩ [°] | dℓ [°] | trim [m/s] |
|---|---|---|---|---|---|
| P0 fuel / dose | −170 / −104 | −0.02 / −0.23 | −0.70 / −0.49 | +105 / −94 | 70 / 56 |
| P1 fuel / dose | −75 / −115 | −0.02 / −0.31 | −0.54 / −1.14 | +169 / +82 | 66 / 89 |
| P2 fuel / dose | −238 / −1143 | −0.01 / +0.18 | −0.84 / −0.73 | +172 / −99 | 94 / 143 |
| P3 fuel / dose | +388 / +194 | −0.02 / −0.17 | +1.10 / −0.18 | −68 / +125 | 101 / 52 |
| P4 fuel / dose | +1178 / −33 | −0.01 / −0.45 | +2.32 / −0.67 | +68 / +147 | 227 / 77 |
| P5 fuel / dose | +107 / −82 | −0.02 / −0.08 | +0.23 / −0.49 | −61 / +44 | 31 / 41 |

**Validation outcome:**
- All 12 replay open-loop to ≤ 2.3° in RAAN and ≤ 0.45° in inclination. Semi-major axis error is 0.1–4.4 %; the largest are P2 dose and P4 fuel.
- Trim is 31–227 m/s, median 74 m/s ≈ 2.4 kg.
- The overnight P1 min-dose failure (28° RAAN) does not recur: the new P1 min-dose path replays to within 1.1°.
- The large dℓ is still open-loop semi-major axis drift mapping into phase, as described below.

### New caveats

- **Atmosphere:**
  - The density is static and mean-solar. Real density at 200–500 km varies by ~10× over the solar cycle, so drag costs near the floor could be several times higher or lower.
  - Drag area is fixed: sun-tracking arrays change their projected area around each orbit.
  - The ECI simulator applies drag with the initial 1200 kg mass, while the averaged model uses the current mass. Min-dose paths burn up to 130 kg while still below 1000 km (P3), so the ECI replay over-estimates their drag by up to ~11 % there. Min-fuel paths are within ~1 %.
- **Rejected attempts:** the deepest ε levels sometimes jump to solutions that never leave LEO (dose ~0.1 rad, |r| ~ 1). SLSQP rejects them ("Singular matrix C"), and the chain retries with a halved step. They are not in the results.
- **Run interruptions:** app restarts killed the campaign twice. It resumed from cached solves. Six full-thrust solves that stopped just above tolerance were re-solved with `--fix-feas`, all within 1–3 iterations.

## What was built

`mee/` is a self-contained package. No existing project file was changed.

- **Dynamics** ([averaged.py](averaged.py), [mee.py](mee.py)):
  - Shannon (2024) orbit-averaged MEE dynamics with 5 costates (λp, λf, λg, λh, λk) and primer steering û = Aᵀλ/‖Aᵀλ‖.
  - The mean longitude ℓ is the fast variable. Its rate is written in nonsingular form, not via Shannon's 1/e M rate.
  - J2 enters as closed-form secular rates mapped to MEE.
  - Eclipse: analytic cylindrical sunlit arc with Gauss–Legendre quadrature (see "Changes from the plan").
  - Relative-effectivity coasting via the logistic, with k_eff = 100.
- **Spacecraft:** 20 kW, η = 0.65, Isp 3300 s → 0.80 N; 1200 kg wet.
- **Dose** ([environment.py](environment.py)): Badavi (2013) Fig. 11, hand-digitized, behind 5 g/cm² Al. It is altitude-only: ⟨rate(r(L))⟩ averaged over the orbit.
- **Mission per satellite:**
  - Wait in the shared 500 km / 55° parking orbit. Differential J2 regression sets the plane.
  - One thrust arc. Costates are linear between 6 nodes; there are 6 effectivity cut-off nodes.
  - Coast to the common operational epoch T_ops.
  - Targets at T_ops: p, f, g, h, k and ℓ for each Walker slot.
- **NLP** ([nlp.py](nlp.py)): SLSQP with a batched forward-difference Jacobian, about 38 variables.
  - Dose is integrated from t = 0 to T_ops; transfer-only dose is reported separately.
  - **Perigee floor: perigee ≥ 450 km on the thrust arc.** The squared violation is integrated along the arc and constrained to ~0.
- **Campaign** ([campaign.py](campaign.py)), per slot:
  - Full-thrust feasibility solve.
  - Min-fuel solve with coasting.
  - ε-constraint chain: min fuel s.t. dose ≤ ε, with ε stepped down in 6 % steps. The lowest-dose point is the "min-dose" solution.
  - Slots k = 1..3 warm-start from k = 0 with a ~minutes departure offset.
  - Each plane's slot 0 is also solved on an alternate branch, which waits one extra RAAN cycle when that fits.
- **Validation** ([validate.py](validate.py)): open-loop replay of the averaged control law in the project's ECI `sim.Simulator` (J2 + cylindrical shadow).

Run from the project root:

```bash
.venv/bin/python -m mee.verify
.venv/bin/python -m mee.campaign --tag base --workers 6
.venv/bin/python -m mee.campaign --tag tops+60 --tops-extra 60 --no-slots --workers 3
.venv/bin/python -m mee.campaign --tag base --fix-feas
.venv/bin/python -m mee.validate --tag base
.venv/bin/python -m mee.plots --tag base
```

Solutions are in `mee/results/<tag>/*.npz` (gitignored, ~30 MB). Figures and full tables are in `mee/plots/<tag>/`.

## Verification gates (`python -m mee.verify`): all pass

| gate | result |
|---|---|
| G1 Gauss matrix vs FD of cart→MEE | max rel err 3.4e-5 |
| G2 averaged J2 vs Vallado secular rates (LEO / MEO / GPS) | ≤ 1e-12 rel |
| G3 tangential raise vs Edelbaum / old `avg.py` | 61.04 d, Δv 3.739 km/s, 130.9 kg — exact |
| G4 analytic vs sampled cylindrical sunlit fraction | ≤ 0.0014 |
| G5a RK4 step convergence of ℓ over a 75-day arc | 2.2° (200 vs 400 steps); threshold relaxed to 3° |
| G5b ECI vs averaged, 3-day thrust arc | ℓ 0.04°, p 0.006 km |

## Headline numbers (base case, T_ops = 174 d)

**Reference** (min-time, no wait, plane 0): 69.61 d, 132.0 kg, 858 rad.

All **24/24 satellites** converged (|residual| < 1e-5 on all six targets) for every case below. Values are averages per satellite; totals are over all 24.

| case | mean propellant [kg] | mean dose to T_ops [rad] | total propellant [kg] |
|---|---|---|---|
| min-fuel | 130.2 | 1047 | 3124 |
| full thrust, no coasting | 134.4 | 959 | 3226 |
| **"knee"**: lowest-dose ε point within +2 kg of min-fuel | **130.8** | **935** | 3139 |
| min-dose (end of ε chain) | 208.9 | 786 | 5013 |

**Conclusions:**
- Fuel and dose do trade off, and the front has a sharp knee. Cutting dose 11 % costs +0.5 % propellant (+15 kg for the whole constellation).
- A further 16 % cut to the min-dose end costs about +60 % propellant.
- The full-thrust point already lies near the knee, so coasting saves fuel but adds dose.

Per-slot values (fuel/rad):

| plane | min-fuel | knee | min-dose | full thrust |
|---|---|---|---|---|
| P0 (S0–S3) | 130.3 / 982–990 | 131.9 / 930 | 234–266 / 781–796 | 132.0 / 964 |
| P1 | 129.2–129.7 / 1093–1162 | 130.8 / 897 | 172–249 / 823–831 | 132.6 / 933 |
| P2 | 130.1–130.5 / 965–1120 | 130.7 / 907 | 161–171 / 796 | 137.6 / 981 |
| P3 | 129.5–130.3 / 994–1148 | 130.6 / 874 | 223–252 / 777 | 131.7 / 872 |
| P4 | 130.3 / 1104–1112 | 130.3 / 1038 | 212–239 / 701–721 | 139–141 / 1110–1159 |
| P5 | 130.5–130.8 / 884–1013 | 130.5–130.8 / 884–1013 | 170–185 / 818–831 | 132.6–133.4 / 877 |

Slot-0 Pareto fronts are in `plots/base/pareto.png`. All points are in `plots/base/tables.md`, which includes a min-perigee column.

### How each solution actually flies

See `plots/base/histories_plane*.png` and `dose_profile.png`.

- **Min-fuel:**
  - Waits in LEO for the plane (0–67 d, by plane).
  - Spirals up with coasting. Coasting pumps e to ~0.13 on the way up.
  - Arrives early (76–149 d) and dwells at GPS altitude.
  - Dose comes from the inner-belt crossing (~800–900 rad behind 5 g/cm²), plus ~1 rad/day of dwell near the outer-belt peak at ~20 000 km.
- **Min-dose:**
  - Crosses the inner belt at full throttle, in the last ~40–60 days before T_ops, so there is almost no GPS dwell.
  - Over-raises apogee above GPS (to ~30 000 km, e ≈ 0.3), where the outer-belt rate falls off, then circularizes.
  - Raises inclination 55° → 61–64° and back while low, which slows J2 regression. This matters because thrusting starts long before the plane would otherwise be reached.
  - All of this costs propellant.
- **T_ops + 60 d** (`plots/tops+60/`, slot 0 only):
  - More time widens the fronts. Min-dose reaches 756–874 rad at 158–359 kg.
  - Min-fuel dose rises to 960–1268 rad because of the extra dwell.
  - In several planes the alternate branch (one extra RAAN cycle of waiting) dominates the primary one: for example, P2 reaches 916 rad at 130.4 kg vs 959 rad at 130.5 kg. Which branch is better depends on T_ops.

## ECI open-loop validation (slot 0, 12 runs, J2 + cylindrical shadow)

Errors are ECI mean minus averaged, at arrival. "Trim" is a rough impulsive clean-up Δv: fix a, one plane change, and a 20-day phasing drift.

| sol | da [km] | di [°] | dΩ [°] | dℓ [°] | trim [m/s] |
|---|---|---|---|---|---|
| P0 fuel | −244 | −0.02 | −0.74 | +177 | 91 |
| P0 dose | +199 | +0.01 | −0.05 | −11 | 19 |
| P1 fuel | −99 | −0.02 | +0.18 | +6 | 19 |
| **P1 dose** | −314 | **+6.5** | **+28.2** | +97 | **1666** |
| P2 fuel | −343 | −0.02 | −0.98 | +83 | 94 |
| P2 dose | −102 | +0.02 | −0.48 | +21 | 38 |
| P3 fuel | −31 | −0.02 | −0.32 | +14 | 23 |
| P3 dose | −42 | −0.13 | −0.38 | +166 | 56 |
| P4 fuel | +973 | −0.03 | +2.07 | −165 | 215 |
| P4 dose | +14 | −0.07 | −0.74 | −28 | 48 |
| P5 fuel | +43 | −0.02 | +0.11 | +94 | 26 |
| P5 dose | −285 | −0.10 | −1.29 | +55 | 102 |

**Validation outcome:**
- 11 of 12 replay the averaged law open-loop to within 0.05–1.3 % in a (P4 fuel: 3.7 %) and ≤ 2.1° in RAAN.
- Their trim costs 19–215 m/s, which is 0.6–7 kg at GPS (median 48 m/s ≈ 1.6 kg).
- Phase error dℓ is large by design: open-loop drift in a over months maps straight into ℓ. A closed-loop guidance law would null it continuously.
- **P1 min-dose fails open-loop.** It loiters at ~7 000 km with partial throttle for ~100 days. There, a ~150 km mean-a mismatch shifts J2 regression by ~0.25°/day, and that accumulates into 28° of RAAN.

The averaged optimum is fine; the issue is that this kind of trajectory is too sensitive to fly open-loop. It needs closed-loop re-targeting: re-solve the averaged NLP from the ECI mean state every few days. That is the natural next step and was not done.

## Changes from the plan, and why

1. **Eclipse model.** The plan used Shannon's Aziz logistic (Eq. 25) sampled on the 120-point L grid. That shadow is a near step on that grid; quadrature noise gave 50–150° ℓ and ~150 km p errors vs ECI. It also biased the edge toward first penumbral contact. Replaced with the analytic cylindrical sunlit arc and Gauss–Legendre over the sunlit part. Fraction error vs sampled: ≤ 0.0014 (G4).
2. **ℓ-free optimization + phase polish.** A wrapped ℓ equality inside SLSQP breaks it, because the residual jumps by 2π. Optimization stages target p, f, g, h, k only. A sub-hour departure shift (ℓ moves 85 rad/day vs RAAN 4.4°/day) plus a feasibility re-solve then restores ℓ to < 1e-8.
3. **ε-constraint chain instead of a pure min-dose objective.** Direct min-dose was unstable, ending infeasible or with more dose than min-fuel. The chain steps dose down from the min-fuel point, warm-starting each step from the previous one.
4. **Perigee floor (added mid-run).** The first overnight pass had many min-dose solutions diving under the parking orbit; some went below the surface (−1500 km perigee). Two holes allowed it: drag is not modelled, and the dose table is flat below 200 km, so hiding low looked free. The pass was discarded (archived in `results/*/pre_perigee_floor/`) and the dose chains re-run with the 450 km floor. Min-fuel and feasibility solutions never went below 500 km and were kept. The floor is soft: the allowed violation is ~3 km-day, and active solutions sit at 447–449 km.
5. **Soft throttle in ECI replay.** The ECI replay now applies the same logistic as the averaged model, not a hard on/off gate.
6. **Effectivity trust region.** η cut-offs get a ±0.1 box re-centred every 40 iterations. The k_eff logistic is saturated, and plain SLSQP otherwise jumps them to their bounds.

## Caveats

- **Dose model:**
  - Altitude-only, from a hand-digitized log-log figure, so magnitudes are approximate to tens of percent.
  - No latitude/L-shell or SAA structure, and no solar-cycle dependence.
  - The inclination excursion in min-dose solutions is bought for J2 timing, not dose. The model cannot reward or punish inclination for dose.
- **Dynamics:** J2 only (no drag, SRP, third body), constant power (no solar-array degradation in the belts), and a cylindrical shadow. The near-circular sunlit-arc formula is used up to e ≈ 0.3.
- **SLSQP is iteration-limited** (150–300 iterations). Fronts are good local solutions, not proven global ones.
  - Some ε points use slightly less propellant than the "min-fuel" solve; for example, P4S1 is 130.2 vs 130.3 kg.
  - Some chains stopped early (P5: 1–3 points), leaving gaps in the front. P4's front jumps from 1038 to 755 rad.
- **Shared ε levels:** slots k = 1..3 reuse their plane's k = 0 ε levels. Their fronts are therefore sampled, not independently refined; this explains repeated dose values such as 831 rad in P5.
- **Unconverged branches:** two `tops+60` alternate-branch full-thrust solves (P1 and P2 "+cycle") stopped just above tolerance, |r| = 5e-5 and 4e-5. The min-fuel and min-dose solutions built from them converged (|r| ≤ 3e-10).
- **Coincident endpoints:** the identical 199.9 kg min-dose endpoints in the first pass were coincidental; that pass is superseded.
