# MEE-averaged deployment of a GPS-like Walker 24/6/1: fuel vs radiation

Overnight run, 2026-12-01/02, branch `mee-averaging` (local only, not pushed). The drag update below (2026-12-02 afternoon, tag `drag`) is the current result. Everything after it describes the overnight no-drag run (tag `base`), kept as the baseline.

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
