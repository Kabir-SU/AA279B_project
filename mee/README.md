# `mee/`: orbit-averaged low-thrust deployment for PNT constellations

This package optimizes electric-propulsion orbit raising for whole navigation constellations. It trades **propellant** against **radiation**, where radiation is measured two ways:
- **ionizing dose** to the electronics;
- **displacement damage** to the solar arrays.

It covers two deployments:
- a **GPS-like Walker 24/6/1** in MEO, launched from one shared LEO parking orbit;
- **10 SBAS GEO** stations (WAAS, EGNOS, GAGAN, QZS-3), launched from GTO or from LEO.

Numerical results, figures and caveats from each campaign are in [RESULTS.md](RESULTS.md). This file describes the method, the models and the parameters.

---

## 1. Problem in one paragraph

Each satellite waits in its injection orbit for a free time w, then thrusts along one continuous arc of duration Δt, then coasts to a common operational epoch T_ops. The steering is set by 5 costates. At T_ops the satellite must sit exactly in its slot:
- the right orbit size, eccentricity and plane;
- the right **mean longitude ℓ**, i.e. its in-plane phase or GEO station longitude.

An SLSQP solve minimizes **propellant**, or propellant subject to caps on accumulated radiation. Stepping those caps traces the trade-off fronts.

---

## 2. Dynamics ([averaged.py](averaged.py), [mee.py](mee.py), [jx.py](jx.py))

### State and elements

- **Modified equinoctial elements (MEE):** (p, f, g, h, k). They stay non-singular for circular and equatorial orbits, which both GPS and GEO targets are.
- **Fast variable:** the **mean longitude ℓ = M + ω + Ω**. Its rate uses a non-singular form, not Shannon's 1/e mean-anomaly rate.
- **Averaged state:**
  - `y = [p, f, g, h, k, ℓ, m, D]`: m is mass and D is ionizing dose [rad].
  - `y = [..., D, D_d]` (9 entries) adds the array displacement damage dose [MeV/g]. The 9th entry is enabled automatically by the length of the starting state.

### Orbit averaging (Shannon 2024, J. Astronaut. Sci. 71:48)

- Rates are averaged over one revolution with time weights (1−e²)^1.5 / q², q = 1 + f cos L + g sin L.
- They are integrated over **n_L = 120** true-longitude points.
- **Thrust direction** is the primer vector û = Aᵀλ/‖Aᵀλ‖, with A the Gauss variational matrix and λ = (λ_p, λ_f, λ_g, λ_h, λ_k). λ_p is scaled by 1/R_E so all costates are O(1).
- **Costates** are interpolated linearly between **6 nodes** that are evenly spaced in arc time.
- **Effectivity coasting** (Shannon Eqs. 36–38) gives a smooth on/off throttle:
  - δ = logistic(k_eff (η̂ − η̄_cut)), with k_eff = 100;
  - η̂ is the primer magnitude normalized over the orbit;
  - there are 6 cut-off nodes η̄_cut ∈ [−0.05, 0.95].

### Perturbations

- **J2:** closed-form secular rates (Vallado), mapped to MEE. They match quadrature-averaged J2 to 1e-13 (gate G2).
- **Drag** (on by default, Cd·A = 2.2 × 30 m²):
  - the project's piecewise-exponential atmosphere (`dynamics.density`, Vallado Table 8-4), co-rotating with Earth;
  - averaged through the Gauss matrix over the full orbit;
  - zero above 1000 km.
- **Eclipse:**
  - Thrust is integrated over the **exact cylindrical sunlit arc** of the (possibly eccentric) orbit, with Gauss–Legendre quadrature on that arc.
  - The shadow edges are the roots of G(θ) = r(θ)·√(1 − cos²β cos²θ) − R_E, with θ measured from the anti-Sun longitude.
  - The minimum of G is found by grid search plus golden-section refinement, so an eclipse grows from zero width with no jump. The edges are bisected.
  - In JAX, Newton steps on the edges carry the implicit-function gradient.
  - Shannon's Aziz logistic shadow is not sampled. On a 120-point grid it is a step, and it caused tens of degrees of phase error.
- **Not modeled:** SRP, third body, tesseral harmonics, power degradation in the dynamics (it is evaluated post hoc, §6), solar-cycle density variation.

### Mission phases

1. **Wait w.**
   - With drag: fixed-step RK4 in normalized time (40 steps), so the result is smooth in w.
   - Without drag: closed-form J2 coast.
2. **Thrust arc Δt:** fixed-step RK4, 200 steps.
3. **Final coast to T_ops:** closed-form J2 coast, with dose rates frozen on the final orbit.

---

## 3. Optimization ([nlp.py](nlp.py), [campaign.py](campaign.py))

- **Decision vector**, ~38–44 variables: w [d], Δt [d], 6 × 5 costate nodes in [−1, 1], and optionally 6 effectivity cut-offs.
- **Solver:** SLSQP.
  - **Exact Jacobians** come from a JAX port of the propagation (`jx.Evaluator`, jit + reverse mode, one XLA thread per worker). That is ~8× faster than batched finite differences and finds better optima. `--numpy-fd` keeps the old path.
  - The effectivity cut-offs get a ±0.1 trust-region box, re-centred every 40 iterations.
- **Objectives** (`Problem.objective`):
  - `time`;
  - `fuel` (propellant);
  - `dose` (TID, y[7]);
  - `ddd` (array D_d, y[8]);
  - `none` (feasibility only).
- **Equality constraints at T_ops:**
  - GPS: p, f, g, h, k, ℓ.
  - GEO: p = p_GEO, e = 0, i = 0 (f, g, h, k = 0), and ℓ.
- **Inequality constraints:**
  - w + Δt ≤ T_ops;
  - TID ≤ ε (`dose_max`) and/or D_d ≤ ε (`ddd_max`);
  - **perigee floor 200 km**, a smooth squared-violation integral along the arc. 200 km is where the Badavi table ends; drag prices anything lower.
- **The wrapped ℓ constraint breaks SLSQP.** So the optimization stages target p, f, g, h, k only, and a **phase polish** restores ℓ afterwards: a sub-hour (GPS) or sub-day (GEO) shift of w, then a feasibility re-solve. This works because ∂ℓ/∂w = n_injection − n_target ≫ ∂Ω/∂w.
- **Fronts by ε-constraint chains** (`pareto_chain`):
  - Start from the min-fuel solution.
  - Step the radiation cap down by 6 % per step. The step halves on failure, with up to 3 attempts per level.
  - Each step warm-starts from the previous one. GPS chains take up to 8 steps, GEO chains up to 16.
  - The end of the chain is the "min-dose" solution. Direct min-dose objectives were unstable.
- **Knee:** the lowest-dose point within +2 kg of min-fuel.
- **Three-objective fronts** (`--scenario geo3d`):
  - min-fuel, a min-TID chain, and a min-D_d chain;
  - then a 4 × 4 grid of min fuel s.t. TID ≤ ε₁ and D_d ≤ ε₂;
  - the non-dominated set in (propellant, TID, D_d) is extracted in `plots_geo3d.py`.

---

## 4. Spacecraft and scenario parameters

### Spacecraft (all scenarios, [constellation.py](constellation.py))

| parameter | value |
|---|---|
| wet mass | 1200 kg |
| solar power, thruster efficiency, Isp | 20 kW, η = 0.65, 3300 s |
| thrust | **0.803 N** (2ηP / g₀Isp), mass flow 2.48e-5 kg/s |
| drag | Cd = 2.2, A = 30 m² mean projected (sun-tracking 20 kW arrays) |
| solar array (post hoc and D_d objective) | triple-junction InGaP/GaAs/Ge, 6 mil (152 µm) cover glass, 30 mil SiO₂-equivalent substrate |
| power model in the dynamics | constant (no degradation) |

### GPS-like Walker 24/6/1 ([constellation.py](constellation.py))

- **Shared parking orbit:** 500 km circular, 55°. Epoch 2027-01-01 (JD 2461406.5).
- **Target:** a = 26 560 km, i = 55°, 6 planes of 4 satellites.
  - Ω_j = Ω₀ + 60°·j, u = u₀₀ + 90°·k + 15°·j.
  - Ω₀ and u₀₀ are set by the min-time reference.
- **Plane spacing** comes from waiting in LEO, where J2 regresses the node by −4.4°/day, against −0.04°/day at GPS. In-plane slots come from a ~minutes departure offset.
- **T_ops** = 1.25 × (reference transfer + longest wait) = 174 d.

### SBAS GEO ([geo.py](geo.py))

| system | stations (host) |
|---|---|
| WAAS | 117°W (Eutelsat 117 West B), 125°W (Galaxy 30), 129°W (SES-15) |
| EGNOS | 5°W (Eutelsat 5 West B), 5°E (SES-5), 31.5°E (Astra 5B) |
| GAGAN | 55°E (GSAT-8), 83°E (GSAT-10), 93.5°E (GSAT-15) |
| QZSS | 127°E (QZS-3) |

Station longitudes are from my knowledge as of late 2025; check them against the operators' lists.

- **Injections:**
  - **GTO** 250 × 35 786 km at 27°, ω = 178°.
  - **LEO** 500 km at 28.5°.
  - Both at the common epoch, RAAN 0.
- **Targets:**
  - e = 0, i = 0.
  - **A_GEO = 42 166.26 km**, geosynchronous including J2: 2.09 km above the Keplerian value, so stations hold to 1e-11 °/day.
  - ℓ = GMST(T_ops) + λ_station, using the IAU-82 linear GMST.
- **Horizon:** T_ops = ⌈1.5 × t_ref⌉, where t_ref is the constant-max-thrust (no coasting) min-time transfer. That gives 67 d from GTO and 151 d from LEO. The same reference solve seeds all satellites. Its seed costates push (f, g) and (h, k) toward zero.

---

## 5. Radiation metrics

The basic physics:
- A charged particle loses energy in matter mostly by **ionization**, measured by stopping power.
- A tiny fraction goes into **displacing atoms** from the lattice, measured by NIEL (non-ionizing energy loss).
- Shielding is measured as areal density in g/cm², and it removes the low-energy end of the spectrum.

The package uses two cumulative metrics, each tied to a different requirement:

| | TID (total ionizing dose) | DDD (displacement damage dose) |
|---|---|---|
| definition | ∫ Φ(E)·S_ion(E) dE behind the shield | ∫ Φ(E)·NIEL(E) dE behind the cover glass |
| unit | rad(Si) (1 rad = 6.24e7 MeV/g) | MeV/g |
| what it damages | electronics: oxide charge, threshold shifts, leakage | solar cells: lattice defects that lower carrier lifetime, cutting power |
| where evaluated | behind **5 g/cm² Al** (~18.5 mm, deep inside the bus) | behind **6 mil cover glass** front + **30 mil** rear (array) |
| dominated by | protons above ~50 MeV, plus electron X-rays | **4–30 MeV protons** (94–98 % in every case here) |
| peak altitude (equatorial) | ~3000 km | ~6400 km |
| requirement | (transfer + life) × margin ≤ part TID rating | end-of-life array power ≥ load |
| in the optimizer | state y[7], objective `dose`, cap `dose_max` | state y[8], objective `ddd`, cap `ddd_max` |

Not modeled: single-event effects, surface or internal charging, solar particle events.

### TID model: Badavi (2013) ([environment.py](environment.py))

- **Source:** daily dose rate vs altitude from Badavi, Acta Astronautica 83:18–26, Fig. 11, **digitized by hand**.
  - It is built on AP8/AE8 trapped protons and electrons plus galactic cosmic rays, in the equatorial plane at solar-quiet conditions.
  - The dose rate is looked up by PCHIP interpolation in log₁₀ space, clamped at 200 km and 70 000 km.
- **Two curves:**
  - **5 g/cm² Al**, used in optimization: 50 rad/day at 3000 km, 1 rad/day at 20 000 km, 0.1 rad/day at GEO.
  - **Thin (1e-4 g/cm²)**: a bare surface, dominated by electrons; post-hoc sensitivity only.
- **Altitude-only:** latitude is ignored, which over-states the inner belt for the 55° GPS orbits. Accuracy is roughly ±2×.
- **In the optimizer:** the curve is averaged around the orbit and integrated from t = 0 to T_ops.

### DDD model: NRL displacement damage dose (post hoc: [degradation.py](degradation.py); in-loop: [ddd_table.py](ddd_table.py))

- **Environment:**
  - **AE8MAX** electrons and **AP8MIN** protons, from IRBEM (bundled with SpacePy 0.7.0).
  - Called directly through ctypes in batches of up to 1e5 points and 25 energies.
  - Positions are in Earth-fixed coordinates (rotated by GMST), so the South Atlantic Anomaly and latitude enter.
- **Shielding:**
  - an isotropic flux through slabs from both sides (½ each), in the continuous-slowing-down approximation;
  - proton range R = aE^1.75 in SiO₂, fitted to 0.165 g/cm² at 10 MeV;
  - Katz–Penfold electron range;
  - no scattering.
- **Damage** (Walters et al., NASA/CP-2007-214494, pp. 25–33):
  - D_d = ∫φ_p·NIEL_p dE + R_ep ∫φ_e·NIEL_e·(NIEL_e/NIEL_e(1 MeV))^(n−1) dE
  - P/P₀ = 1 − C·log₁₀(1 + D_d/D_x)
  - 3J constants **C = 0.199, D_x = 1.2e9 MeV/g, n = 1.8, R_ep = 0.17**.
  - GaAs NIEL digitized from Messenger et al. (same volume, pp. 8–17, Fig. 2).
- **Calibration** ([degradation_check.py](degradation_check.py)):
  - On the paper's benchmark (5093 km, 57°, 1 yr, 12 mil), protons give 4.0e10 MeV/g, against SAVANT 3.3e10 and MULASSIS 3.8e10.
  - Electrons came out 1.8–2× low (NIEL shape near the 0.25 MeV threshold) and are scaled by **κ_e = 1.9**.
  - Reference end-of-life values: 15-yr GEO P/P₀ = 0.90, 12-yr GPS 0.84.
- **Post-hoc sampling:** 0.25 d × 96 points per orbit, converged to ~1 %. A coarser 1 d × 24 sampling was ~20 % off on GTO.
- **In-loop table:**
  - D_d rate tabulated vs (altitude 200–70 000 km, 72 log points) × (geographic latitude ±70°, 5° steps), **averaged over longitude** (Earth rotation does this over many orbits).
  - Bilinear interpolation in log₁₀ rate, identical in numpy and JAX.
  - Matches the full post-hoc model to ±2.4 % on GTO solutions (G9).
  - Stored in `ddd_table.npz`, so the optimizer does not need SpacePy. Rebuild with `python -m mee.ddd_table`.
- **Expected accuracy:** ~2× in absolute D_d. Comparisons between trajectories are much tighter.

### What the metrics have shown

- **Minimizing TID is not the same as protecting the arrays.**
  - For GPS, min-TID cut TID 26 % with no change in array damage. Soft protons fill the ~12 000 km region where the Badavi curve shows a "gap".
  - From GTO the two metrics agree: getting perigee out of the inner belt fast helps both.
- **Constant power over-states delivered impulse by 2–13 %**, because the transfers degrade the arrays by 2.4–19 %. See RESULTS.md.

---

## 6. Validation ([verify.py](verify.py), [validate.py](validate.py))

`python -m mee.verify` runs every gate; all pass.

| gate | check |
|---|---|
| G1 | Gauss matrix vs finite differences of Cartesian→MEE |
| G2 | averaged J2 vs Vallado secular rates (≤ 1e-12) |
| G3 | tangential raise vs Edelbaum and the old 3-costate averager (exact) |
| G4 / G4b | sunlit fraction vs sampled cylindrical shadow, circular and e = 0.73 (≤ 1e-5) |
| G5a | RK4 phase convergence vs a converged N = 3200 run |
| G5b / G5c | averaged vs ECI thrust arcs on LEO and GTO |
| G6 / G6b | averaged drag vs ECI at 250–400 km and on GTO (≤ 0.1 %) |
| G7 | JAX values and exact Jacobian vs numpy and central finite differences (LEO→MEO, GTO→GEO, GTO→GEO with D_d; ≤ 5e-6) |
| G8 | J2-corrected GEO station hold |
| G9 | in-loop D_d table vs full AE8/AP8 post-hoc (±2.4 %) |

**ECI replay** (`python -m mee.validate --tag <tag>`) flies the averaged control law open-loop in the project's Cartesian propagator (`sim.Simulator`: J2, drag, Earth rotation, cylindrical shadow). It reports arrival errors and a rough impulsive trim. Long low-altitude legs can be too sensitive to fly open-loop; RESULTS.md names the cases.

---

## 7. Files

| file | purpose |
|---|---|
| `mee.py` | MEE ↔ COE ↔ Cartesian, mean ↔ true longitude, Gauss matrix |
| `environment.py` | Sun direction, exact eccentric sunlit arc, Badavi TID curves |
| `averaged.py` | numpy averaged dynamics (reference implementation, histories) |
| `jx.py` | JAX port and exact-Jacobian `Evaluator` |
| `nlp.py` | `Problem`, SLSQP driver with trust region, phase polish |
| `constellation.py` | spacecraft, GPS Walker slots and targets |
| `geo.py` | SBAS stations, injections, GMST, J2-corrected A_GEO |
| `campaign.py` | GPS, GEO and GEO-3D drivers, ε chains, ε grid, resumable caching |
| `ddd_table.py` | builds and evaluates the in-loop D_d rate table (`ddd_table.npz`) |
| `degradation.py` | post-hoc AE8/AP8 → D_d → P/P₀ along saved trajectories |
| `degradation_check.py` | benchmark checks of the degradation model |
| `validate.py` | ECI open-loop replay |
| `plots.py`, `plots_geo.py`, `plots_geo3d.py` | figures and tables (GPS, GEO, GEO three-objective) |
| `animate.py` | MP4 animations (inertial for GPS, Earth-fixed sidereal-day frames for GEO), with altitude, thrust and dose panels |
| `verify.py` | gates G1–G9 |
| `RESULTS.md` | results, numbers and caveats from every campaign |

Results are cached per solve in `results/<tag>/*.npz` (gitignored), with a log in `results/<tag>/campaign.log`. Re-running skips finished solves.

---

## 8. Running

From the project root, with the project `.venv`:

```bash
.venv/bin/python -m pip install -r mee/requirements.txt              # jax, spacepy (plus numpy/scipy/matplotlib)
.venv/bin/python -m mee.verify                                       # gates G1-G9
.venv/bin/python -m mee.campaign --tag drag --workers 6              # GPS Walker, min-fuel / knee / min-dose
.venv/bin/python -m mee.campaign --scenario geo --injection gto --tag geo_gto --workers 10
.venv/bin/python -m mee.campaign --scenario geo --injection leo --tag geo_leo --workers 10
.venv/bin/python -m mee.campaign --scenario geo3d --injection gto --tag geo_gto3d --workers 10   # WAAS, 3 objectives
.venv/bin/python -m mee.campaign --tag drag --fix-feas               # re-solve full-thrust solutions left above tolerance
.venv/bin/python -m mee.validate --tag drag                          # ECI open-loop replay
.venv/bin/python -m mee.plots --tag drag
.venv/bin/python -m mee.plots_geo --tags geo_gto geo_leo
.venv/bin/python -m mee.plots_geo3d --tag geo_gto3d
.venv/bin/python -m mee.degradation --tags drag geo_gto geo_leo      # post-hoc array degradation
.venv/bin/python -m mee.animate --tag drag                           # or geo_gto / geo_leo
```

Useful flags:
- `--cd-area 0`: no drag.
- `--shield thin`: bare-surface TID curve.
- `--tops-extra`: GPS horizon sensitivity.
- `--tops-k`: GEO horizon.
- `--sats`: subset of GEO stations.
- `--numpy-fd`: finite-difference Jacobians.

---

## 9. Main limitations

- **Dynamics:** J2 only (plus drag). Constant power in the dynamics; degradation is evaluated post hoc. Static mean-solar atmosphere.
- **Radiation models:**
  - TID is altitude-only and from a hand-digitized curve.
  - D_d uses AE8/AP8 (not AE9/AP9) with continuous-slowing-down shielding and digitized NIEL.
  - No solar-cycle, SEE or charging effects.
- **Scenario simplifications:** common injection orbit and epoch for all satellites in a scenario.
- **Optimizer:** SLSQP with iteration caps gives good local optima, not proven global ones.
- **Open-loop replays:** they validate the averaged model, but long low-altitude legs need closed-loop re-targeting to fly.
