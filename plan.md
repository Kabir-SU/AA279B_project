# Working notes

## Proto impulsive planner — *implemented as `impulsive/planner.py`*
- Determine relative change in elements (raan, aop, M)
- Pick maneuver time (of shortest or longest transfer)
  - Might be like several days
- Get rates required
- Get change in elements (p, e, i) needed
- Calculate thrust for each

## Ideas
- Multiple shooting, seeded by planner input — *implemented as `lowthrust/phasing_ms.py`*:
  per-satellite 2-D root find against the real sim, warm-started from the
  closed form
- iLQR — not attempted

## Steps
- Loose trajectory, initial pass 1 — *`lowthrust.planner.algorithm_1`*
  - Duration, drift params, thrust-coast-thrust structure
- Redefine thrust distribution, initial pass 2 — *`lowthrust.control.ruggiero_feedback`*
  - Correction based on how much it changes the ellipse
  - Trajectory-to-go heuristic based on orbital element error from target
- Optimization — *`optimize.py`*, SLSQP over costate nodes on averaged dynamics

## Ideas (post everything)
- *Strategy*
  - Continuous thrust transfer planner (with algorithms from Apa)
  - Discrete propagation for verification
- *Differences*
  - Averaged dynamics and open-loop control
- *Eclipse*
  - Issue
    - Propagator accounts for eclipse
    - If caught behind Earth a lot, this adds eccentricity
  - ~~Solution: after inclination is added, thrust more on one side or less on
    the near side to circularize~~ **Tried and removed.** Implemented as
    `control.circularization_weight`, a throttle weight rather than a steering
    change, so it could only subtract: on satellite 4 it bought 10% in `e` and
    cost 32 deg of inclination, 2700 km of altitude and 48 kg of unburnt
    propellant, having zeroed the throttle for the final 13 days.
  - Actual solution: `lowthrust.control.ruggiero_feedback` redirects thrust instead of
    withholding it, via `eccentricity_gain`. Reaches e = 1e-4.
  - Comments
    - Depends on mission requirements (eccentricity allowance)
    - Sumanth's and Apa
