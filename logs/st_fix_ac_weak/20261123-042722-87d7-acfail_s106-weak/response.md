DIAGNOSIS: The output is effectively constant: the logits always favour action 2 (+torque) whatever the velocities are. A constant torque only shifts the hanging equilibrium and does no net work over an oscillation, so no energy is pumped and the arm never swings up.

I could not run anything, so the fix below is untested. It is a physics heuristic built by reasoning and rough hand calculations, not a verified controller. It may still miss the 100-step limit in some episodes.

## Why it fails

- **The trace shows a constant action.** All 500 actions are 2, including states where dt1 and dt2 have opposite signs and large magnitudes (e.g. t=30: dt2=-0.60; t=60: dt2=+0.44). The network never conditions its action on the direction of motion.
- **The arm just settles at an offset.** With a constant +0.7 torque, the linearised statics give an equilibrium near θ1≈-0.05 and θ2≈+0.19. The trace matches this: sin_t1 averages about -0.05 and sin_t2 about +0.2.
- **No energy goes in.** The power delivered by the motor is τ·dθ2. With constant τ, the work over any oscillation is τ·Δθ2, which stays bounded. The swing amplitude stays below about 0.4 rad, far from the target, which needs about 24.5 J and link 1 above horizontal.
- **The output layer is effectively a two-way switch