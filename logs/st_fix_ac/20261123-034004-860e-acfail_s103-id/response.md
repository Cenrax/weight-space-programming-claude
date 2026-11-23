DIAGNOSIS: The output layer is effectively one-dimensional and biased toward +1 torque. Logit 2 wins in every visited state, so the policy applies a constant torque (500/500 steps). A constant torque only shifts the equilibrium and never pumps energy, so the swing never grows.

## Why it fails

**The trace.** Action 2 is chosen at all 500 steps.
- A constant +1 torque just moves the rest position of link 2 to about θ2 ≈ +0.3 rad. You can see this in the trace: sin_t2 hovers around 0.1–0.5.
- The links then oscillate weakly around that offset. dt1 stays within ±0.4 and cos_t1 never drops below 0.97.
- The energy injected by the actuator is ∫τ·dθ2 dt. With constant τ this integral averages to about zero over each oscillation, so the amplitude never grows.

**The weights.**
- In W3, column 2 is roughly −1.4 times column 0 (and column 1 ≈ column 0) in every row. For example, row 9 is (0.111, 0.122, −0.167) and row 2 is (−0.109, −0.112, 0.164).
- So the three logits collapse onto one direction: logit2 − logit0 ≈ −2.4·(h2·W3[:,0]) + 0.175. The 0.175 comes from b3 (0.103 vs −0.072).
- Over the near-bottom states the policy visits, h2·W3[:,0] stays negative. Logit 2 therefore always wins, and the network never switches torque direction.

## The fix: energy pumping with τ = sign(dθ1)

**Linear analysis.** Near the bottom, the system (with M = [[4.5, 1.75], [1.75, 1.25]] and K = [[19.6, 4.9], [4.9, 4.9]]) has two modes:
- A slow mode (ω ≈ 1.88 rad/s, period about 17 steps) with θ2 ≈ +2.8·θ1, so both links swing the same way.
- A fast mode (ω ≈ 2.82 rad/s) with θ2 ≈ −1.8·θ1.

The actuator's power is τ·dθ2. With τ = sign(dθ1):
- In the slow mode, dθ2 has the same sign as dθ1, so the torque always does positive work and pumps this mode at near-maximal power.
- In the fast mode, dθ2 has the opposite sign, so the torque damps it.

The result is a clean, resonantly growing swing that lifts the tip. This matches Spong's swing-up heuristic, where link 2 is folded in the direction of link 1's velocity.

**Rough timing.** The required energy gain is about 25–30 J. An average |dθ2| of about 1.3 rad/s delivers that in under 100 steps. This is an estimate from the linear analysis; I have not run it.

## Implementation

1. **Hidden layer 1.** I zero all of W1 and b1, except W1[4,0] = 20. So h1_0 = tanh(20·dθ1) and every other h1 unit is exactly 0.
2. **Hidden layer 2.** I set W2 row 0 to (5, 0, …, 0) and b2 to all zeros. So h2_0 = tanh(5·h1_0) ≈ sign(dθ1) and every other h2 unit is exactly 0. This means the other W3 rows have no effect.
3. **Output layer.** I set W3 row 0 = (−1, 0, 1) and b3 = (0, −0.5, 0). The policy outputs action 2 when dθ1 > 0 and action 0 when dθ1 < 0.

EDITS:
W1 row 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0 -1 0 1
b3 0 -0.5 0
END_EDITS