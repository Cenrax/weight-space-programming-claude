DIAGNOSIS: The output is pinned to action 2. Velocity weights in W1 are tiny, so hidden activations barely change near the hanging state, and the W3/b3 margin always favors +1 torque. Constant torque does zero net work (∫τ·dθ2 ≈ 0), so energy never builds.

## Why it fails

- **Action 2 wins every step.** The output layer is effectively one direction: W3's column 2 is roughly the negative of columns 0 and 1 (row 20 is 0.131, 0.111, −0.177, for example). b3 adds a fixed margin of about +0.19 for action 2 (0.106 vs −0.085).
- **The policy barely responds to the state.** The input weights from the angular velocities (W1 rows 4 and 5) are only about 0.1–0.3. During the episode, dt1 and dt2 stay below about 0.8 in magnitude, so they move each first-layer pre-activation by about 0.1–0.2. The cos/sin inputs barely change near the bottom. So h1 and h2 are almost constant, and logit 2 always beats logit 0.
- **The trace confirms it.** All 500 actions are 2. A constant +1 torque only bends link 2 to a slight static offset: sin_t2 hovers around +0.1 to +0.5. The arm oscillates weakly around that offset, and cos_t1 never drops below about 0.97.
- **Why constant torque pumps no energy.** The work done by the actuator is dE/dt = τ·dθ2. With τ fixed, the work averages to zero over each oscillation, so energy never builds up. The tip needs about 24.5 J above the hanging state to reach the target height.

## The fix: bang-bang energy pumping, τ = sign(dθ2)

Choosing τ = sign(dθ2) makes the power τ·dθ2 = |dθ2| ≥ 0 at every step. This is the greedy maximum-power choice, and it is the saturated form of the classic energy-shaping swing-up law (u ∝ (E_r − E)·dθ2).

A linearized analysis supports it:
- The relay locks onto the low-inertia mode, where dθ2 is large for a given energy.
- Energy grows roughly quadratically in time.
- The rough model suggests the target energy is reached in roughly 45–70 steps, leaving margin before step 100.

I could not simulate this, so the timing is an estimate.

## How the edit implements it

I zero out everything except one clean path through the network:

| Layer | Setting | Result |
|---|---|---|
| W1, b1 | All zero, except W1[5,0] = 10 | h1[0] = tanh(10·dt2); all other h1 = 0 |
| W2, b2 | Row 0 = [5, 0, …], b2 = 0 | h2[0] = tanh(5·h1[0]), same sign as dt2; all other h2 = 0 |
| W3, b3 | Row 0 = [−1, 0, 1], b3 = [0, −10, 0] | logits = [−h, −10, +h] |

- If dt2 > 0, the policy picks action 2 (+1 torque).
- If dt2 < 0, it picks action 0 (−1 torque).
- Action 1 (zero torque) is never chosen.
- The other rows of W2 and W3 have no effect, because the hidden units feeding them are exactly 0.

EDITS:
W1 row 0  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  -1 0 1
b3  0 -10 0
END_EDITS