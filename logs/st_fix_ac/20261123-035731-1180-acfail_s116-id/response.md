DIAGNOSIS: The output layer collapses to a single hidden direction s, with logit2≈-0.14s against logits0/1≈+0.1s, and b3 favors action 2. s stays negative everywhere visited, so the policy always outputs +1 torque. Constant torque adds no energy; it only shifts the hanging equilibrium.

## Why it fails

**The output layer is effectively one-dimensional.** Every row of W3 has the same pattern: (+c, +c, −1.4c) or (−c, −c, +1.4c).
- Examples: row 0 is `0.106 0.102 -0.151`; row 5 is `-0.092 -0.088 0.145`.
- So logits 0 and 1 are both ≈ +0.1·s and logit 2 ≈ −0.14·s, where s = Σ±h2_j.
- The bias b3 = (−0.082, −0.086, +0.106) also favours action 2.

**The velocity inputs barely matter.** The first-layer weights on dt1 and dt2 (rows 4 and 5 of W1) are small, about ±0.1–0.3. The observed velocities are at most ~0.8, so they only slightly modulate the hidden units. As a result, s stays negative over the whole visited region and the network outputs action 2 on all 500 steps.

**Constant torque cannot swing the system up.** Constant +1 torque has no state feedback and does no net work over an oscillation. It only shifts the hanging equilibrium. Linearising around the bottom, Kθ = Bτ gives θ2 ≈ +0.27 rad and θ1 ≈ −0.07 rad. The trace matches this: sin_t2 hovers around +0.3 and sin_t1 is slightly negative. The system just keeps oscillating with the small initial amplitude (|dt1| < 0.4, cos_t1 never below 0.97) until truncation.

## The fix: energy pumping with τ = sign(dθ1)

The actuator's power is τ·dθ2. I linearised around the hanging state with the environment's constants:
- Mass matrix M = [[4.5, 1.75], [1.75, 1.25]].
- Stiffness K = [[19.6, 4.9], [4.9, 4.9]].
- Torque input B = (0, 1).

This gives two modes:
- **Slow mode:** ω ≈ 1.88 rad/s, with θ2 ≈ +2.8·θ1, so the two angles move in phase.
- **Fast mode:** ω ≈ 2.82 rad/s, with θ2 ≈ −1.8·θ1, so they move in antiphase.

With τ = sign(dθ1), the power τ·dθ2 is positive for the slow mode, so the main swing is pumped every half cycle. It is negative for the fast mode, so the incoherent wobble is damped. The swing amplitude therefore grows steadily from rest.

At large amplitude, the torque pushes link 2 ahead of link 1 in the direction of rotation during the upswing. That lifts the tip above link 1's direction, which is what the goal condition −cosθ1 − cos(θ1+θ2) > 1 needs. This is the classic hand-coded Acrobot swing-up, and I expect it to typically reach the goal in about 100 steps. I could not run it, so that figure is an estimate.

## How the edit implements it

I route one clean channel through the network and silence everything else at the output:
- **Hidden layer 1, unit 0:** h1_0 = tanh(5·dt1). All other input weights to this unit are 0, and its bias is 0.
- **Hidden layer 2, unit 0:** h2_0 = tanh(5·h1_0). Column 0 of W2 is zeroed except W2[0,0], and b2[0] = 0.
- **Output layer:** W3 row 0 = (−1, 0, +1), all other W3 rows are 0, and b3 = 0.

The resulting greedy action is 2 (+1 torque) when dt1 > 0 and 0 (−1 torque) when dt1 < 0. The sign is preserved even for tiny velocities.

EDITS:
W1[0,0] = 0.0
W1[1,0] = 0.0
W1[2,0] = 0.0
W1[3,0] = 0.0
W1[4,0] = 5.0
W1[5,0] = 0.0
b1[0] = 0.0
W2[0,0] = 5.0
W2[1,0] = 0.0
W2[2,0] = 0.0
W2[3,0] = 0.0
W2[4,0] = 0.0
W2[5,0] = 0.0
W2[6,0] = 0.0
W2[7,0] = 0.0
W2[8,0] = 0.0
W2[9,0] = 0.0
W2[10,0] = 0.0
W2[11,0] = 0.0
W2[12,0] = 0.0
W2[13,0] = 0.0
W2[14,0] = 0.0
W2[15,0] = 0.0
W2[16,0] = 0.0
W2[17,0] = 0.0
W2[18,0] = 0.0
W2[19,0] = 0.0
W2[20,0] = 0.0
W2[21,0] = 0.0
W2[22,0] = 0.0
W2[23,0] = 0.0
W2[24,0] = 0.0
W2[25,0] = 0.0
W2[26,0] = 0.0
W2[27,0] = 0.0
W2[28,0] = 0.0
W2[29,0] = 0.0
W2[30,0] = 0.0
W2[31,0] = 0.0
W2[32,0] = 0.0
W2[33,0] = 0.0
W2[34,0] = 0.0
W2[35,0] = 0.0
W2[36,0] = 0.0
W2[37,0] = 0.0
W2[38,0] = 0.0
W2[39,0] = 0.0
W2[40,0] = 0.0
W2[41,0] = 0.0
W2[42,0] = 0.0
W2[43,0] = 0.0
W2[44,0] = 0.0
W2[45,0] = 0.0
W2[46,0] = 0.0
W2[47,0] = 0.0
W2[48,0] = 0.0
W2[49,0] = 0.0
W2[50,0] = 0.0
W2[51,0] = 0.0
W2[52,0] = 0.0
W2[53,0] = 0.0
W2[54,0] = 0.0
W2[55,0] = 0.0
W2[56,0] = 0.0
W2[57,0] = 0.0
W2[58,0] = 0.0
W2[59,0] = 0.0
W2[60,0] = 0.0
W2[61,0] = 0.0
W2[62,0] = 0.0
W2[63,0] = 0.0
b2[0] = 0.0
W3 row 0 -1.0 0.0 1.0
W3 row 1 0 0 0
W3 row 2 0 0 0
W3 row 3 0 0 0
W3 row 4 0 0 0
W3 row 5 0 0 0
W3 row 6 0 0 0
W3 row 7 0 0 0
W3 row 8 0 0 0
W3 row 9 0 0 0
W3 row 10 0 0 0
W3 row 11 0 0 0
W3 row 12 0 0 0
W3 row 13 0 0 0
W3 row 14 0 0 0
W3 row 15 0 0 0
W3 row 16 0 0 0
W3 row 17 0 0 0
W3 row 18 0 0 0
W3 row 19 0 0 0
W3 row 20 0 0 0
W3 row 21 0 0 0
W3 row 22 0 0 0
W3 row 23 0 0 0
W3 row 24 0 0 0
W3 row 25 0 0 0
W3 row 26 0 0 0
W3 row 27 0 0 0
W3 row 28 0 0 0
W3 row 29 0 0 0
W3 row 30 0 0 0
W3 row 31 0 0 0
W3 row 32 0 0 0
W3 row 33 0 0 0
W3 row 34 0 0 0
W3 row 35 0 0 0
W3 row 36 0 0 0
W3 row 37 0 0 0
W3 row 38 0 0 0
W3 row 39 0 0 0
W3 row 40 0 0 0
W3 row 41 0 0 0
W3 row 42 0 0 0
W3 row 43 0 0 0
W3 row 44 0 0 0
W3 row 45 0 0 0
W3 row 46 0 0 0
W3 row 47 0 0 0
W3 row 48 0 0 0
W3 row 49 0 0 0
W3 row 50 0 0 0
W3 row 51 0 0 0
W3 row 52 0 0 0
W3 row 53 0 0 0
W3 row 54 0 0 0
W3 row 55 0 0 0
W3 row 56 0 0 0
W3 row 57 0 0 0
W3 row 58 0 0 0
W3 row 59 0 0 0
W3 row 60 0 0 0
W3 row 61 0 0 0
W3 row 62 0 0 0
W3 row 63 0 0 0
b3 0.0 0.0 0.0
END_EDITS