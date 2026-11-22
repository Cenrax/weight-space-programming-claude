DIAGNOSIS: It hovers forever. Altitude y barely reaches the output (W1 row 1 weights are ~0.1–0.3) while vy dominates (W1 row 3 up to ±0.8). The net learned "hold vy≈0", not "descend": it fired main 584/1000 steps at y≈1.0–1.1 and was truncated at t=1000.

**Why it fails**

The trace shows a hovering controller, not a landing controller.

- After the first ~40 steps, vy stays in about ±0.04 for the whole episode.
- y sinks only from 1.15 to 0.94 over about 950 steps.
- The main engine fires on 58% of steps, which is exactly enough to cancel gravity.
- x drifts slowly (0.68 back to 0.10), and the legs never touch the ground.

Looking at the weights:

- **y has weak influence.** Its fan-in to layer 1 (W1 row 1) is small.
- **vy has strong influence.** Its fan-in (W1 row 3) is large: for example units 12 (0.803), 18 (-0.745) and 13 (0.701).
- **The output bias favours the main engine.** b3[2] = +0.114 is the largest output bias.

The result is a feedback loop that regulates vertical speed to about zero at whatever height the lander happens to be. Nothing in the network drives "lower is better until touchdown". Lateral and angle corrections only jitter around this hover. The return of −71.7 comes from fuel use and from never collecting the leg and landing bonuses.

**The fix: hard-code Gymnasium's own heuristic lander into the network**

The heuristic is:

- angle_targ = clip(0.5x + vx, ±0.4)
- hover_targ = 0.55|x|
- A = (angle_targ − angle)/2 − angvel
- H = (hover_targ − y)/2 − vy/2

The decision rule is:

- Fire main if H > |A| and H > 0.05.
- Otherwise fire right (action 3) if A < −0.05.
- Otherwise fire left (action 1) if A > 0.05.
- Otherwise do nothing.

This rule is an argmax over the logits [0.05, A, H, −A], so a linear readout implements it.

**Layer 1 (units 6–63 are silenced by zero weights and bias):**

| Unit | Computes | Role |
|---|---|---|
| u0 | tanh(1.25x + 2.5vx) | Smooth clip: angle_targ ≈ 0.4·u0 |
| u1 | tanh(−0.1·angle − 0.2·angvel) | Small slope, so ≈ 0.2·(−angle/2 − angvel) |
| u2 | tanh(−0.1y − 0.1vy) | Small slope, so ≈ 0.2·(−y/2 − vy/2) |
| u3 | tanh(3x + 0.9) | With u4, forms a bump around x = 0 |
| u4 | tanh(3x − 0.9) | 0.15·(1.4326 − u3 + u4) ≈ 0.275\|x\| = hover_targ/2 |
| u5 | tanh(2·(legL + legR) − 1) | Ground-contact detector |

**Layer 2:**

- v0 = tanh(5·A), using A = 0.2·u0 + 5·u1.
- v1 = tanh(5·H), using H = 0.2149 − 0.15·u3 + 0.15·u4 + 5·u2.
- v2 = tanh(5·u5), which is about ±1 for contact / no contact.

Because v0 and v1 pass through the same odd, monotone tanh, the comparison H > |A| is preserved exactly. The 0.05 threshold becomes tanh(0.25) = 0.2449.

**Output layer:**

- logit0 = 0.2449 + 5·(v2 + 0.999), placed in b3[0]. On leg contact this term dominates, so the lander does nothing and settles until it sleeps.
- logit1 = v0
- logit2 = v1
- logit3 = −v0
- All other W3 rows are set to zero.

I could not run this edit, so it is untested.

EDITS:
W1 row 0 1.25 0 0 3 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1 0 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3 0 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5 0 -0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6 0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7 0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1 0 0 0 0.9 -0.9 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 1.0
W2[1,0] = 25.0
W2[2,0] = 0.0
W2[3,0] = 0.0
W2[4,0] = 0.0
W2[5,0] = 0.0
W2[0,1] = 0.0
W2[1,1] = 0.0
W2[2,1] = 25.0
W2[3,1] = -0.75
W2[4,1] = 0.75
W2[5,1] = 0.0
W2[0,2] = 0.0
W2[1,2] = 0.0
W2[2,2] = 0.0
W2[3,2] = 0.0
W2[4,2] = 0.0
W2[5,2] = 5.0
b2[0] = 0.0
b2[1] = 1.0745
b2[2] = 0.0
W3 row 0 0 1 0 -1
W3 row 1 0 0 1 0
W3 row 2 5 0 0 0
W3 row 3 0 0 0 0
W3 row 4 0 0 0 0
W3 row 5 0 0 0 0
W3 row 6 0 0 0 0
W3 row 7 0 0 0 0
W3 row 8 0 0 0 0
W3 row 9 0 0 0 0
W3 row 10 0 0 0 0
W3 row 11 0 0 0 0
W3 row 12 0 0 0 0
W3 row 13 0 0 0 0
W3 row 14 0 0 0 0
W3 row 15 0 0 0 0
W3 row 16 0 0 0 0
W3 row 17 0 0 0 0
W3 row 18 0 0 0 0
W3 row 19 0 0 0 0
W3 row 20 0 0 0 0
W3 row 21 0 0 0 0
W3 row 22 0 0 0 0
W3 row 23 0 0 0 0
W3 row 24 0 0 0 0
W3 row 25 0 0 0 0
W3 row 26 0 0 0 0
W3 row 27 0 0 0 0
W3 row 28 0 0 0 0
W3 row 29 0 0 0 0
W3 row 30 0 0 0 0
W3 row 31 0 0 0 0
W3 row 32 0 0 0 0
W3 row 33 0 0 0 0
W3 row 34 0 0 0 0
W3 row 35 0 0 0 0
W3 row 36 0 0 0 0
W3 row 37 0 0 0 0
W3 row 38 0 0 0 0
W3 row 39 0 0 0 0
W3 row 40 0 0 0 0
W3 row 41 0 0 0 0
W3 row 42 0 0 0 0
W3 row 43 0 0 0 0
W3 row 44 0 0 0 0
W3 row 45 0 0 0 0
W3 row 46 0 0 0 0
W3 row 47 0 0 0 0
W3 row 48 0 0 0 0
W3 row 49 0 0 0 0
W3 row 50 0 0 0 0
W3 row 51 0 0 0 0
W3 row 52 0 0 0 0
W3 row 53 0 0 0 0
W3 row 54 0 0 0 0
W3 row 55 0 0 0 0
W3 row 56 0 0 0 0
W3 row 57 0 0 0 0
W3 row 58 0 0 0 0
W3 row 59 0 0 0 0
W3 row 60 0 0 0 0
W3 row 61 0 0 0 0
W3 row 62 0 0 0 0
W3 row 63 0 0 0 0
b3 5.240 0 0 0
END_EDITS