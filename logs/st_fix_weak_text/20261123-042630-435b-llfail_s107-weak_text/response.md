DIAGNOSIS: The policy never commits to landing. It fires the main engine about 58% of the time and holds vy≈0 at altitude, so it hovers (y fell only 1.4→0.58 in 1000 steps) and gets truncated. The legs never touch.

**Why it fails.** The trace shows a hover loop, not a descent. From around step 40 onward vy stays between -0.07 and +0.05 while y creeps from 1.13 to 0.58. Whenever vy goes slightly negative, the main engine fires (582 of the 1000 actions are action 2). The other steps are side-engine dithering (215 left, 203 right), with |angle| < 0.06 and small x/vx errors.

The output layer is roughly a balance of vy-driven units:
- Many first-layer units have large vy weights (W1 row 3, e.g. -0.752, +0.538, +0.663).
- These feed the main-engine column of W3 (column 2: e.g. W3[32,2] = +0.293, W3[17,2] = -0.318, b3[2] = +0.102).

So the decision is effectively "fire main whenever vy < ~0". The policy has no altitude-dependent descent target. Its vertical set-point is vy≈0 almost regardless of y, so it never comes down.

The 20% weaker engine makes this worse. Hovering now needs about 72% main-engine duty, so the attitude and side-engine terms compete constantly with the main engine. The result is slow, dithering hovering until the 1000-step limit. I can't pin the failure on one weight; it is the overall learned structure.

**Fix: replace the network with a hand-built controller.** I re-implement a version of the gymnasium heuristic lander, retuned for the weak engine. Only 4 hidden units per layer are used; all other units have zero weights and zero bias, so they output 0. The tanh units are scaled so they are nearly linear, except where I want saturation.

First layer:
- **u0 = tanh(1.25x + 2.5vx).** This gives the angle target 0.4·u0 = 0.5x + vx, softly clipped to ±0.4. A positive angle makes main thrust push toward -x.
- **u1 = tanh(0.1·(-0.5·angle - angvel))**, nearly linear.
- **u2 = tanh(0.1·(-0.15y - 0.5vy))**, nearly linear.
- **u3 = tanh(2·(legL + legR))**, a leg-contact flag.

Second layer: v0 = tanh(0.1·u0), v1 = tanh(u1), v2 = tanh(u2), v3 = tanh(2·u3). These pass the signals through, almost linearly for v0–v2.

Output logits:
- **Attitude:** A = 0.5·(angle_target - angle) - angvel. L1 = A and L3 = -A.
- **Main engine:** L2 = -0.15y - 0.5vy + 0.025.
- **Do nothing:** L0 = 0.05 + 10·v3.

The argmax then reproduces the heuristic logic:
- Fire main if the hover error exceeds both 0.05 and |A|.
- Otherwise use a side engine if |A| > 0.05.
- Otherwise do nothing.

**Retuned descent profile.** The vertical target is vy < -0.3y - 0.05, which is gentler than the heuristic's -y - 0.1. By my estimates:
- The required deceleration stays within the weak engine's net of about 4 m/s².
- Touchdown speed is about 0.4–0.5 m/s.
- Descent takes about 330 steps, which leaves time for the lateral loop (time constant about 3.4 s) to centre over the pad.

**After touchdown.** Leg contact makes "do nothing" dominate, so the lander can fall asleep (counted as a success).

I have not tested this edit; the performance figures above are reasoning-based estimates.

EDITS:
W1 row 0  1.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.015 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 2 0 -2
W3 row 1  0 10 0 -10
W3 row 2  0 0 10 0
W3 row 3  10 0 0 0
b3  0.05 0 0.025 0
END_EDITS