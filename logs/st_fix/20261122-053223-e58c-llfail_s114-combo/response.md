DIAGNOSIS: The policy never picks "do nothing" and fires the main engine about 58% of steps, which cancels gravity. It hovers at y≈0.66–1.1 with vy≈0, drifts to x≈0.3–0.57 (off the pad), never touches down, and is truncated at 1000 steps.

## Why it fails

- **It hovers instead of landing.** In the trace, vy stays near 0 (between −0.06 and +0.03) from about step 50 until the end, while y falls only from 1.12 to 0.66 over 950 steps.
- **It never coasts.** The action counts are 0 for action 0, 210 for action 1, 584 for action 2 and 206 for action 3. A main-engine duty cycle of roughly 58% is almost exactly what it takes to hold altitude, so the lander barely descends.
- **The output layer is biased against coasting.** The no-op logit has a negative bias, `b3[0] = -0.097`, while the main-engine bias is positive, `b3[2] = +0.092`. Column 0 of W3 has only small weights, so logit 0 almost never wins.
- **The hidden layers carry no usable "descend" signal.** Inputs y and vy feed all 72 hidden units through weights of mixed sign (W1 rows 1 and 3). The net effect drives the output toward main engine whenever vy goes slightly negative.
- **Horizontal control is weak.** It lets x drift out to +0.57 and then only slowly creeps back to about 0.3. That is still outside the pad (|x| ≤ 0.2).
- **No rest state is reached.** It never touches the ground, so the lander never falls asleep and the episode ends by time limit with a return of −43.6.

## The fix

I replace the network with an exact implementation of Gymnasium's reference heuristic controller.

- `angle_targ = clip(0.5·x + vx, ±0.4)`
- `angle_todo = 0.5·(angle_targ − angle) − ang_vel`
- `hover_todo = 0.5·(0.55|x| − y) − 0.5·vy`
- Fire main if `hover_todo > |angle_todo|` and `hover_todo > 0.05`.
- Otherwise fire right if `angle_todo < −0.05`, or left if `angle_todo > 0.05`.
- Otherwise do nothing.
- When a leg touches the ground, do nothing.

**Layer 1.** All other weights and biases are 0, so every other hidden unit outputs exactly 0.

| Unit | Activation | Purpose |
|---|---|---|
| u0 | tanh(1.25x + 2.5vx) | Smooth clip; 0.4·u0 ≈ angle_targ |
| u1 | tanh(0.1·angle) | Near-linear pass-through of angle |
| u2 | tanh(0.1·ang_vel) | Near-linear pass-through of ang_vel |
| u3 | tanh(0.1·y) | Near-linear pass-through of y |
| u4 | tanh(0.1·vy) | Near-linear pass-through of vy |
| u5, u6 | tanh(3x−1), tanh(−3x−1) | Their sum is an even function of x; 0.35·(sum + 1.523) ≈ 0.55\|x\| |
| u7 | tanh(2·(legL + legR)) | Leg contact |

**Layer 2.**

| Unit | Pre-activation | Meaning |
|---|---|---|
| h0 | 0.2·u0 − 5·u1 − 10·u2 | tanh(angle_todo) |
| h1 | 0.175·u5 + 0.175·u6 − 5·u3 − 5·u4 + 0.2665 | tanh(hover_todo) |
| h2 | 3·u7 | Contact flag |

**Output layer.**

| Logit | Value |
|---|---|
| L0 (do nothing) | tanh(0.05) ≈ 0.05, plus 10·h2 |
| L1 (left engine) | h0 |
| L2 (main engine) | h1 |
| L3 (right engine) | −h0 |

**Why the argmax reproduces the heuristic.**
- Every logit compares values passed through the same monotone function, tanh. So the argmax gives exactly the heuristic's decision regions: main if H > |A| and H > 0.05, otherwise right if −A > 0.05, otherwise left if A > 0.05, otherwise do nothing.
- On ground contact, the +10 added to L0 dominates every other logit, so the engines cut out and the lander settles and sleeps.

EDITS:
W1 row 0  1.25 0 0 0 0 3 -3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 -1 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  -5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  -10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 -5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 -5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0.175 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6  0 0.175 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 7  0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0.2665 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 1 0 -1
W3 row 1  0 0 1 0
W3 row 2  10 0 0 0
b3  0.05 0 0 0
END_EDITS