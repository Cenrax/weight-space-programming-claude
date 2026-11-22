DIAGNOSIS: The main-engine logit wins almost every step (732/1000) and the net regulates vy to about 0 instead of descending. It also fails to cancel its initial drift. So it hovers at y≈0.5–0.9, x≈0.35–0.7, never lands, and is truncated at 1000 steps.

## Why it fails

**What the trace shows**
- The initial push (vx = +0.58) carries the lander to x ≈ 0.72.
- From about step 100 on, vy hovers around 0 (±0.05) while y creeps from 0.9 down to only 0.53 over 900 steps.
- Action 2 is chosen in 73% of steps. That is roughly the duty cycle needed to *hover* with the 20%-weaker engine (thrust ≈ 14 m/s² vs 10 m/s² gravity).
- The policy never commits to a descent. Its lateral correction is weak (x only returns from 0.72 to 0.35), so it never reaches the pad.

**Which weights are responsible**
- The vy input row `W1 row 3` has large weights (±0.4–0.7) into dozens of hidden units.
- These feed output column 2 (main engine) through many sizeable positive `W3[:,2]` entries (rows 7, 24, 37, 38, 40, 53, 62…) plus `b3[2] = +0.092`.
- The result is a strong "vy < 0 → fire main" reflex with no corresponding "y > 0 → allow descent" term. It is essentially a hover controller.
- The side-engine logits respond weakly to x, so position error is barely corrected.

**Why the weaker engine matters for any fix**
- Net upward acceleration is now only about 4 m/s².
- The standard heuristic's descent profile (vy_obs ≈ −(y+0.1)) would demand about 9 m/s² of braking near the top and would crash.
- So any fix must descend more gently.

## The fix: a hand-built heuristic controller

I disable all existing units and implement a version of the Gymnasium heuristic adapted to the weak engine.

**Control law**
- Angle error: A = 0.15·tanh((0.5x+vx)/0.3) − 0.5·angle − ang_vel. This is the angle target clipped smoothly to ±0.3 rad, plus a PD term.
- Hover error: H = 0.15·(0.55|x| − y) − 0.5·vy.
  - The main engine fires when vy_obs < −0.3y − 0.1 + 0.165|x|.
  - Braking from the top therefore needs only about 1.3 m/s².
  - Touchdown is at about 0.75 m/s, and descent takes roughly 250 steps.
- Logits are 0.05 / A / H / −A. Taking the argmax reproduces the heuristic exactly:
  - main engine if H > max(|A|, 0.05);
  - otherwise the left engine if A > 0.05, the right engine if A < −0.05;
  - otherwise do nothing.
- Leg contact adds −5 to both side-engine logits. Combined with H being near 0 at rest on the pad, the lander outputs "do nothing" and goes to sleep.

**Layer 1** (all other units have zero weights and zero bias, so they output exactly 0)

| Unit | Computes | Role |
|---|---|---|
| u0 | tanh(1.667x + 3.333vx) | clipped angle target |
| u1 | tanh(0.2·(−0.5·angle − ang_vel)) | angle PD term, near-linear |
| u2 | tanh(0.3·(−0.15y − 0.5vy)) | hover term, near-linear |
| u3–u8 | tanh(8x ∓ 8c), c = 0.1, 0.3, 0.5 | staircase approximation of \|x\| |
| u9 | tanh(2·legL + 2·legR) | leg contact |

**Layer 2**
- h0 = tanh(0.5·A)
- h1 = tanh(0.5·H)
- h2 = tanh(3·u9)

**Output layer (W3)**
- Row 0 (h0): +2 to logit 1, −2 to logit 3.
- Row 1 (h1): +2 to logit 2.
- Row 2 (h2): −5 to logits 1 and 3.
- All other rows are 0, and b3 = [0.05, 0, 0, 0].

Both A and H pass through the same monotone map 2·tanh(u/2). That map is essentially the identity near the decision thresholds, so the comparisons are preserved.

EDITS:
W1 row 0  1.6667 0 0 8 8 8 8 8 8 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.045 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  3.3333 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.15 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 -0.8 -2.4 -4.0 0.8 2.4 4.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0.075
W2[1,0] = 2.5
W2[2,0] = 0
W2[3,0] = 0
W2[4,0] = 0
W2[5,0] = 0
W2[6,0] = 0
W2[7,0] = 0
W2[8,0] = 0
W2[9,0] = 0
W2[0,1] = 0
W2[1,1] = 0
W2[2,1] = 1.666667
W2[3,1] = 0.004125
W2[4,1] = 0.004125
W2[5,1] = 0.004125
W2[6,1] = -0.004125
W2[7,1] = -0.004125
W2[8,1] = -0.004125
W2[9,1] = 0
W2[0,2] = 0
W2[1,2] = 0
W2[2,2] = 0
W2[3,2] = 0
W2[4,2] = 0
W2[5,2] = 0
W2[6,2] = 0
W2[7,2] = 0
W2[8,2] = 0
W2[9,2] = 3
b2[0] = 0
b2[1] = 0.02475
b2[2] = 0
W3 row 0  0 2 0 -2
W3 row 1  0 0 2 0
W3 row 2  0 -5 0 -5
W3 row 3  0 0 0 0
W3 row 4  0 0 0 0
W3 row 5  0 0 0 0
W3 row 6  0 0 0 0
W3 row 7  0 0 0 0
W3 row 8  0 0 0 0
W3 row 9  0 0 0 0
W3 row 10  0 0 0 0
W3 row 11  0 0 0 0
W3 row 12  0 0 0 0
W3 row 13  0 0 0 0
W3 row 14  0 0 0 0
W3 row 15  0 0 0 0
W3 row 16  0 0 0 0
W3 row 17  0 0 0 0
W3 row 18  0 0 0 0
W3 row 19  0 0 0 0
W3 row 20  0 0 0 0
W3 row 21  0 0 0 0
W3 row 22  0 0 0 0
W3 row 23  0 0 0 0
W3 row 24  0 0 0 0
W3 row 25  0 0 0 0
W3 row 26  0 0 0 0
W3 row 27  0 0 0 0
W3 row 28  0 0 0 0
W3 row 29  0 0 0 0
W3 row 30  0 0 0 0
W3 row 31  0 0 0 0
W3 row 32  0 0 0 0
W3 row 33  0 0 0 0
W3 row 34  0 0 0 0
W3 row 35  0 0 0 0
W3 row 36  0 0 0 0
W3 row 37  0 0 0 0
W3 row 38  0 0 0 0
W3 row 39  0 0 0 0
W3 row 40  0 0 0 0
W3 row 41  0 0 0 0
W3 row 42  0 0 0 0
W3 row 43  0 0 0 0
W3 row 44  0 0 0 0
W3 row 45  0 0 0 0
W3 row 46  0 0 0 0
W3 row 47  0 0 0 0
W3 row 48  0 0 0 0
W3 row 49  0 0 0 0
W3 row 50  0 0 0 0
W3 row 51  0 0 0 0
W3 row 52  0 0 0 0
W3 row 53  0 0 0 0
W3 row 54  0 0 0 0
W3 row 55  0 0 0 0
W3 row 56  0 0 0 0
W3 row 57  0 0 0 0
W3 row 58  0 0 0 0
W3 row 59  0 0 0 0
W3 row 60  0 0 0 0
W3 row 61  0 0 0 0
W3 row 62  0 0 0 0
W3 row 63  0 0 0 0
b3  0.05 0 0 0
END_EDITS