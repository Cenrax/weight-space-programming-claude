DIAGNOSIS: The net never commits to descending. It fires the main engine whenever vy drops slightly below 0, whatever the altitude, so it hovers or climbs (y 1.0→1.53). Its weak x-feedback leaves it parked at x≈0.5–0.75, off the pad, until the 1000-step limit.

## Why it fails

- **The trace shows a hover, not a landing.** The main engine fires on 728 of 1000 steps. From t≈60 on, vy sits near 0 or slightly positive (+0.01 to +0.06) at every altitude, and y creeps up from 0.98 to 1.53. The network behaves as a "keep vy ≈ 0" regulator rather than a descent controller.
- **Altitude barely affects the main-engine decision.** The y input (W1 row 1) has small weights, mostly |w| < 0.3. The vy input (W1 row 3) has much larger ones (±0.4 to 0.73). This is consistent with the trace: the decision to fire tracks vy and ignores how high the lander is.
- **Horizontal correction is too weak.** The x weights (W1 row 0) are small, around ±0.1 to 0.3. Early on the lander drifted to x≈0.75 under its initial push and then sat at x≈0.46–0.75, never steering back to the pad.
- **The weaker engine rules out a lightly patched copy of the standard heuristic.** At MAIN_ENGINE_POWER = 10.4, thrust-to-weight drops from about 1.75 to about 1.4. Net braking is only about 4 m/s². The standard heuristic's descent profile (vy target ≈ −y) would need about 12 m/s² of braking from the start height. It would crash in this deployment.

## The fix: a hand-wired heuristic controller

I replaced the network with a hand-built controller, re-tuned for the weak engine. All hidden units I don't use are zeroed (weights and biases 0, so their outputs are 0 and contribute nothing).

**Layer 1 units** (tanh, kept in their near-linear range where needed):

| Unit | Formula | Meaning |
|---|---|---|
| h0 | tanh(1.25x + 2.5vx) | angle target / 0.4, which also clips the target to ±0.4 rad |
| h1 | tanh(−0.5·angle − angvel) | angle and spin damping |
| h2 | tanh(−0.15y − 0.5vy) | vertical tracking term |
| h3, h4 | tanh(±2.5x − 1) | combined, they give an even bump Δ ≈ |x| |
| h5 | tanh(10·legL + 10·legR − 5) | ±1 leg-contact flag |

**Derived quantities:**
- A = 0.2·h0 + h1. This is the heuristic's "angle_todo": how much the lander should rotate.
- H = h2 + 0.3·Δ. This is the vertical command. Its descent target is vy ≈ −0.3y + 0.6Δ − 0.1.
  - The slope 0.3 (instead of the standard 1) caps the braking needed at about 1.3–2 m/s². The weak engine can supply that with margin.
  - The +0.6Δ term keeps the lander high when it is off-centre. It can only touch down once |x| ≲ 0.2.

**Layer 2 units** (steep tanh with gain 50, so they act as switches):
- p = [A > 0.05] means "rotate one way"; q = [A < −0.05] means "rotate the other way".
- r = [H > 0.05] means "need upward thrust".
- s1 = [H > A] and s2 = [H > −A]. Together they mean H > |A|, i.e. thrust takes priority over rotation.
- p, q and r are suppressed by −200 when either leg touches the ground. After touchdown the lander does nothing and settles until Box2D puts it to sleep.

**Logits:**
- logit0 = 0.2 (do nothing).
- logit1 = 0.5p + 0.5 (left engine).
- logit3 = 0.5q + 0.5 (right engine).
- logit2 = r + s1 + s2 − 1 (main engine). This equals 2 only when all three switches are on; otherwise it is ≤ 0.

The resulting policy is: fire main if H > 0.05 and H > |A|; else fire the right engine if A < −0.05; else the left engine if A > 0.05; else do nothing.

EDITS:
W1 row 0  1.25 0 0 2.5 -2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.15 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 -1 -1 -5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  10 -10 0 -10 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  50 -50 0 -50 50 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 0 50 50 50 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 0 15 15 15 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 0 15 15 15 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  -100 -100 -100 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  -102.5 -102.5 -79.652 22.848 22.848 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 0.5 0 0
W3 row 1  0 0 0 0.5
W3 row 2  0 0 1 0
W3 row 3  0 0 1 0
W3 row 4  0 0 1 0
b3  0.2 0.5 -1 0.5
END_EDITS