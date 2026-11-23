DIAGNOSIS: The net never commits to descending. Altitude (y) barely affects it, so it acts as a velocity-hold hoverer: main engine on whenever vy<0, about 58% duty. It hangs at y≈1.2–1.8, drifts to x≈0.4–0.7 and times out without ever landing.

**Why it fails**

- **What the trace shows.** Over 1000 steps the lander never goes below y≈1.16. vy hovers around 0 to +0.05, so it is slowly climbing. It fires the main engine 577 times, and it ends at x≈0.39, outside the pad. There is no crash and no landing, just a hover until truncation, which costs about −148 in fuel and shaping penalties.
- **Altitude has little influence.** The weights from y (W1 row 1) are all small (|w| ≤ 0.42).
- **Vertical speed dominates.** The weights from vy (W1 row 3) are much larger, e.g. unit 32 = −0.839, unit 61 = +0.699, unit 41 = +0.649, unit 47 = +0.641. Through layer 2 these drive logit 2 (main engine) up as soon as vy turns negative.
- **Net effect.** The policy regulates vy≈0 instead of steering toward the target state (low y, x≈0). Nothing in the weights says "descend when high". The weaker engine (about 14 m/s² of thrust against 10 m/s² of gravity) makes any marginal descent logic even less likely to produce a landing.
- **Horizontal drift goes uncorrected.** The initial vx of +0.58 carries the lander to x≈0.74. It then only slowly drifts back, because there is no position-seeking term strong enough.

**The fix: hard-code a landing controller (Gymnasium heuristic, retuned) into the MLP**

Layer 1 keeps 8 units. All other layer-1 units get zero weights and bias, so they output exactly 0. The used units are:

| Unit | Formula | Purpose |
|---|---|---|
| u0 | tanh(1.25x + 2.5vx) | soft-clipped angle target: angle_targ ≈ 0.4·u0 |
| u1 | tanh(0.5·angle) | near-linear pass-through |
| u2 | tanh(0.5·angvel) | near-linear pass-through |
| u3 | tanh(0.3y) | near-linear pass-through |
| u4 | tanh(0.5vy) | near-linear pass-through |
| u5 | tanh(3x − 1) | with u6, an even "soft-\|x\|": g = u5 + u6 + 1.523 |
| u6 | tanh(−3x − 1) | see u5 |
| u7 | tanh(2(legL + legR)) | leg contact |

Layer 2 uses 3 units. All other layer-2 units get zero input weights and bias, so they output 0.

- **v0 = tanh(angle_todo)**, where angle_todo = 0.2u0 − u1 − 2u2. This equals 0.5·(angle_targ − angle) − angvel.
- **v1 = tanh(hover_todo)**, where hover_todo = 0.08(u5 + u6) + 0.1218 − 0.667u3 − u4. This equals 0.2·(0.4g − y) − 0.5vy.
  - The commanded descent rate is gentler than the original heuristic's. The target vy is 0.4·(targ − y), which needs at most about 2.2 m/s² of braking at the top. That stays within the weaker engine's roughly 4 m/s² net capacity.
  - The lander still reaches the ground in about 200–300 steps.
  - The soft-|x| term keeps it higher while it is off-pad, giving time to steer back.
- **v2 = tanh(3·u7)**, the leg-contact signal.

Output logits:

- logit0 = 0.5 + 30·v2
- logit1 = 10·v0
- logit2 = 10·v1
- logit3 = −10·v0

Because v0 and v1 pass through the same monotone tanh, the argmax reproduces the heuristic exactly:

- **Main engine** if hover_todo > |angle_todo| and hover_todo > 0.05 (tanh(0.05) ≈ 0.05).
- **Otherwise the side engine**, chosen by the sign of angle_todo with a 0.05 dead zone.
- **Otherwise nothing.**

On any leg contact, logit0 (≈30) dominates, so all engines cut and the lander can come to rest and fall asleep. The lander steers toward x=0 by tilting up to 0.4 rad, and its descent speed shrinks to about 0.75 m/s near touchdown.

EDITS:
W1 row 0  1.25 0 0 0 0 3.0 -3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 0 2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 0 2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 -1.0 -1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  -1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  -2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 -0.6667 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 -1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0.08 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6  0 0.08 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 7  0 0 3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0.1218 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 10.0 0 -10.0
W3 row 1  0 0 10.0 0
W3 row 2  30.0 0 0 0
b3  0.5 0 0 0
END_EDITS