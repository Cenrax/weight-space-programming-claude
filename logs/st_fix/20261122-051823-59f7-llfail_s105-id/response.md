DIAGNOSIS: The policy has learned to hover. Its main-engine logit tracks vertical velocity, not altitude, so it holds vy≈0 at y≈1.0–1.1 and never descends. It drifts at x≈0.1–0.57 for all 1000 steps and is truncated, never landing.

**Why it fails**

- **The trace shows a hover, not a descent.** By step ~60 the lander has stopped falling at y≈1.08. From then until step 999, y slowly rises from 1.02 to 1.18. vy flickers around 0. Main-engine firings (578 of 1000 steps) are interleaved with side-engine corrections. Legs never touch, and the episode ends by time limit with return −93.6.
- **The weights fit this picture.** The first-layer weights from vy (W1 row 3, many entries of about ±0.5) are much larger than those from y (W1 row 1, mostly about ±0.2). The output bias also favours the main engine (b3[2]=+0.12 against b3[0]=−0.073). As a result the main logit acts as a "cancel vertical velocity" controller at any altitude. There is no term that makes "high up" mean "allow falling", so hovering is a stable fixed point.
- **Horizontal control is weak.** The lander drifts out to x≈0.57 and only slowly creeps back, so even a descent would often miss the pad.

**The fix: rewrite the net as the standard LunarLander heuristic controller**

I wipe the old features and use a handful of hidden units, mostly in tanh's near-linear range:

- **Layer 1:**
  - u0 = tanh(1.25x + 2.5vx), so 0.4·u0 is a soft-clipped version of the target angle 0.5x + vx, limited to ±0.4.
  - u1 = tanh(0.1(−0.5·angle − ang_vel)), a near-linear term.
  - u2 = tanh(0.66 + 3x) and u3 = tanh(0.66 − 3x). Then F = 1.157 − u2 − u3 is an even function of x, and 0.4F ≈ 0.55|x|, the hover target height.
  - u4 = tanh(0.1(−0.5y − 0.5vy)), a near-linear term.
  - u5 = tanh(leg_L + leg_R), a contact indicator.
  - All other units get zero weights and bias, so they output 0.
- **Layer 2:**
  - A ≈ 0.1·angle_todo, where angle_todo = 0.5(target angle − angle) − ang_vel.
  - H ≈ 0.1·hover_todo, where hover_todo = 0.5(0.55|x| − y) − 0.5vy.
  - G relays the leg-contact indicator.
  - All other units get zero inputs and bias, so they output 0 and the unchanged W3 rows don't matter.
- **Logits:**
  - L0 = 0.05 + G.
  - L1 = 10A (≈ angle_todo).
  - L2 = 10H (≈ hover_todo).
  - L3 = −10A.

Taking the argmax reproduces the heuristic's rules. It fires the main engine if hover_todo > |angle_todo| and hover_todo > 0.05. Otherwise it fires the right engine if angle_todo < −0.05, the left engine if angle_todo > 0.05, and does nothing otherwise.

When a leg touches, the G bonus (≈0.64–0.74) makes "do nothing" win. This mirrors the heuristic's behaviour of cutting control on contact, so the lander settles, goes to sleep, and ends with a successful landing.

The controller tilts toward the pad (positive angle pushes left, matching x>0), hovers higher when far from centre, and descends slowly near the pad (vy ≈ −y − 0.1). The result should be gentle touchdowns inside |x| ≤ 0.2.

EDITS:
W1 row 0  1.25 0 3 -3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0.66 0.66 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.02 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 -0.02 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 -0.02 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0.0231 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 10 0 -10
W3 row 1  0 0 10 0
W3 row 2  1 0 0 0
b3  0.05 0 0 0
END_EDITS