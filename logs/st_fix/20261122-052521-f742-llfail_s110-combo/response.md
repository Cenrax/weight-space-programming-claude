DIAGNOSIS: The policy never descends. It holds vy≈0 by firing the main engine 58% of the time and hovers at y≈1.0 for all 1000 steps. Its altitude input (W1 row 1) is weak and nothing drives it down to the pad. I replaced it with the Gymnasium heuristic lander, built exactly from a few hidden units.

## Why it fails

The trace shows the lander hovering, not crashing:
- From step 50 onward, y only creeps from about 1.14 to 0.94, while vy stays within about ±0.04.
- Action counts are 584 main, 360 side and 56 do-nothing.
- Each step costs fuel, and the episode is truncated at 1000 steps with a return of −71.7. The legs never touch.

The weights show why:
- **Velocity input dominates.** The vy input (W1 row 3) has the largest first-layer weights, up to ±0.80 (units 6, 14, 5, 49). The main-engine logit has the largest output bias, b3[2] = +0.114. Together the net acts as a vertical-velocity regulator that cancels any downward speed.
- **Altitude input is weak.** The y input (W1 row 1) has only small weights (|w| ≲ 0.33). Being high above the pad therefore never produces a "descend" command.
- **The hover is stable.** The net learned to hover safely, not to land.
- **Side engines chatter.** Actions 1 and 3 alternate around angle ≈ 0, wasting reward without moving x toward 0.

## The fix

I rebuild the network to compute the Gymnasium heuristic lander exactly in its linear regime. That heuristic computes:
- angle_targ = clip(0.5x + vx, ±0.4)
- A = 0.5·(angle_targ − angle) − angvel
- H = 0.275·|x| − 0.5y − 0.5vy

It then fires the main engine if H > |A| and H > 0.05, else the right engine if A < −0.05, else the left engine if A > 0.05, else nothing. This rule is exactly argmax over the logits [0.05, A, H, −A], so it can be implemented linearly.

**Layer 1.** All other W1 weights and b1 values are set to 0, so the unused layer-1 units output 0.

| Unit | Computes | Role |
|---|---|---|
| 0 | tanh(1.25x + 2.5vx) | Soft clip: 0.4·this ≈ angle_targ |
| 1 | tanh(0.1·(−0.5·angle − angvel)) | Linear part of A |
| 2 | tanh(0.1·(−0.5y − 0.5vy)) | Linear part of H |
| 3, 4 | tanh(3x ± 0.9) | Their difference is a bump; ⅙·(bump(0) − bump(x)) ≈ 0.275·\|x\| |
| 5 | tanh(3·(legL + legR)) | Leg contact |

**Layer 2.** b2 is set to 0 except for unit 1, so the unused layer-2 units output 0.

| Unit | Computes |
|---|---|
| 0 | ≈ 0.1·A |
| 1 | ≈ 0.1·H, with the bump constant in b2[1] = 0.02388 |
| 2 | Legs signal |

**Output layer.**
- logit0 = 0.05 (from b3).
- logit1 = 10·a − 10·legs.
- logit2 = 10·h − 0.1·legs.
- logit3 = −10·a − 10·legs.

On ground contact the side engines are disabled. The main engine fires only on a hard downward speed, so the lander settles and goes to sleep. This follows the heuristic's leg override.

EDITS:
W1 row 0 1.25 0 0 3 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6 0 0 0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7 0 0 0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1 0 0 0 0.9 -0.9 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0 0.02 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3 0 -0.01667 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4 0 0.01667 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2 0 0.02388 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0 0 10 0 -10
W3 row 1 0 0 10 0
W3 row 2 0 -10 -0.1 -10
b3 0.05 0 0 0
END_EDITS