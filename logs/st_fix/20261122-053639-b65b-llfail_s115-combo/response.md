DIAGNOSIS: It hovers instead of landing. It fires main 58% of the time, holding vy≈0 at y≈0.75–1.1 for all 1000 steps. Its vy weights are strong while y feeds in weakly, so height never drives a descent, and the time limit cuts it off at -52.

## Why the network fails

The trace shows a "hold vertical speed at zero" controller, not a landing controller:

- **It never comes down.** y only drops from 1.40 to 0.75 over 1000 steps. Vertical speed sits near zero the whole time (|vy| ≲ 0.05). The legs never touch the ground, and the episode ends by truncation with a return of -52.5.
- **It burns main thrust to hover.** Action counts are main 579, left 213, right 203, nothing 5. The main engine is essentially fired whenever vy becomes even slightly negative.
- **The weights match this behaviour:**
  - The vertical-speed input (W1 row 3) carries some of the largest first-layer weights: W1[3,11]=+0.778, W1[3,51]=-0.778, W1[3,29]=-0.632, W1[3,41]=+0.637, W1[3,12]=+0.547.
  - The altitude input (W1 row 1) is weak, mostly |w| < 0.3. So height barely influences the decision to descend.
  - b3[2]=+0.104 is the largest output bias, so main engine is the default action. This is consistent with the 579 main-engine steps.
- **The result is a mostly vy-driven loop.** The policy brakes any descent at any altitude. Small attitude corrections with the side engines make it drift horizontally, but it never commits to a descent.

## The fix: hard-code the classic heuristic lander

I replace the network's function with Gymnasium's built-in heuristic controller, which normally lands on the pad. That controller computes:

- target angle: angle_targ = clip(0.5·x + vx, ±0.4)
- hover target: hover_targ = 0.55·|x|
- angle error: A = 0.5·(angle_targ − angle) − ang_vel
- hover error: H = 0.5·(hover_targ − y) − 0.5·vy

It then fires main if H > |A| and H > 0.05; otherwise right if A < −0.05; otherwise left if A > 0.05; otherwise nothing.

### How each layer implements it

**Layer 1.** I rewrite every W1 row and b1. Only units 0–7 are used; all other units get zero input and zero bias, so they output 0.

| Unit | Formula | Role |
|---|---|---|
| u0 | tanh(1.25x + 2.5vx) | angle_targ = 0.4·u0, a soft version of the ±0.4 clip |
| u1 | tanh(0.1·angle) | near-linear copy of angle |
| u2 | tanh(0.1·ang_vel) | near-linear copy of angular velocity |
| u3 | tanh(0.1·y) | near-linear copy of y |
| u4 | tanh(0.1·vy) | near-linear copy of vy |
| u5 | tanh(5·legL + 5·legR) | ground-contact flag |
| u6 | tanh(4x − 1) | half of an even, |x|-like bump |
| u7 | tanh(−4x − 1) | other half; 0.38·(u6 + u7 + 1.523) ≈ |x| |

**Layer 2.** Three units do the combining:
- pA = tanh(0.2·u0 − 5·u1 − 10·u2) = tanh(A)
- pH = tanh(0.1045·u6 + 0.1045·u7 + 0.1592 − 5·u3 − 5·u4) = tanh(H). The bias makes the |x| term exactly 0 at x = 0.
- g = tanh(3·u5) ≈ 1 when any leg touches, 0 otherwise.

All other second-layer units receive only zero weights and zero bias, so they output 0.

**Output layer.**
- logits = [tanh(0.05), pA, pH, −pA], plus a contact term g·[0, −10, −0.03, −10].
- Because tanh is monotonic, argmax over [tanh(0.05), tanh(A), tanh(H), −tanh(A)] gives exactly the heuristic's decision rule.
- On leg contact, the side engines are disabled (as in the heuristic). The main engine then only fires to slow a fast fall, which lets the body settle and go to sleep.

EDITS:
W1 row 0 1.25 0 0 0 0 0 4 -4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1 0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3 0 0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6 0 0 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7 0 0 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1 0 0 0 0 0 0 -1 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0 0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1 -5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2 -10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3 0 -5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4 0 -5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6 0 0.1045 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 7 0 0.1045 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2 0 0.1592 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0 0 1 0 -1
W3 row 1 0 0 1 0
W3 row 2 0 -10 -0.03 -10
b3 0.04996 0 0 0
END_EDITS