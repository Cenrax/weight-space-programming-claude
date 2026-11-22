DIAGNOSIS: The net acts as a vertical-speed regulator that holds vy≈0 almost regardless of height, so it hovers. It fires main 58% of steps, sinks y 1.40→0.64 in 1000 steps, never lands and times out at x≈0.18 with return -42.6.

## Why it fails

**What the trace shows.** The policy flies sideways to x≈0.5 and then hovers for the rest of the episode:

- Vertical speed stays near zero (vy ≈ -0.01 to -0.05, sometimes positive).
- Height drops only from 1.40 to 0.64 in 1000 steps.
- Main-engine use is 578 of 1000 steps, and side-engine use is 422, alternating between actions 1 and 3.
- The legs never touch the ground, so the episode ends by the time limit (truncation), never by the lander going to sleep.

**Where in the weights.** I can't attribute the behaviour exactly without running the net, but the first layer suggests why:

- The height input `W1 row 1` has small weights (mostly |w| < 0.3).
- The vertical-speed input `W1 row 3` has much larger ones (0.4–0.74, e.g. units 3, 19, 26, 43, 47, 61).
- The main-engine logit therefore seems to respond mainly to vy and hardly to y. The result is a "keep vy ≈ 0" hover controller with no descent schedule tied to altitude.
- On top of that, the angle and side-thrust logic has the lander sliding slowly back and forth.

The reward shaping gives roughly zero net reward for hovering. The lander never collects the +100 for landing or the +10 per leg in contact.

## The fix

I replace the policy with the reference Gymnasium heuristic lander, written into the existing weights.

**Target controller (the heuristic):**

- angle_targ = clip(0.5·x + vx, ±0.4)
- angle_todo = 0.5·(angle_targ − angle) − ang_vel
- hover_todo = 0.5·(0.55|x| − y) − 0.5·vy
- Choose action 2 (main) if hover_todo > |angle_todo| and hover_todo > 0.05.
- Otherwise choose 3 if angle_todo < −0.05, or 1 if angle_todo > 0.05.
- Otherwise choose 0 (do nothing).

**Turning the rule into logits.** This decision rule is exactly the argmax of:

- L0 = 0
- L1 = angle_todo − 0.05
- L3 = −angle_todo − 0.05
- L2 = hover_todo − 0.05

**Layer 1.** Only six units are used; all other units get zero weights and zero bias, so they output 0.

| Unit | Formula | Purpose |
|---|---|---|
| u0 | tanh(2.5·(0.5x + vx)) | 0.4·u0 is a smooth version of the clipped angle target |
| u1 | tanh(0.2·(−0.5·angle − ang_vel)) | nearly linear |
| u2 | tanh(4x − 0.5) | together with u3 approximates \|x\| |
| u3 | tanh(−4x − 0.5) | 0.3·(u2 + u3 + 0.924) ≈ 0.55\|x\| |
| u4 | tanh(0.2·(y + vy)) | nearly linear |
| u5 | tanh(0.5·(leg_L + leg_R)) | leg-contact signal |

**Layer 2.** Three units are used:

- v0 = tanh(0.5·angle_todo), with weights 0.1 from u0 and 2.5 from u1.
- v1 = tanh(0.5·hover_todo), with weights 0.075 from u2 and u3, −1.25 from u4, and bias 0.0693.
- v2 = tanh(u5), which carries the leg-contact signal.

Because v0 and v1 use the same tanh scaling, the comparison hover_todo vs |angle_todo| is preserved exactly.

**Output layer.**

- logit1 = 2·v0 − 10·v2 − 0.05
- logit3 = −2·v0 − 10·v2 − 0.05
- logit2 = 2·v1 − 0.15·v2 − 0.05
- logit0 = 0
- All other W3 rows are set to zero, so the unused layer-2 units have no effect.

**Behaviour on ground contact.** When a leg touches, the side engines are strongly suppressed, mirroring the heuristic's angle_todo = 0. The main engine fires only if the lander is still sinking (vy ≲ −0.13). This lets the lander settle and go to sleep, which is the success condition.

**Expected behaviour.** The lander should steer toward x = 0 while holding altitude, descend at a rate proportional to its height, and settle on the pad well inside 1000 steps.

EDITS:
W1 row 0  1.25 0 4 -4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0 0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 -0.5 -0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0.1
W2[1,0] = 2.5
W2[2,0] = 0
W2[3,0] = 0
W2[4,0] = 0
W2[5,0] = 0
W2[0,1] = 0
W2[1,1] = 0
W2[2,1] = 0.075
W2[3,1] = 0.075
W2[4,1] = -1.25
W2[5,1] = 0
W2[0,2] = 0
W2[1,2] = 0
W2[2,2] = 0
W2[3,2] = 0
W2[4,2] = 0
W2[5,2] = 1.0
b2[0] = 0
b2[1] = 0.06932
b2[2] = 0
W3 row 0  0 2 0 -2
W3 row 1  0 0 2 0
W3 row 2  0 -10 -0.15 -10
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
b3  0 -0.05 -0.05 -0.05
END_EDITS