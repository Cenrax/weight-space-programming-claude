DIAGNOSIS: The net fires the main engine almost every step (120/124) and barely uses the side engines. Its early negative tilt pushes it right, vx grows to ~0.98 and it never centres or levels, so it drifts off-screen at x≥1 (-100). It is not a real feedback controller.

## Why it fails

**What the trace shows.**
- Action 2 wins on essentially every step. The 4 side firings are not visible at the 10-step sampling.
- For the first ~70 steps the angle is negative (down to -0.17). With a negative angle, the main-engine impulse points along (−sin a, cos a), so it pushes the lander toward +x.
- vx therefore grows from 0.58 to about 0.98 and x runs away. The policy never answers x>0, vx>0 with a counter-tilt to the left early enough. The angle only turns positive after x>0.6, which is too late.
- Vertically it just hovers and sinks slowly under constant thrust. vy stays around −0.2 to −0.5 regardless of altitude, which suggests altitude has little effect on the throttle.
- The episode ends when x≥1 (out of viewport), scored as a crash.

**What I can and cannot pin on specific weights.** I did not trace individual hidden units through to the logits, so I cannot name the exact weights responsible. The large weights from vy and angle into layer 1 (for example W1 row 3 entries of about ±0.6) feed a hidden mix in which the action-2 logit dominates throughout. The 20% weaker engine (10.4) only makes this worse: thrust/weight is about 1.44, which leaves little margin.

## Fix: replace the policy with a hand-built controller

I rebuild the network as a version of the Gymnasium heuristic lander, adapted to the weak engine.

**Layer 1: feature units.** All unused units get zero weights and bias, so they output exactly 0.
- u0..u3 are near-linear copies of the inputs, each `tanh(0.1·input)`: u0 = y, u1 = vy, u2 = angle, u3 = angular velocity.
- u4 = tanh(1.25x + 2.5vx) is a soft clip of the target angle `0.5x + vx` to about ±0.4.
- u5..u12 are four tanh pairs, `tanh(10x ∓ 10c)` with c = 0.1, 0.3, 0.5, 0.7. Together they approximate |x|, used for the hover target 0.55|x|.
- u13 = tanh(10·legL + 10·legR − 5) is a leg-contact indicator.

**Layer 2: comparator units (K = 40, leg gate L = 100).** The controller quantities are:
- A = 0.5·(clip(0.5x + vx) − angle) − angular velocity
- H = 0.275|x| − 0.5y − 1.0·vy

The heuristic uses 0.5·vy in H. I use 1.0·vy so the target descent is slower: about 0.06 m/s per step of deceleration is needed, against about 0.088 available from the weak engine.

Six units compare these quantities:
- p = [H > A], q = [H > −A], r = [H > 0.05]
- m = [A < −0.05] and n = [A > 0.05]; both are forced off when a leg is touching.
- r2 = [vy < −0.1], active only when a leg is touching.

**Output layer.**
- logit2 = 10·(p + q + r + r2 − 1)
- logit3 = 5m
- logit1 = 5n
- logit0 = 0

This gives the following behaviour:
- **In the air:** the main engine fires if H > |A| and H > 0.05. Otherwise the right engine fires if A < −0.05, the left engine if A > 0.05, and nothing otherwise.
- **On the legs:** the side engines are disabled and the main engine fires only if vy < −0.1. At rest the policy outputs 0, so the lander can fall asleep.

EDITS:
W1 row 0  0 0 0 0 1.25 10 10 10 10 10 10 10 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  0 0 0 0 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 0 0 0 0 0 0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 0 0 0 0 0 0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 -1 1 -3 3 -5 5 -7 7 -5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  -200 -200 -200 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  -400 -400 -400 -200 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  200 -200 0 0 200 -200 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  400 -400 0 0 400 -400 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  -8 8 0 0 -8 8 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  1.1 1.1 1.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6  -1.1 -1.1 -1.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 7  1.1 1.1 1.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 8  -1.1 -1.1 -1.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 9  1.1 1.1 1.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 10  -1.1 -1.1 -1.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 11  1.1 1.1 1.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 12  -1.1 -1.1 -1.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 13  50 50 -50 50 -50 -50 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  58.8 58.8 -43.2 -52 -52 -52 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 0 10 0
W3 row 1  0 0 10 0
W3 row 2  0 0 10 0
W3 row 3  0 0 10 0
W3 row 4  0 0 0 5
W3 row 5  0 5 0 0
b3  0 0 -10 0
END_EDITS