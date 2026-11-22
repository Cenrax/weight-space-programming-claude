DIAGNOSIS: The net never commits to descending. It fires the main engine on 58% of steps and keeps vy at about 0 to +0.05, so it slowly climbs from y≈1.2 to 1.8. It drifts to x≈0.67 and never lands, and the 1000-step limit truncates the episode at -154.8.

## Why it fails

The trace shows a policy that only knows how to hover:

- **It never descends.** After the first ~40 steps, vy is almost always between 0 and +0.07, so the lander is rising, not falling. Altitude goes up monotonically from y=1.17 at t=40 to y=1.80 at t=999.
- **It overuses the main engine.** Action 2 is chosen 577 times out of 1000. The output bias b3[2]=+0.134 is the largest output bias. Many hidden units feed column 2 of W3 positively, for example rows 0, 2, 18, 38, 51 and 53 (+0.27 to +0.37). Together these keep the main-engine logit on top whenever the lander is not clearly rising.
- **It does not steer toward the pad.** Altitude (W1 row 1) and x position (W1 row 0) have small, unstructured input weights. The early rightward drift (vx≈+0.6) takes the lander to x≈0.67, and it is never brought back. It ends at x≈0.36, still outside the pad.
- **The reward pattern matches this.** Rewards alternate between about -3 (main-engine cost plus small shaping changes) and about +2. The lander never gets leg contact or the +100 bonus, and the time limit truncates the episode.

## The fix: hard-code the standard LunarLander heuristic into the weights

The controller I embed is the one from `lunar_lander.py`:

- angle_targ = clip(0.5·x + vx, ±0.4)
- hover_targ = 0.55·|x|
- A = 0.5·(angle_targ − angle) − ang_vel
- H = 0.5·(hover_targ − y) − 0.5·vy

The action rule is:

- main engine if H > |A| and H > 0.05;
- otherwise right engine if A < −0.05, left engine if A > 0.05, else do nothing.

The same rule is obtained by taking the argmax of four logits:

| Action | Logit |
|---|---|
| 0 (nothing) | 0.05 |
| 1 (left) | A |
| 2 (main) | H |
| 3 (right) | −A |

**Layer 1.** All other units are zeroed, so they output 0. Units 0–7 compute:

- u0 = tanh(2.5·(0.5x + vx)), so 0.4·u0 is a soft version of the clipped angle target.
- u1..u4 = tanh(0.1·angle), tanh(0.1·ang_vel), tanh(0.1·y), tanh(0.1·vy). These are nearly linear.
- u5 = tanh(2x − 1) and u6 = tanh(−2x − 1). Their sum plus 2·tanh(1) is an even function of x that approximates |x|. Scaled by 0.44, it gives 0.55·|x| for the hover target.
- u7 = tanh(2·(legL + legR)) is a leg-contact indicator.

**Layer 2.** Four units are used:

- v0 = tanh(A), with A = 0.2u0 − 5u1 − 10u2.
- v1 = tanh(H), with H = 0.22(u5 + u6) − 5u3 − 5u4 + 0.3351.

Both pass through the same monotone tanh, so the comparisons H vs ±A and vs the 0.05 threshold are preserved. The threshold becomes b3[0] = tanh(0.05) = 0.04996.

- v2 = tanh(5·u7) adds +5 to the "nothing" logit on leg contact. This disables steering after touchdown, as the heuristic does.
- v3 = tanh(30u7 − 300u4 − 33) re-enables the main engine while legs touch and vy < −0.1. Its contribution to logit 2 is 5·(v3 + 1), which is exactly 0 in normal flight.

**Layer 3.** All other W3 rows are set to zero, so the rest of the network has no effect.

With this policy the lander tilts toward the pad, holds altitude in proportion to its distance from the pad, and descends gently onto it. It then does nothing on contact, so the body can come to rest and go to sleep.

EDITS:
W1 row 0  1.25 0 0 0 0 2 -2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 -1 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  -5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  -10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 -5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 -5 0 -300 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0.22 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6  0 0.22 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 7  0 0 5 30 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2[0] = 0
b2[1] = 0.3351
b2[2] = 0
b2[3] = -33
W3 row 0  0 1 0 -1
W3 row 1  0 0 1 0
W3 row 2  5 0 0 0
W3 row 3  0 0 5 0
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
b3  0.04996 0 5 0
END_EDITS