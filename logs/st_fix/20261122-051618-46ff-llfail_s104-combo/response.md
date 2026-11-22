DIAGNOSIS: The net never commits to descending. It fires the main engine in 58% of steps even while climbing (vy>0), so it slowly rises (y 1.40→1.74) and drifts right to x≈0.8. It hovers until the 1000-step limit. Main-vs-side choice ignores altitude and vertical speed.

## Why it fails

The trace shows a hover-and-drift failure, not a crash:

- **Climbing instead of descending.** From about t=40 onward, vy is ≥0 almost every time it is printed, yet action 2 (main engine) is still the most common choice. Main fires 579 times out of 1000. Altitude climbs steadily from y=1.19 to y=1.74. Nothing in the policy says "you are too high, let go of the throttle."
- **No pull toward the pad.** The angle and side-engine actions only damp angle and horizontal speed locally. Early on vx≈0.6 carries the lander to x≈0.8, and it never steers back.
- **Cause in the logits.** The main-engine logit is supported by a positive bias (b3[2]=+0.145) and many layer-2 units with positive W3[:,2]. It is not strongly driven by the altitude/vertical-speed inputs (W1 rows 1 and 3). So the network has learned "keep thrusting enough to stay up", which means hovering.
- **Result.** The leg-contact reward and the +100 landing bonus are never reached. The episode is truncated at -155.

## The fix: hard-wire the classic heuristic lander controller

The reference heuristic is:

- angle_targ = clip(0.5·x + vx, ±0.4)
- angle_todo A = 0.5·(angle_targ − angle) − ang_vel
- hover_todo H = 0.5·(0.55|x| − y) − 0.5·vy
- Rule: fire main if H > |A| and H > 0.05; else right engine if A < −0.05; else left engine if A > 0.05; else nothing.

This rule is exactly the argmax of four logits:

- logit0 = 0.05
- logit1 = A
- logit2 = H
- logit3 = −A

This works because max(A, −A) = |A|.

**Layer 1.** All other units are zeroed so they output 0. Six units are used:

| Unit | Computes | Purpose |
|---|---|---|
| u0 | tanh(1.25x + 2.5vx) | 0.4·u0 ≈ the clipped angle target (tanh does the clipping) |
| u1 | tanh(0.3·(−0.5·angle − ang_vel)) | near-linear angle term |
| u2 | tanh(0.3·(−0.5y − 0.5vy)) | near-linear hover term |
| u3 | tanh(1.5x + 0.9) | half of a bump in x |
| u4 | tanh(1.5x − 0.9) | other half; 1.4326 − (u3 − u4) is an even bowl ≈ |x|, scaled to give 0.55|x| at x=0.5 |
| u5 | tanh(legL + legR) | leg contact detector |

**Layer 2.** Three units are used:

- **z_H (unit 0):** tanh(0.3·H). Pre-activation = u2 − 0.11625·u3 + 0.11625·u4 + 0.1665.
- **z_A (unit 1):** tanh(0.3·A). Pre-activation = 0.06·u0 + u1.
- **z_G (unit 2):** tanh(u5), the leg-contact signal.

**Output layer.**

- logit2 = 3.333·z_H.
- logit1 = +3.333·z_A and logit3 = −3.333·z_A.
- logit0 = 0.05 + 1.5·z_G.

All layers stay in their near-linear range. H and A pass through the same monotonic compression, so the comparisons H > |A| are preserved.

**After touchdown.** Once a leg touches, logit0 jumps by about 1. The lander then stops firing and comes to rest, which makes the body go to sleep and ends the episode with +100. Before touchdown, H already fires the main engine whenever vy < −0.1 near the ground, so the touchdown is soft.

I have not run this; it is worked out by reasoning only, so success rate is a prediction, not a measured result.

EDITS:
W1 row 0  1.25 0 0 1.5 1.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.15 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.15 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.15 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0.9 -0.9 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0
W2[1,0] = 0
W2[2,0] = 1.0
W2[3,0] = -0.11625
W2[4,0] = 0.11625
W2[5,0] = 0
W2[0,1] = 0.06
W2[1,1] = 1.0
W2[2,1] = 0
W2[3,1] = 0
W2[4,1] = 0
W2[5,1] = 0
W2[0,2] = 0
W2[1,2] = 0
W2[2,2] = 0
W2[3,2] = 0
W2[4,2] = 0
W2[5,2] = 1.0
b2[0] = 0.1665
b2[1] = 0
b2[2] = 0
W3 row 0  0 0 3.333 0
W3 row 1  0 3.333 0 -3.333
W3 row 2  1.5 0 0 0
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
W3 row 64  0 0 0 0
W3 row 65  0 0 0 0
W3 row 66  0 0 0 0
W3 row 67  0 0 0 0
W3 row 68  0 0 0 0
W3 row 69  0 0 0 0
W3 row 70  0 0 0 0
W3 row 71  0 0 0 0
b3  0.05 0 0 0
END_EDITS