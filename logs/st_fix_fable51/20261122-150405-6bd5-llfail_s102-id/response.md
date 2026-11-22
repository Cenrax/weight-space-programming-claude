DIAGNOSIS: Policy is a pure "hover reflex": vy weights (W1 row 3, |w| up to 0.73) dominate the hidden features and b3[2]=0.125 favours the main engine, so it fires whenever vy<0 and never descends (y stays 1.15–1.67); x error (W1 row 0, small) is ignored, so it drifts to x≈0.7 and times out.

## Why the current network fails

- In the trace the lander never comes down: after the first ~40 steps `vy` is pinned near 0 (+0.00 … +0.06), `y` actually *rises* from 1.16 to 1.67, and the episode ends by the 1000-step time limit with no landing bonus (return −149.8, legs never touch).
- Main engine (action 2) is chosen 581/1000 steps. The output bias `b3 = [-0.082, -0.043, 0.125, -0.028]` already favours action 2, and the largest first-layer weights are all on the `vy` input (`W1 row 3`: 0.733→unit 13, −0.732→unit 21, 0.626→units 44/46, −0.630→unit 32 …). Those units feed W3 column 2 so that any small negative `vy` immediately turns the main engine on: the net has learned "don't fall", not "land".
- Horizontal control is essentially absent: `W1 row 0` (x) weights are mostly |w|<0.3, and the side-engine actions 1 and 3 are used almost equally (211 vs 208) as dithering around angle≈0 rather than steering. So the lander drifts from x=0 to x≈0.74 and never returns toward the pad (|x|≤0.2).
- Net effect: a stable but useless hover far from the pad, which bleeds shaping/fuel reward every step.

## The fix: re-wire the net into the known landing heuristic

I repurpose 8 hidden units of layer 1, 4 units of layer 2, and zero out every other path to the logits (all other W3 rows = 0; all unused layer-1 units get zero weights/bias, so their activation is exactly 0 and their W2 entries are irrelevant).

Layer 1 (features):
- u0 = tanh(1.5x + 3vx) → soft-clipped angle target (0.4·u0 ≈ clip(0.5x+vx, ±0.4))
- u1 = tanh(0.5·angle), u2 = tanh(0.5·ang_vel), u3 = tanh(0.25·y), u4 = tanh(0.5·vy) (near-linear copies)
- u5 = tanh(4x+1), u6 = tanh(−4x+1) → 1.523−u5−u6 is an even bump ≈ |x| (hover-height target 0.28·bump ≈ 0.55|x|)
- u7 = tanh(10·legL + 10·legR) → 1 if any leg touches, else 0

Layer 2:
- P = tanh(0.2u0 − u1 − 2u2 − 8u7) ≈ angle_todo = 0.5(angle_targ − angle) − ang_vel, forced to −1 on ground
- Q = tanh(0.213 − 0.14u5 − 0.14u6 − 2u3 − 8u7) ≈ 0.5(hover_targ − y), forced to −1 on ground
- R = tanh(−u4) ≈ −0.5·vy
- S = tanh(10u7) = leg-contact flag

Logits (k=10): logit0 = 0; logit1 = 10(P − 0.05 + 0.5S); logit3 = 10(−P − 0.05 − 1.5S); logit2 = 10(Q + R + S − 0.05).
In flight (S=0) argmax reproduces exactly: fire main if hover_todo > |angle_todo| and > 0.05; else fire side engine 1/3 if angle_todo > 0.05 / < −0.05; else nothing. Action 1 applies +torque (angle increases) and action 3 −torque, and a positive angle tilts main thrust leftward, so x>0 → positive angle target → drift back to the pad. Once a leg touches, P and Q saturate to −1, logits 1 and 3 become −5.5 (side engines off so the body can settle and Box2D puts it to sleep → +100) and logit2 = 10(−0.5vy − 0.05) only fires the main engine if still falling faster than vy<−0.1.

EDITS:
W1 row 0  1.5 0 0 0 0 4 -4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0.2
W2[1,0] = -1.0
W2[2,0] = -2.0
W2[3,0] = 0.0
W2[4,0] = 0.0
W2[5,0] = 0.0
W2[6,0] = 0.0
W2[7,0] = -8.0
W2[0,1] = 0.0
W2[1,1] = 0.0
W2[2,1] = 0.0
W2[3,1] = -2.0
W2[4,1] = 0.0
W2[5,1] = -0.14
W2[6,1] = -0.14
W2[7,1] = -8.0
W2[0,2] = 0.0
W2[1,2] = 0.0
W2[2,2] = 0.0
W2[3,2] = 0.0
W2[4,2] = -1.0
W2[5,2] = 0.0
W2[6,2] = 0.0
W2[7,2] = 0.0
W2[0,3] = 0.0
W2[1,3] = 0.0
W2[2,3] = 0.0
W2[3,3] = 0.0
W2[4,3] = 0.0
W2[5,3] = 0.0
W2[6,3] = 0.0
W2[7,3] = 10.0
b2[0] = 0.0
b2[1] = 0.213
b2[2] = 0.0
b2[3] = 0.0
W3 row 0  0 10 0 -10
W3 row 1  0 0 10 0
W3 row 2  0 0 10 0
W3 row 3  0 5 10 -15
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
b3  0 -0.5 -0.5 -0.5
END_EDITS