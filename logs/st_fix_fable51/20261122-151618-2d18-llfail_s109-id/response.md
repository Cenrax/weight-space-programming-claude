DIAGNOSIS: Net never descends: main-engine logit dominates (b3[2]=+0.112, units like h2[29],h2[41] push action 2 whenever vy<0), so it hovers/climbs (579/1000 main burns, y 1.10→1.72), ignores x (drifts to 0.63) and never uses the leg inputs; times out.

## Why the current network fails

The trace shows a pure hover/climb policy, not a lander:

- After the initial fall is arrested (t≈40–70, y≈1.10), vertical speed is held at a slightly positive average (vy ≈ +0.02…+0.06 at most sampled steps) so altitude *increases* monotonically from 1.10 to 1.72 over 900 steps. The policy fires the main engine 579 times (58 %), i.e. above the ≈55 % duty cycle needed to hover, so it slowly gains height instead of losing it.
- The reason is in the output layer: `b3 = [-0.060, -0.033, +0.112, -0.047]` gives "main engine" the largest baseline logit, and many hidden-2 units feed action 2 positively (e.g. `W3[29,2]=0.369`, `W3[41,2]=0.283`, `W3[12,2]=0.260`, `W3[6,2]=0.247`) while being driven mostly by the sign of vy (through first-layer units with large |W1[3,·]|, e.g. columns 31, 34, 52, 56 with weights −0.63, −0.61, −0.66, +0.60). As soon as vy dips slightly negative the net burns; it never lets the lander fall toward the pad.
- There is no useful position control: x drifts from 0 to 0.63 and the side-engine choices (214 left / 207 right) are nearly symmetric noise, so the lateral offset is never corrected.
- The leg inputs (rows 6, 7 of W1) are only wired as small random weights, so even if it touched down nothing would switch the engines off and let the body sleep.

Net result: 1000 steps of hovering, return −152, never a landing.

## The fix: rewire the network into the known-good landing heuristic

I repurpose 8 first-layer units and 4 second-layer units to implement (an approximation of) the reference heuristic from `lunar_lander.py`, and zero out everything else so no leftover features interfere.

Layer 1 (features; all other units get zero weights and bias, so they output exactly 0):
- h1[0] = tanh(1.68·x + 2.8·vx) → smooth version of the clipped angle target: 0.4·h1[0] ≈ clip(0.67x + 1.12vx, ±0.4).
- h1[1] = tanh(0.5·angle), h1[2] = tanh(0.5·ang_vel), h1[3] = tanh(0.25·y), h1[4] = tanh(0.5·vy) — near-linear copies.
- h1[5] = tanh(2x − 0.5), h1[6] = tanh(−2x − 0.5) → h1[5]+h1[6]+0.924 ≈ |x| (smooth abs, for the hover-height target 0.55|x|).
- h1[7] = tanh(10·legL + 10·legR) → g = 1 if any leg touches, else 0.

Layer 2 (S = 2 gain, all other units zero):
- h2[0] = tanh(2·angle_todo − 10g), h2[1] = tanh(−2·angle_todo − 10g), with angle_todo = 0.5·(0.4·h1[0] − angle) − ang_vel.
- h2[2] = tanh(2·hover_todo − 10g), hover_todo = 0.5·(0.55|x| − y) − 0.5·vy (bias 0.508 is the constant from the |x| approximation).
- h2[3] = tanh(−vy + 10g − 10): ≈ −1 in the air, equals tanh(−vy) once a leg touches (the heuristic's "legs down → hover_todo = −0.5·vy" override).

Layer 3: logit0 = tanh(0.1) = 0.0997 (the 0.05 dead-band), logit1 = h2[0], logit3 = h2[1], logit2 = h2[2] + h2[3] + 1.
Because tanh is monotone and every logit uses the same tanh(2·) mapping, argmax reproduces the heuristic exactly: main engine iff hover_todo > |angle_todo| and > 0.05; otherwise left/right engine if |angle_todo| > 0.05; else nothing. When a leg is in contact, the −10g terms drive logits 1, 3 and the air hover unit to −1, leaving only "main engine iff −0.5·vy > 0.05" vs "do nothing", so the lander cushions a hard touchdown, then cuts all engines and goes to sleep → +100 and a successful landing. The |x|-proportional hover target keeps it aloft while the tilt-and-thrust loop drives x to 0, so it settles inside the pad.

EDITS:
W1 row 0  1.68 0 0 0 0 2.0 -2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.8 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 0 10.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 0 10.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 -0.5 -0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.4 -0.4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  -2.0 2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  -4.0 4.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 0 -4.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 0 -2.0 -2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0 0.55 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6  0 0 0.55 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 7  -10.0 -10.0 -10.0 10.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0 0.508 -10.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 1.0 0 0
W3 row 1  0 0 0 1.0
W3 row 2  0 0 1.0 0
W3 row 3  0 0 1.0 0
b3  0.0997 0 1.0 0
END_EDITS