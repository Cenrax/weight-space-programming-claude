DIAGNOSIS: The policy has learned to hover, not land. It fires the main engine about 58% of the time to hold vy near 0 and barely reacts to altitude or x. So it drifts to x≈0.6, hovers at y≈0.8–1.0 for 1000 steps, never touches down, and is truncated.

## Why it fails

The trace shows the problem directly. After about step 60, vy stays near 0 (±0.04) for the rest of the episode. Altitude only creeps down from 1.10 to 0.78 over 940 steps. x settles around 0.33–0.63, well off the pad. Of the 1000 actions, 583 are main-engine firings, and the rest are side-engine dithering. Leg contact never happens.

The weights fit this picture:
- **Altitude has almost no effect.** W1 row 1 (y) has small, mixed-sign weights, mostly |w| < 0.3. Nothing in the network maps "high up" to "descend" or "low and slow" to "cut the engine".
- **Vertical velocity dominates.** W1 row 3 (vy) holds the largest first-layer weights (|w| up to 0.75). The engine logit, helped by the largest output bias b3[2]=+0.089, wins as soon as vy is slightly negative. The result is a vy≈0 hover regulator rather than a descent controller.
- **Horizontal position is barely corrected.** W1 row 0 (x) is weak, max |w|≈0.4. At x≈0.6 the angle stays near 0, so nothing steers the lander back toward the pad.

## The fix

I replace the policy with an exact implementation of Gymnasium's reference heuristic, built inside the same architecture. The heuristic computes:
- angle_targ = clip(0.5·x + vx, ±0.4)
- A = 0.5·(angle_targ − angle) − angvel
- H = 0.5·(0.55·|x| − y) − 0.5·vy

It fires the main engine if H > |A| and H > 0.05. Otherwise it fires the right engine if A < −0.05, or the left engine if A > 0.05.

With logits ∝ (0.05, A, H, −A), argmax reproduces these rules exactly. Layer 2 applies the same monotone tanh to both A and H, so the comparisons are preserved.

**Layer 1 units:**
- u0 = tanh(1.25x + 2.5vx). This is a soft clip, so angle_targ ≈ 0.4·u0.
- u1 ≈ 0.1·(−0.5·angle − angvel), kept in the near-linear range of tanh.
- u2 ≈ 0.1·(−0.5y − 0.5vy), also near-linear.
- u3 = tanh(3·(legL + legR)), a touchdown detector.
- u4–u17 are 14 steep tanh step units at |x| thresholds 0.05, 0.15, …, 0.65 on both sides. They give a smooth |x| ≈ 0.05·(Σs + 12.7034), which is exactly 0 at x=0.

**Layer 2 units:**
- v0 = tanh(0.1·A)
- v1 = tanh(0.1·H)
- v2 = tanh(2·u3)

**Output logits:**
- logit1 = 10·v0 and logit3 = −10·v0
- logit2 = 10·v1
- logit0 = 0.05 + 10·v2

On leg contact, the "do nothing" logit dominates, so the engines cut and the lander settles and goes to sleep. That ends the episode as a success.

All other layer-1 units are zeroed. All other layer-3 rows are zeroed.

EDITS:
W1 row 0  1.25 0 0 0 10 10 10 10 10 10 10 -10 -10 -10 -10 -10 -10 -10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 -0.5 -1.5 -2.5 -3.5 -4.5 -5.5 -6.5 -0.5 -1.5 -2.5 -3.5 -4.5 -5.5 -6.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0.02
W2[0,1] = 0
W2[0,2] = 0
W2[1,0] = 1.0
W2[1,1] = 0
W2[1,2] = 0
W2[2,0] = 0
W2[2,1] = 1.0
W2[2,2] = 0
W2[3,0] = 0
W2[3,1] = 0
W2[3,2] = 2.0
W2[4,0] = 0
W2[4,1] = 0.001375
W2[4,2] = 0
W2[5,0] = 0
W2[5,1] = 0.001375
W2[5,2] = 0
W2[6,0] = 0
W2[6,1] = 0.001375
W2[6,2] = 0
W2[7,0] = 0
W2[7,1] = 0.001375
W2[7,2] = 0
W2[8,0] = 0
W2[8,1] = 0.001375
W2[8,2] = 0
W2[9,0] = 0
W2[9,1] = 0.001375
W2[9,2] = 0
W2[10,0] = 0
W2[10,1] = 0.001375
W2[10,2] = 0
W2[11,0] = 0
W2[11,1] = 0.001375
W2[11,2] = 0
W2[12,0] = 0
W2[12,1] = 0.001375
W2[12,2] = 0
W2[13,0] = 0
W2[13,1] = 0.001375
W2[13,2] = 0
W2[14,0] = 0
W2[14,1] = 0.001375
W2[14,2] = 0
W2[15,0] = 0
W2[15,1] = 0.001375
W2[15,2] = 0
W2[16,0] = 0
W2[16,1] = 0.001375
W2[16,2] = 0
W2[17,0] = 0
W2[17,1] = 0.001375
W2[17,2] = 0
b2[0] = 0
b2[1] = 0.017467
b2[2] = 0
W3 row 0  0 10 0 -10
W3 row 1  0 0 10 0
W3 row 2  10 0 0 0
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