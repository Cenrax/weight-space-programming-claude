DIAGNOSIS: The net hovers instead of landing. It fires the main engine 73% of the time, holding vy≈0 or slightly positive, so it climbs from y≈1.0 to 1.6. It never descends or steers back to x=0: it drifts to x≈0.98, then crawls until the 1000-step timeout.

## Why it fails

The trace shows two problems.

**It never commits to descending.** From step ~60 on, vy stays between about −0.005 and +0.06. Altitude rises steadily from y=0.99 to y=1.61. The main engine (action 2) was chosen 727 of 1000 times. Whenever vy dips slightly below zero, logit 2 wins again.

Some weights point the same way, though I did not compute the forward pass to confirm which units matter:
- The output bias favours the main engine: b3[2] = +0.135, while the other biases are −0.04 to −0.07.
- Many second-layer units have large weights in the W3 column for action 2 (rows 10, 15, 30, 43, 50 and 58, all around ±0.35).
- These units appear to be driven mostly by the strong vy weights in W1 row 3.

Altitude (W1 row 1, small weights) seems to have little effect. The net has effectively learned "keep vy≈0", which is a hover, not a landing.

**Horizontal control is weak.** The initial push (vx=+0.58) carries the lander to x≈0.98, almost off-screen. After that, x only creeps back by about 0.003 per 10 steps, so it never gets near the pad. The episode ends by truncation with a return of −187.

## The fix: replace the policy with a hand-built controller

I rebuilt the network as the classic Gymnasium heuristic lander, with gains retuned for the 20% weaker engine. The thrust-to-weight ratio is now about 1.4: net braking is about 4.4 m/s² when upright.

**Layer 1.** All unused units get zero weights and zero bias, so they output exactly 0. Six units are used:
- **u0 = tanh(1.25x + 2.5vx).** This is a soft clip: 0.4·u0 approximates the target angle clip(0.5x + vx, ±0.4).
- **u1 = tanh(0.2(−0.5·angle − angvel)).** Linear regime.
- **u2 = tanh(0.1(−0.5y − vy)).** Linear regime. I doubled the velocity gain compared with the heuristic, so braking starts earlier. This matters because the engine is weaker.
- **u3, u4 = tanh(1 ± 3x).** The term 1.523 − u3 − u4 is an even, |x|-like bump. It supplies the hover target ≈ 0.4·g(x), which keeps altitude while the lander is still far from the pad.
- **u5 = tanh(3·legL + 3·legR).** Leg-contact detector.

**Layer 2.** Three units, all kept near the linear regime:
- **h0 ≈ 0.3·A**, where A = 0.5(angle_target − angle) − angvel.
- **h1 ≈ 0.3·H**, where H = 0.5(hover_target − y) − vy.
- **h2 ≈ 1 when a leg is on the ground.**

**Output logits:**
- L0 = 0.15 + 20·h2 ≈ 0.15, plus 20 on leg contact.
- L1 ≈ 3A.
- L2 ≈ 3H.
- L3 ≈ −3A.

Taking the argmax reproduces the heuristic exactly:
- The main engine fires when H > max(|A|, 0.05).
- Otherwise a side engine fires when |A| > 0.05, in the direction set by the sign of A.
- On leg contact the policy does nothing, so the lander settles and goes to sleep (which ends the episode as a landing).

All other W3 rows are zeroed.

**Expected behaviour (estimated by hand, not tested).**
- Descent speed is limited to about 0.5y + 0.05 in observation units, which is 0.375 m/s near the ground.
- With a worst-case initial fall, I estimate the engine engages about 8.7 m up at about 5.3 m/s. Braking then needs only about 3–5 m, so there is margin.
- Tilting toward the pad brings x to 0. The hover target holds altitude until |x| is roughly below 0.2, so touchdown should happen on the pad.

EDITS:
W1 row 0 1.25 0 0 3 -3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3 0 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5 0 -0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6 0 0 0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7 0 0 0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1 0 0 0 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0.06
W2[1,0] = 1.5
W2[2,0] = 0
W2[3,0] = 0
W2[4,0] = 0
W2[5,0] = 0
W2[0,1] = 0
W2[1,1] = 0
W2[2,1] = 3.0
W2[3,1] = -0.06
W2[4,1] = -0.06
W2[5,1] = 0
W2[0,2] = 0
W2[1,2] = 0
W2[2,2] = 0
W2[3,2] = 0
W2[4,2] = 0
W2[5,2] = 3.0
b2[0] = 0
b2[1] = 0.0914
b2[2] = 0
W3 row 0 0 10 0 -10
W3 row 1 0 0 10 0
W3 row 2 20 0 0 0
W3 row 3 0 0 0 0
W3 row 4 0 0 0 0
W3 row 5 0 0 0 0
W3 row 6 0 0 0 0
W3 row 7 0 0 0 0
W3 row 8 0 0 0 0
W3 row 9 0 0 0 0
W3 row 10 0 0 0 0
W3 row 11 0 0 0 0
W3 row 12 0 0 0 0
W3 row 13 0 0 0 0
W3 row 14 0 0 0 0
W3 row 15 0 0 0 0
W3 row 16 0 0 0 0
W3 row 17 0 0 0 0
W3 row 18 0 0 0 0
W3 row 19 0 0 0 0
W3 row 20 0 0 0 0
W3 row 21 0 0 0 0
W3 row 22 0 0 0 0
W3 row 23 0 0 0 0
W3 row 24 0 0 0 0
W3 row 25 0 0 0 0
W3 row 26 0 0 0 0
W3 row 27 0 0 0 0
W3 row 28 0 0 0 0
W3 row 29 0 0 0 0
W3 row 30 0 0 0 0
W3 row 31 0 0 0 0
W3 row 32 0 0 0 0
W3 row 33 0 0 0 0
W3 row 34 0 0 0 0
W3 row 35 0 0 0 0
W3 row 36 0 0 0 0
W3 row 37 0 0 0 0
W3 row 38 0 0 0 0
W3 row 39 0 0 0 0
W3 row 40 0 0 0 0
W3 row 41 0 0 0 0
W3 row 42 0 0 0 0
W3 row 43 0 0 0 0
W3 row 44 0 0 0 0
W3 row 45 0 0 0 0
W3 row 46 0 0 0 0
W3 row 47 0 0 0 0
W3 row 48 0 0 0 0
W3 row 49 0 0 0 0
W3 row 50 0 0 0 0
W3 row 51 0 0 0 0
W3 row 52 0 0 0 0
W3 row 53 0 0 0 0
W3 row 54 0 0 0 0
W3 row 55 0 0 0 0
W3 row 56 0 0 0 0
W3 row 57 0 0 0 0
W3 row 58 0 0 0 0
W3 row 59 0 0 0 0
W3 row 60 0 0 0 0
W3 row 61 0 0 0 0
W3 row 62 0 0 0 0
W3 row 63 0 0 0 0
b3 0.15 0 0 0
END_EDITS