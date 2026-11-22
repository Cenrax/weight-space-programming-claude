DIAGNOSIS: The policy has no altitude-dependent descent schedule. It fires the main engine whenever vy drops slightly below 0, so it hovers at y≈0.55–0.9 with vy≈0 (main 73%). It drifts in x and never lands, ending at the 1000-step limit.

## Why it fails

**What the trace shows.**
- From about step 60 to step 999 the lander sits at y ≈ 0.9 → 0.54 with vy ≈ 0 (±0.04). It loses only about 0.4 in y over 940 steps.
- It drifts out to x ≈ 0.62, then slowly creeps back to x ≈ 0.21.
- It never gets near the ground and is truncated at 1000 steps with return −82. Action counts (main 731/1000) mean it is basically holding a hover.

**What in the weights causes it.**
- The input that drives the network most is vy. Row W1 row 3 has the largest weights in the first layer:
  - unit 26: −0.74
  - unit 47: +0.69
  - unit 41: −0.63
  - unit 61: +0.60
  - unit 43: +0.59
  - units 0, 3, 19, 32, 39: ≈ ±0.53–0.56
- These units feed, through layer 2, into the main-engine logit (W3 column 2). The net effect is that any downward velocity quickly makes "fire main" win.
- Altitude barely enters the network. W1 row 1 has mostly small weights, ~0.1–0.3. So the net brakes descent the same way at y = 0.9 as at y = 0.1.
- The weaker main engine (10.4 instead of 13) adds to this. Holding altitude now needs a ~71% duty cycle, so the "brake vy" behaviour dominates almost all the time. Descent stalls into an equilibrium hover until the time limit.

## The fix: replace the policy with a hard-wired version of the gymnasium heuristic lander

The controller is the gymnasium heuristic, with two changes:
- the target angle is soft-clipped with tanh instead of a hard clip;
- the velocity damping on vy is stronger, so the lander descends more slowly. This suits the weaker engine.

The quantities it computes:
- Target angle: `angle_targ = 0.4·tanh(1.25x + 2.5vx)`.
- Angle error signal: `A = 0.5(angle_targ − angle) − angvel`.
- Hover target: `targ ≈ 0.25·(1.523 − [tanh(4x+1) − tanh(4x−1)])`. This approximates 0.55|x|.
- Hover error signal: `H = 0.5(targ − y) − vy`. Doubling the vy gain gives a target descent speed of `vy ≈ −0.5y − 0.05`. Even with net upward accel of only ~4 m/s² it can still stop in time, and it touches down at about 0.4 m/s.

**Layer 1.** All weights are replaced so that only units 1, 3–9 are active and every other unit is exactly 0:
- units 1, 3, 4, 5 are near-linear copies of y, vy, angle and angular velocity (scale 0.1);
- unit 6 is a leg-contact flag;
- units 7 and 8 build the |x| bump used in the hover target;
- unit 9 is the soft-clipped angle target.

**Layer 2.**
- h2[0] = tanh(2A)
- h2[1] = tanh(2H)
- h2[2] = tanh(leg flag)

**Output.** The logits are [tanh(0.1), A', H', −A'] − 3·legs (the leg penalty applies to the side engines). Here A' = h2[0] = tanh(2A) and H' = h2[1] = tanh(2H).
- Because tanh is monotonic, argmax reproduces the heuristic's decision rule exactly:
  - main engine if H > max(|A|, 0.05);
  - otherwise a side engine by the sign of A, when |A| > 0.05;
  - otherwise do nothing.
- Once a leg touches, the side engines are disabled. The main engine fires only to cushion a fast descent, so the lander can settle and fall asleep.
- All other W3 rows are zeroed.

EDITS:
W1 row 0  0 0 0 0 0 0 0 4 4 1.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  0 0 0 0 0 0 0 0 0 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 0 0 1 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[1,0] = 0
W2[1,1] = -10
W2[1,2] = 0
W2[3,0] = 0
W2[3,1] = -20
W2[3,2] = 0
W2[4,0] = -10
W2[4,1] = 0
W2[4,2] = 0
W2[5,0] = -20
W2[5,1] = 0
W2[5,2] = 0
W2[6,0] = 0
W2[6,1] = 0
W2[6,2] = 1
W2[7,0] = 0
W2[7,1] = -0.25
W2[7,2] = 0
W2[8,0] = 0
W2[8,1] = 0.25
W2[8,2] = 0
W2[9,0] = 0.4
W2[9,1] = 0
W2[9,2] = 0
b2[0] = 0
b2[1] = 0.3808
b2[2] = 0
W3 row 0  0 1 0 -1
W3 row 1  0 0 1 0
W3 row 2  0 -3 0 -3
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
b3  0.0997 0 0 0
END_EDITS