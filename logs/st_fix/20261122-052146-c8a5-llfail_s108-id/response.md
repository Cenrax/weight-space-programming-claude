DIAGNOSIS: The net hovers instead of landing. Its main-engine logit mostly cancels vertical velocity and barely responds to altitude, so it holds y≈0.8–0.9, drifts sideways, never touches down, and times out at 1000 steps.

## Why it fails

The trace shows a policy that brakes but never descends:
- **Altitude stalls.** After the initial fall, y goes 1.0 → 0.78 over about 900 steps while vy stays near 0 (±0.03).
- **Engine use matches hovering.** Main engine fires on 586 of 1000 steps, roughly the duty cycle needed to cancel gravity.
- **Constant fuel cost.** It pays the −0.3 per frame fuel penalty the whole time.
- **No touchdown.** It never gets leg contact or the +100 landing bonus, and the episode is truncated at a return of −58.

In the weights, the vertical decision is dominated by vy, not y:
- **vy input (W1 row 3)** has the largest first-layer weights: up to 0.755, −0.699, 0.657.
- **y input (W1 row 1)** is weak and incoherent: mostly |w| < 0.3.
- **Output bias** b3[2] = +0.103 favours the main engine.

The net effect is "fire main whenever drifting down," regardless of height. That gives a stable hover at any altitude. Lateral control is also weak: x wanders from 0.58 to 0.19 without ever being centred.

## The fix

I replaced the network with an exact implementation of Gymnasium's own heuristic lander, built from hand-set weights. These are reasoned values, not tested.

**Hidden layer 1** (units 0–15; the other units get zero weights and biases, so they output exactly 0):
- **u0 = tanh(0.1·(−0.5·angle − angvel)):** a scaled-down linear feature, small enough to stay in tanh's linear range.
- **u1 = tanh(1.25x + 2.5vx):** gives 0.4·u1 ≈ clip(0.5x + vx, ±0.4), the heuristic's target angle with a soft clip.
- **u2 = tanh(0.1·(−0.5y − 0.5vy)):** another scaled linear feature.
- **u3–u14:** six pairs tanh(±30x − 30b) with b = 0.05, 0.15, …, 0.55. Together they form a smooth staircase giving |x| ≈ 0.6 + 0.05·Σ(pairs).
- **u15 = tanh(3·(legL + legR)):** a leg-contact flag.

**Hidden layer 2:**
- **h0 = tanh(A)**, where A = 0.2·u1 + 10·u0 is the heuristic's angle error ("angle_todo").
- **h1 = tanh(H)**, where H = 0.165 + 0.01375·Σ(u3..u14) + 10·u2 is the heuristic's height error ("hover_todo"), using hover target 0.55|x|.
- **h2 = tanh(2·u15)**, the contact flag.

**Output logits:** [0.05 + 5·h2, h0, h1, −h0].
- Since tanh is monotone, the argmax reproduces the heuristic exactly:
  - main engine if H > |A| and H > 0.05;
  - right engine if A < −0.05;
  - left engine if A > 0.05;
  - otherwise do nothing.
- Once any leg touches, the "do nothing" logit wins by a large margin. The engines cut, so the lander settles and goes to sleep, which counts as success.
- Without this cut, main-engine firing on the ground could keep the lander awake.

The heuristic descends quickly, brakes near the ground, and steers toward x = 0. It hovers higher the further off-centre it is, so it normally lands between the flags.

EDITS:
W1 row 0  0 1.25 0 30 -30 30 -30 30 -30 30 -30 30 -30 30 -30 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  0 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 -1.5 -1.5 -4.5 -4.5 -7.5 -7.5 -10.5 -10.5 -13.5 -13.5 -16.5 -16.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 10
W2[1,0] = 0.2
W2[2,0] = 0
W2[3,0] = 0
W2[4,0] = 0
W2[5,0] = 0
W2[6,0] = 0
W2[7,0] = 0
W2[8,0] = 0
W2[9,0] = 0
W2[10,0] = 0
W2[11,0] = 0
W2[12,0] = 0
W2[13,0] = 0
W2[14,0] = 0
W2[15,0] = 0
W2[0,1] = 0
W2[1,1] = 0
W2[2,1] = 10
W2[3,1] = 0.01375
W2[4,1] = 0.01375
W2[5,1] = 0.01375
W2[6,1] = 0.01375
W2[7,1] = 0.01375
W2[8,1] = 0.01375
W2[9,1] = 0.01375
W2[10,1] = 0.01375
W2[11,1] = 0.01375
W2[12,1] = 0.01375
W2[13,1] = 0.01375
W2[14,1] = 0.01375
W2[15,1] = 0
W2[0,2] = 0
W2[1,2] = 0
W2[2,2] = 0
W2[3,2] = 0
W2[4,2] = 0
W2[5,2] = 0
W2[6,2] = 0
W2[7,2] = 0
W2[8,2] = 0
W2[9,2] = 0
W2[10,2] = 0
W2[11,2] = 0
W2[12,2] = 0
W2[13,2] = 0
W2[14,2] = 0
W2[15,2] = 2
b2[0] = 0
b2[1] = 0.165
b2[2] = 0
W3 row 0  0 1 0 -1
W3 row 1  0 0 1 0
W3 row 2  5 0 0 0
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
b3  0.05 0 0 0
END_EDITS