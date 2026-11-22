DIAGNOSIS: The net holds vertical speed slightly positive (vy ≈ +0.02..+0.08) using about 73% main-engine duty, so it never descends. It also lets the initial drift carry it to x≈0.76 and never steers back. After 1000 steps it is still airborne, climbing, off-pad.

**Why it fails (evidence from the trace)**

- **Drift off the pad.** For steps 0–80 the policy fires the main engine almost every step. Meanwhile vx stays around +0.6..+0.85 and it lets the angle swing to +0.33..+0.36. It only bleeds off vx at about x≈0.75, far outside the pad (|x|≤0.2). After that it makes no meaningful effort to return toward x=0; x only creeps back to 0.39 over the next 900 steps.
- **No descent.** From step ~60 on, vy sits at about +0.01..+0.08 and y climbs from 0.97 to 1.66. Action counts are 727 main, 141 left, 132 right. Hovering against gravity with the 20%-weaker engine needs about 70% duty, so the policy is acting as a velocity regulator whose set-point is "vy ≈ 0 or slightly up", not "descend".
- **Where this lives in the weights.** The main-engine logit is favoured by its bias (b3[2]=+0.134) and by many large positive W3 column-2 weights (rows 0, 2, 18, 31, 38, 46, 51, 53). It wins whenever vy is not clearly positive. Nothing in the network produces a "commit to descending" or "steer back to the pad" behaviour, so the episode times out at −188. The behaviour is spread across many units, so patching single weights is not a reliable fix.

**The fix: a hand-built controller inside the same architecture**

I zero all unused first-layer units (tanh(0)=0) and zero all unused W3 rows. The remaining units implement the Gymnasium heuristic lander, retuned for the weaker engine.

First-layer units, kept in tanh's near-linear range with a 0.1 scale where needed:

| Unit | Computes | Purpose |
|---|---|---|
| u0 | 0.1·(−0.5·angle − ang_vel) | linear part of the attitude error |
| u1 | tanh(1.25x + 2.5vx) | angle target, roughly clipped to ±0.4 |
| u2, u3 | tanh(2x−1), tanh(−2x−1) | together give g(x)=u2+u3+2tanh(1), a smooth stand-in for \|x\| |
| u4 | 0.1·(−0.25y − 0.5vy) | linear part of the altitude/speed error |
| u5 | 0.1·(legL+legR) | leg contact |

Second-layer units, each about 0.1× the quantity:

- **v0 = A** = 0.2·u1 − 0.5·angle − ang_vel. This is the heuristic's angle error.
- **v1 = H** = −0.25y − 0.5vy + 0.25·(0.1 + 0.7g) − 0.05·legs. This is the hover error.
  - Main fires when vy falls below about −0.5(y − target) − 0.1.
  - That is a gentler descent profile, which the weaker engine (net braking ≈ 4.4 m/s²) can actually track. Touchdown is at about 0.4–0.75 m/s.
  - The target altitude is raised when the lander is off-centre, so it moves sideways before landing.
- **v2** ≈ 1 if any leg is touching.

Output logits, all scaled ×10:

- logit0 = 0
- logit2 = H − 0.05
- logit1 = A − 0.05 − 10·contact
- logit3 = −A − 0.05 − 10·contact

Taking the argmax of these reproduces the heuristic exactly:

- Main fires if H > |A| and H > 0.05.
- Otherwise the side engine fires according to the sign of A when |A| > 0.05.
- Otherwise do nothing.

On ground contact the side engines are suppressed. The main engine fires only when the lander is still falling fast, so it settles and goes to sleep with action 0. I could not run this, so it is untested.

EDITS:
W1 row 0  0 1.25 2.0 -2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0 -0.025 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  0 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 -1 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 1.0
W2[1,0] = 0.02
W2[2,0] = 0
W2[3,0] = 0
W2[4,0] = 0
W2[5,0] = 0
b2[0] = 0
W2[0,1] = 0
W2[1,1] = 0
W2[2,1] = 0.0175
W2[3,1] = 0.0175
W2[4,1] = 1.0
W2[5,1] = -0.05
b2[1] = 0.029156
W2[0,2] = 0
W2[1,2] = 0
W2[2,2] = 0
W2[3,2] = 0
W2[4,2] = 0
W2[5,2] = 50.0
b2[2] = 0
W3 row 0  0 10 0 -10
W3 row 1  0 0 10 0
W3 row 2  0 -10 0 -10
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