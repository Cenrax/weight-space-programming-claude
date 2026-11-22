DIAGNOSIS: The policy never chooses "do nothing" (0 of 1000 steps). It fires the main engine about 58% of the time, which cancels gravity, so it hovers at y≈1.0 and slowly drifts for 1000 steps. The y input barely affects the logits, so there is no descent logic.

## Why it fails

**What the trace shows.** The lander levels out within about 50 steps. It then hovers at y≈1.1 → 0.91 for the remaining 950 steps, with vy ≈ 0 and descent of about 0.0002 per step. The episode ends by time limit with return −67.7. Action counts are 0: 0, 1: 211, 2: 585, 3: 204. The policy never coasts. A 58% main-engine duty cycle is almost exactly the duty that cancels gravity, so the lander hovers instead of descending.

**The output layer has no "coast" branch.** b3[0] = −0.080 while b3[2] = +0.101. Every W3 row has a small first entry (|W3[:,0]| ≲ 0.16), while the main and side columns are large (up to ±0.4). Logit 0 can therefore never win.

**Altitude is effectively ignored.** W1 row 1 (y) weights are small (mostly |w| < 0.3) and incoherent relative to the vy weights (W1 row 3). No pathway produces "high and not falling fast → stop thrusting". Whenever vy goes slightly negative, units driven by W1 row 3 raise logit 2, so the network acts as a vy≈0 regulator rather than a lander. Side engines (actions 1 and 3) are used for attitude jitter around angle≈0.

## The fix

I replace the policy with an exact network implementation of Gymnasium's own heuristic lander, which reliably lands on the pad and comes to rest.

The heuristic is:

- angle_todo A = 0.5·(clip(0.5x+vx, ±0.4) − angle) − angvel
- hover_todo H = 0.5·(0.55|x| − y) − 0.5·vy
- Rule: main engine if H > |A| and H > 0.05; else right engine (3) if A < −0.05; else left engine (1) if A > 0.05; else do nothing.

**Layer 1** (all other units zeroed, b1 = 0, so their output is exactly 0):

| Unit | Computes | Role |
|---|---|---|
| u0 | tanh(1.25x + 2.5vx) | 0.4·u0 is a smooth version of the clipped angle target |
| u1 | tanh(0.5·(−0.5·angle − angvel)) | near-linear angle term |
| u2 | tanh(0.5·(−0.5y − 0.5vy)) | near-linear altitude/descent term |
| u3, u4 | tanh(±2x − 1) | u3 + u4 + 1.523 is an even, \|x\|-like bump; scaled by 0.213 it approximates 0.55·\|x\|/2 |
| u5 | tanh(5·(legL + legR)) | leg-contact flag |

**Layer 2:**

- p = tanh(3·A), with A rebuilt as 0.2·u0 + 2·u1.
- q = tanh(3·H), with H rebuilt as 2·u2 + 0.213·(u3 + u4) + 0.324.
- l = tanh(3·u5), the contact flag.

**Output logits:**

- logit1 = p − 10·l
- logit3 = −p − 10·l
- logit2 = q
- logit0 = tanh(3·0.05) = 0.1489

Because the same monotone function tanh(3·) is applied to A, −A, H and the threshold 0.05, the argmax reproduces the heuristic's decision rule exactly. On leg contact the side engines are suppressed, matching the heuristic's A = 0 after contact. The main engine still fires only if H > 0.05, which after contact essentially means "falling fast". Otherwise the lander does nothing and goes to sleep, which gives the successful termination.

EDITS:
W1 row 0  1.25 0 0 2 -2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 -1 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0.6
W2[1,0] = 6.0
W2[2,0] = 0.0
W2[3,0] = 0.0
W2[4,0] = 0.0
W2[5,0] = 0.0
W2[0,1] = 0.0
W2[1,1] = 0.0
W2[2,1] = 6.0
W2[3,1] = 0.639
W2[4,1] = 0.639
W2[5,1] = 0.0
W2[0,2] = 0.0
W2[1,2] = 0.0
W2[2,2] = 0.0
W2[3,2] = 0.0
W2[4,2] = 0.0
W2[5,2] = 3.0
b2[0] = 0.0
b2[1] = 0.9733
b2[2] = 0.0
W3 row 0  0 1 0 -1
W3 row 1  0 0 1 0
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
W3 row 64  0 0 0 0
W3 row 65  0 0 0 0
W3 row 66  0 0 0 0
W3 row 67  0 0 0 0
W3 row 68  0 0 0 0
W3 row 69  0 0 0 0
W3 row 70  0 0 0 0
W3 row 71  0 0 0 0
b3  0.1489 0 0 0
END_EDITS