DIAGNOSIS: The no-op logit never wins (action 0 was chosen 0 of 1000 times). Whenever attitude needs no correction, the main engine wins, so gravity is always cancelled. The lander hovers at y≈0.8–1.0, never descends or lands, and drifts until the 1000-step limit.

## Why it fails

- **The trace.** Action counts are 2: 586, 1: 210, 3: 204, and 0: **0**. The policy never coasts.
- **Height and speed stall.** After about t=100, y creeps from 1.0 to 0.78 over 900 steps. Vertical speed vy sits near 0 (±0.03), so the lander hovers instead of descending.
- **Main engine fires on any small sink.** Whenever vy goes slightly negative (−0.02 to −0.06), the main-engine logit wins and kills the descent. Otherwise a side engine wins.
- **Why logit 0 can't compete.**
  - Its bias b3[0] = −0.054, while the main-engine bias b3[2] = +0.103.
  - Logit 0's weights in W3 column 0 are all tiny (|w| < 0.15), while columns 1–3 have weights up to ±0.4.
  - So logit 0 is essentially constant and always beaten by one of the three engine logits.
- **The landing reward is never collected.** The lander never reaches the ground, so it never comes to rest. It drifts out to x≈0.58 and only slowly comes back toward x≈0.2. The return is −58 from shaping and fuel costs.

## Fix: hard-code the classic LunarLander heuristic controller into the network

The target controller is:
- angle_targ = clip(0.5·x + vx, ±0.4)
- hover_targ = 0.55·|x|
- A = 0.5·(angle_targ − angle) − ang_vel
- H = 0.5·(hover_targ − y) − 0.5·vy
- Fire the main engine if H > |A| and H > 0.05.
- Otherwise fire the right engine (action 3) if A < −0.05, the left engine (action 1) if A > 0.05, else do nothing.
- On leg contact, do nothing.

**Layer 1** (all other units are zeroed, so they output 0):
- u0 = tanh(1.25x + 2.5vx). Then 0.4·u0 is a smooth clip of the angle target.
- u1 = tanh(0.1·(−0.5·angle − ang_vel)). This is a linear pass-through of the rest of A.
- u2 = tanh(0.1·(−0.5·y − 0.5·vy)). This is a linear pass-through of the rest of H.
- u3 = tanh(2·(legL + legR)). This is the contact flag.
- u4–u15 = tanh(±10x − 10t), with t = 0.05, 0.15, …, 0.55. Together they form a smooth staircase approximating |x|, built as g(x) = 0.58 + 0.05·Σ.

**Layer 2:**
- hA = tanh(0.1·A)
- hH = tanh(0.1·H)
- hLeg = tanh(2·u3)

**Output layer:**
- L0 = 20·hLeg
- L1 = 10·hA − 0.05
- L2 = 10·hH − 0.05
- L3 = −10·hA − 0.05

Both hA and hH pass through the same monotone function. So "L2 beats L1 and L3" is exactly "H > |A|", and the 0.05 thresholds act as in the heuristic. With no contact, L0 = 0. On contact, L0 ≈ 19 dominates, so the lander goes quiet and falls asleep, which ends the episode as a success.

EDITS:
W1 row 0  1.25 0 0 0 10 10 10 10 10 10 -10 -10 -10 -10 -10 -10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 -0.5 -1.5 -2.5 -3.5 -4.5 -5.5 -0.5 -1.5 -2.5 -3.5 -4.5 -5.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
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
b2[0] = 0
b2[1] = 0.01595
b2[2] = 0
W3 row 0  0 10 0 -10
W3 row 1  0 0 10 0
W3 row 2  20 0 0 0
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
b3  0 -0.05 -0.05 -0.05
END_EDITS