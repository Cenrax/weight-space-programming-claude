DIAGNOSIS: The policy hovers instead of landing. It holds vy≈0 at y≈0.7–0.97 by firing main 73% of the time. That duty cycle matches hovering with the 20%-weaker engine (thrust/weight ≈1.4, so about 1/1.4 ≈ 0.71). It never commits to descending and times out.

**Why it fails**

- **The trace shows hovering, not landing.** From about t=60 onward, vy stays in [-0.05, +0.04]. Altitude creeps down only from 0.95 to 0.66 over 900 steps. The legs never touch, and the episode is truncated with return -85.
- **The main-engine duty cycle is exactly the hover rate.** Main fires on 734 of 1000 steps.
  - The lander mass is about 4.96. One main pulse with power 10.4 gives about 0.28 m/s per step. Gravity removes 0.2 m/s per step.
  - Hovering therefore needs about 0.2/0.28 ≈ 71% duty.
  - The network has learned to null vertical velocity rather than to drive y to 0.
- **Where this lives in the weights.** The main-logit pathway carries a positive bias, b3[2] = +0.104, the largest output bias. Many h2 units also write positively to logit 2 and negatively to logit 1 (W3 rows 0, 2, 4, 8, 20, 21, 22). Together these make "main" the default whenever vy is near zero. No pathway pushes the lander down at altitude.
- **Horizontally it wanders.** It drifts out to x≈0.79 and back. It never stabilises over the pad before the time limit.

**The fix: a hand-built controller**

I replace the policy with a hand-wired version of the Gymnasium heuristic lander, retuned for the weaker engine. All unused hidden units are silenced by zeroing their W1 columns and their W3 rows.

Layer 1 (near-linear features, kept small so tanh stays linear):
- u0 = tanh(2.5·(0.5x + vx)). Then 0.4·u0 is a soft clip of the angle target to ±0.4.
- u1 = tanh(0.1·(−0.5·angle − angvel)).
- u2 = tanh(0.1·(−0.2225·y − 0.625·vy)).
- u3 = tanh(3x − 1) and u4 = tanh(−3x − 1). Their sum is an even function of x. With an offset it approximates the hover target T ≈ 0.55|x|.
- u5 = tanh(5·legL + 5·legR − 2.5). This is a ground-contact gate.

Layer 2 (pre-activations equal the decision quantities, so tanh's monotonicity keeps comparisons exact):
- h2[0] = A = 0.5·(angle_target − angle) − angvel.
- h2[1] = H = 0.2225·(T − y) − 0.625·vy, shifted down by 0.08 when a leg touches.
- h2[2] = G, which is ±1 according to leg contact.

Output logits:
- L0 = 0.05 + 1.5(1+G), the "do nothing" threshold.
- L1 = tanh(A).
- L2 = tanh(H) + 1.5(1+G).
- L3 = −tanh(A).

This gives the following decision rule:

| Situation | Action |
|---|---|
| H > max(0.05, \|A\|) | main engine |
| otherwise, A > 0.05 | left orientation engine |
| otherwise, A < −0.05 | right orientation engine |
| otherwise | do nothing |
| any leg touching | side engines suppressed; main only if falling fast |

Once landed, the lander goes quiet and can fall asleep.

**Why these gains.** The vertical sliding surface is v ≈ −0.4·height − 0.6 m/s. It needs at most about 1.7 m/s² of braking, against roughly 2.9–4 m/s² available from the weak engine even when tilted. The heuristic's stock gains would need about 11 m/s² and would crash after a downward initial kick. The descent should take about 250 steps and touch down near 0.6 m/s. The lander hovers higher while far from the pad, so it has time to correct x before landing.

I could not run any of this, so the timing and touchdown-speed figures are estimates from hand calculation, not measured results.

EDITS:
W1 row 0  1.25 0 0 3 -3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.02225 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.0625 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 -1 -1 -2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0.2
W2[1,0] = 10
W2[2,0] = 0
W2[3,0] = 0
W2[4,0] = 0
W2[5,0] = 0
W2[0,1] = 0
W2[1,1] = 0
W2[2,1] = 10
W2[3,1] = 0.06675
W2[4,1] = 0.06675
W2[5,1] = -0.0405
W2[0,2] = 0
W2[1,2] = 0
W2[2,2] = 0
W2[3,2] = 0
W2[4,2] = 0
W2[5,2] = 5
b2[0] = 0
b2[1] = 0.0617
b2[2] = 0
W3 row 0  0 1 0 -1
W3 row 1  0 0 1 0
W3 row 2  1.5 0 1.5 0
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
b3  1.54996 0 1.5 0
END_EDITS