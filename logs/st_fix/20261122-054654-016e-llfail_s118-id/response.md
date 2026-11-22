DIAGNOSIS: The policy hovers instead of landing. The main-engine logit (b3[2]=+0.135 plus many h2 units) wins in every near-hover state, so vy stays at about +0.03 and the lander climbs. Nothing steers x back to the pad. It times out at y≈1.77, x≈0.4.

## Why the original network fails

**The trace shows hovering, not landing.**
- In the first ~40 steps the policy brakes the initial fall with the main engine (action 2).
- From about t=50 onward, vy stays slightly positive, roughly +0.01 to +0.07, in almost every logged row.
- As a result, y rises steadily from 1.16 to 1.77 over 950 steps.
- The main engine fires on 577 of 1000 steps, which is far more than the ~40–50% duty cycle that only cancels gravity.
- The legs never touch the ground. The episode is truncated at 1000 steps with a return of −147.8, mostly from the 0.3-per-frame fuel cost and the growing distance penalty.

**The output layer is biased toward thrust.**
- b3[2] = +0.135 is the largest output bias.
- Many h2 units have large positive weights into the main-engine logit, for example W3 rows 10, 13, 43 and 58 (+0.25 to +0.37).
- These units are active in calm, level, slow states, so "fire main" wins whenever |vy| is small.
- Nothing in the network makes descent the default when the craft is high and slow. The y input (W1 row 1) has only small weights, so altitude barely changes the decision.

**There is no position control.**
- The lander drifts out to x≈0.74 and only creeps back to x≈0.39.
- Near-zero vx and angle produce only small side-engine preferences, so the network never builds a tilt that would carry it toward x=0.

## The fix

I rewired the network to implement the well-known Gymnasium heuristic lander exactly, apart from small tanh approximation errors. The heuristic computes:

- `angle_targ = clip(0.5x + vx, ±0.4)`
- `angle_todo = 0.5·angle_targ − 0.5·angle − ang_vel`
- `hover_todo = 0.275|x| − 0.5y − 0.5vy`
- If a leg touches the ground, `angle_todo = 0` and `hover_todo = −0.5vy`.

The key observation is that the heuristic's decision rule is an argmax over linear logits:
- L0 = 0
- L1 = angle_todo − 0.05
- L2 = hover_todo − 0.05
- L3 = −angle_todo − 0.05

This rule fires the main engine when hover_todo exceeds both |angle_todo| and 0.05. Otherwise it fires right if angle_todo < −0.05, fires left if angle_todo > 0.05, and does nothing otherwise.

**Layer 1.** All unused units get zero weights and zero bias, so their output is tanh(0) = 0.
- **u0:** tanh(1.25x + 2.5vx). Multiplied by 0.4, this is a soft version of the clipped angle target.
- **u1:** tanh(0.1·(−0.5·angle − ang_vel)). The small gain keeps it in tanh's linear range.
- **u2:** tanh(0.1y).
- **u3:** tanh(0.1vy).
- **u4:** tanh(20·(legL + legR) − 10). This is a sharp ±1 contact detector.
- **u5–u24:** tanh(±10x − 10b) for b = 0.05, 0.15, …, 0.95. Summed together they form a smooth staircase approximating |x|.

**Layer 2.** Units 0–3 are kept in the near-linear regime. Contact is handled with a saturating gate.
- **g0:** tanh(0.1·angle_todo − 10·contact).
- **g1:** a ±1 contact indicator.
- **g2:** tanh(0.2·(0.275|x| − 0.5y) − 10·contact).
- **g3:** tanh(−0.1vy).

**Output layer.** Combining g1 with the biases cancels the saturated value of g0 and g2 when a leg is down:
- L1 = 10·g0 + 5·g1 + 4.95
- L3 = −(10·g0 + 5·g1) − 5.05
- L2 = 5·g2 + 2.5·g1 + 5·g3 + 2.45
- L0 = 0

Without ground contact, these reproduce the heuristic. With contact, the side engines are disabled and the main engine only brakes falling (vy < −0.1). Once the lander is resting, action 0 wins, so the lander can fall asleep and the episode ends with a landing.

EDITS:
W1 row 0  1.25 0 0 0 0 10 10 10 10 10 10 10 10 10 10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 -10 -0.5 -1.5 -2.5 -3.5 -4.5 -5.5 -6.5 -7.5 -8.5 -9.5 -0.5 -1.5 -2.5 -3.5 -4.5 -5.5 -6.5 -7.5 -8.5 -9.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0.02
W2[0,1] = 0
W2[0,2] = 0
W2[0,3] = 0
W2[1,0] = 1.0
W2[1,1] = 0
W2[1,2] = 0
W2[1,3] = 0
W2[2,0] = 0
W2[2,1] = 0
W2[2,2] = -1.0
W2[2,3] = 0
W2[3,0] = 0
W2[3,1] = 0
W2[3,2] = 0
W2[3,3] = -1.0
W2[4,0] = -5
W2[4,1] = 10
W2[4,2] = -5
W2[4,3] = 0
W2[5,0] = 0
W2[5,1] = 0
W2[5,2] = 0.00275
W2[5,3] = 0
W2[6,0] = 0
W2[6,1] = 0
W2[6,2] = 0.00275
W2[6,3] = 0
W2[7,0] = 0
W2[7,1] = 0
W2[7,2] = 0.00275
W2[7,3] = 0
W2[8,0] = 0
W2[8,1] = 0
W2[8,2] = 0.00275
W2[8,3] = 0
W2[9,0] = 0
W2[9,1] = 0
W2[9,2] = 0.00275
W2[9,3] = 0
W2[10,0] = 0
W2[10,1] = 0
W2[10,2] = 0.00275
W2[10,3] = 0
W2[11,0] = 0
W2[11,1] = 0
W2[11,2] = 0.00275
W2[11,3] = 0
W2[12,0] = 0
W2[12,1] = 0
W2[12,2] = 0.00275
W2[12,3] = 0
W2[13,0] = 0
W2[13,1] = 0
W2[13,2] = 0.00275
W2[13,3] = 0
W2[14,0] = 0
W2[14,1] = 0
W2[14,2] = 0.00275
W2[14,3] = 0
W2[15,0] = 0
W2[15,1] = 0
W2[15,2] = 0.00275
W2[15,3] = 0
W2[16,0] = 0
W2[16,1] = 0
W2[16,2] = 0.00275
W2[16,3] = 0
W2[17,0] = 0
W2[17,1] = 0
W2[17,2] = 0.00275
W2[17,3] = 0
W2[18,0] = 0
W2[18,1] = 0
W2[18,2] = 0.00275
W2[18,3] = 0
W2[19,0] = 0
W2[19,1] = 0
W2[19,2] = 0.00275
W2[19,3] = 0
W2[20,0] = 0
W2[20,1] = 0
W2[20,2] = 0.00275
W2[20,3] = 0
W2[21,0] = 0
W2[21,1] = 0
W2[21,2] = 0.00275
W2[21,3] = 0
W2[22,0] = 0
W2[22,1] = 0
W2[22,2] = 0.00275
W2[22,3] = 0
W2[23,0] = 0
W2[23,1] = 0
W2[23,2] = 0.00275
W2[23,3] = 0
W2[24,0] = 0
W2[24,1] = 0
W2[24,2] = 0.00275
W2[24,3] = 0
b2[0] = -5
b2[1] = 0
b2[2] = -4.94857
b2[3] = 0
W3 row 0  0 10 0 -10
W3 row 1  0 5 2.5 -5
W3 row 2  0 0 5 0
W3 row 3  0 0 5 0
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
b3  0 4.95 2.45 -5.05
END_EDITS