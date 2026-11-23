DIAGNOSIS: The output layer pushes logit 2 above logits 0 and 1 for every state, so the policy always applies +1 torque. Constant torque only moves the hanging equilibrium. It adds no net energy, so the swing never grows and the episode times out.

## Why it fails

- **The output layer is degenerate.**
  - In every row of `W3`, the weights to actions 0 and 1 are nearly equal, and the weight to action 2 has the opposite sign and slightly larger size. Examples: row 10 is `0.122 0.119 -0.171`, row 36 is `-0.106 -0.117 0.170`.
  - So `logit2 − logit0 ≈ −2·(logit0 contribution)`. Together with `b3 = [-0.079, -0.085, +0.104]`, this gives action 2 a margin that the hidden state never overturns.
  - The trace shows exactly this: action 2 on all 500 steps.
- **Constant +1 torque does nothing useful.**
  - Linearising the "book" dynamics about the hanging position, a constant torque of +1 just shifts the equilibrium to about θ1 ≈ −0.07 and θ2 ≈ +0.27.
  - The trace matches: sin_t1 hovers around −0.1 and sin_t2 around +0.3.
  - The power delivered by the motor is τ·dθ2. With τ fixed, this integrates to about zero over each oscillation.
  - The result is a small beating oscillation (|dt1| < 0.4, |dt2| < 0.8) that never grows. Truncation at 500 steps follows.

## The fix: energy pumping

The motor's power input is dE/dt = τ·dθ2. Applying τ = sign(dθ2) therefore adds energy as fast as the ±1 torque limit allows.

Near the bottom, the linearised dynamics have two modes:
- a slow mode (period about 17 steps) in which both links swing the same way, with θ2 ≈ 2.8·θ1;
- a fast mode (period about 11 steps) in which the links swing in opposite directions, with θ2 ≈ −1.8·θ1.

A switching signal s = dθ2 + c·dθ1 pumps both modes whenever c < 1.79. I use c = 0.3. This keeps the policy close to energy-greedy, with a small bias toward the slow "whole-chain swing" mode.

My estimates from the linearised model:
- Pumping the slow mode alone would need roughly 85 or more steps just to reach the minimum energy for the target (24.5 J above hanging).
- Near-greedy pumping gets there in roughly 40–55 steps.
- From then on, energy keeps rising, so the outer link whipping over the top while link 1 is high becomes likely within the 100-step budget.

I could not simulate this, so these step counts are estimates, not tested results.

**How it is implemented**
- **Hidden unit h1[0]** = tanh(3·dθ1 + 10·dθ2). All other inputs to this unit and its bias are set to zero.
- **Hidden unit h2[0]** = tanh(5·h1[0]). Every other `W2[i,0]` and `b2[0]` are set to zero. This unit keeps the sign of s.
- **Output layer:**
  - Row 0 of `W3` is set to `[-10, 0, 10]`, and all other rows are set to zero.
  - `b3` is set to `[0, -1, 0]`.
  - So the policy chooses action 2 if s > 0 and action 0 if s < 0. Action 1 is never chosen, and an exact tie goes to action 0.

EDITS:
W1[0,0] = 0.0
W1[1,0] = 0.0
W1[2,0] = 0.0
W1[3,0] = 0.0
W1[4,0] = 3.0
W1[5,0] = 10.0
b1[0] = 0.0
W2[0,0] = 5.0
W2[1,0] = 0.0
W2[2,0] = 0.0
W2[3,0] = 0.0
W2[4,0] = 0.0
W2[5,0] = 0.0
W2[6,0] = 0.0
W2[7,0] = 0.0
W2[8,0] = 0.0
W2[9,0] = 0.0
W2[10,0] = 0.0
W2[11,0] = 0.0
W2[12,0] = 0.0
W2[13,0] = 0.0
W2[14,0] = 0.0
W2[15,0] = 0.0
W2[16,0] = 0.0
W2[17,0] = 0.0
W2[18,0] = 0.0
W2[19,0] = 0.0
W2[20,0] = 0.0
W2[21,0] = 0.0
W2[22,0] = 0.0
W2[23,0] = 0.0
W2[24,0] = 0.0
W2[25,0] = 0.0
W2[26,0] = 0.0
W2[27,0] = 0.0
W2[28,0] = 0.0
W2[29,0] = 0.0
W2[30,0] = 0.0
W2[31,0] = 0.0
W2[32,0] = 0.0
W2[33,0] = 0.0
W2[34,0] = 0.0
W2[35,0] = 0.0
W2[36,0] = 0.0
W2[37,0] = 0.0
W2[38,0] = 0.0
W2[39,0] = 0.0
W2[40,0] = 0.0
W2[41,0] = 0.0
W2[42,0] = 0.0
W2[43,0] = 0.0
W2[44,0] = 0.0
W2[45,0] = 0.0
W2[46,0] = 0.0
W2[47,0] = 0.0
W2[48,0] = 0.0
W2[49,0] = 0.0
W2[50,0] = 0.0
W2[51,0] = 0.0
W2[52,0] = 0.0
W2[53,0] = 0.0
W2[54,0] = 0.0
W2[55,0] = 0.0
W2[56,0] = 0.0
W2[57,0] = 0.0
W2[58,0] = 0.0
W2[59,0] = 0.0
W2[60,0] = 0.0
W2[61,0] = 0.0
W2[62,0] = 0.0
W2[63,0] = 0.0
b2[0] = 0.0
W3 row 0  -10.0 0.0 10.0
W3 row 1  0.0 0.0 0.0
W3 row 2  0.0 0.0 0.0
W3 row 3  0.0 0.0 0.0
W3 row 4  0.0 0.0 0.0
W3 row 5  0.0 0.0 0.0
W3 row 6  0.0 0.0 0.0
W3 row 7  0.0 0.0 0.0
W3 row 8  0.0 0.0 0.0
W3 row 9  0.0 0.0 0.0
W3 row 10  0.0 0.0 0.0
W3 row 11  0.0 0.0 0.0
W3 row 12  0.0 0.0 0.0
W3 row 13  0.0 0.0 0.0
W3 row 14  0.0 0.0 0.0
W3 row 15  0.0 0.0 0.0
W3 row 16  0.0 0.0 0.0
W3 row 17  0.0 0.0 0.0
W3 row 18  0.0 0.0 0.0
W3 row 19  0.0 0.0 0.0
W3 row 20  0.0 0.0 0.0
W3 row 21  0.0 0.0 0.0
W3 row 22  0.0 0.0 0.0
W3 row 23  0.0 0.0 0.0
W3 row 24  0.0 0.0 0.0
W3 row 25  0.0 0.0 0.0
W3 row 26  0.0 0.0 0.0
W3 row 27  0.0 0.0 0.0
W3 row 28  0.0 0.0 0.0
W3 row 29  0.0 0.0 0.0
W3 row 30  0.0 0.0 0.0
W3 row 31  0.0 0.0 0.0
W3 row 32  0.0 0.0 0.0
W3 row 33  0.0 0.0 0.0
W3 row 34  0.0 0.0 0.0
W3 row 35  0.0 0.0 0.0
W3 row 36  0.0 0.0 0.0
W3 row 37  0.0 0.0 0.0
W3 row 38  0.0 0.0 0.0
W3 row 39  0.0 0.0 0.0
W3 row 40  0.0 0.0 0.0
W3 row 41  0.0 0.0 0.0
W3 row 42  0.0 0.0 0.0
W3 row 43  0.0 0.0 0.0
W3 row 44  0.0 0.0 0.0
W3 row 45  0.0 0.0 0.0
W3 row 46  0.0 0.0 0.0
W3 row 47  0.0 0.0 0.0
W3 row 48  0.0 0.0 0.0
W3 row 49  0.0 0.0 0.0
W3 row 50  0.0 0.0 0.0
W3 row 51  0.0 0.0 0.0
W3 row 52  0.0 0.0 0.0
W3 row 53  0.0 0.0 0.0
W3 row 54  0.0 0.0 0.0
W3 row 55  0.0 0.0 0.0
W3 row 56  0.0 0.0 0.0
W3 row 57  0.0 0.0 0.0
W3 row 58  0.0 0.0 0.0
W3 row 59  0.0 0.0 0.0
W3 row 60  0.0 0.0 0.0
W3 row 61  0.0 0.0 0.0
W3 row 62  0.0 0.0 0.0
W3 row 63  0.0 0.0 0.0
b3  0.0 -1.0 0.0
END_EDITS