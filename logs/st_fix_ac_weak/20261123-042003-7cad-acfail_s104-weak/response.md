DIAGNOSIS: The output layer is biased toward action 2 (b3[2]=+0.107 vs -0.089/-0.075, and W3 col 2 is anti-aligned with cols 0/1), and the hidden code never flips it near the bottom. A constant +torque only shifts the rest pose, so no energy is pumped.

## Why it fails

- **What the trace shows.** All 500 actions are action 2, a constant +0.7 torque. The pendulum just jiggles around a shifted rest pose: θ2 sits around +0.2 and swings between about 0 and +0.45, and θ1 swings between about −0.17 and +0.07. The amplitude never grows.
- **Why a constant torque does nothing.** I linearised the dynamics near the bottom:
  - ddθ1 ≈ −6.21θ1 + 0.96θ2 − 0.68a
  - ddθ2 ≈ 4.78θ1 − 5.26θ2 + 1.76a
  
  Under a constant a = 0.7, the equilibrium is θ2 ≈ 0.19 and θ1 ≈ −0.05. That is exactly the pose the trace oscillates around.
- **Energy argument.** The motor's power input is dE/dt = τ·dθ2. A constant τ adds energy while dθ2 > 0 and removes the same amount while dθ2 < 0, so the net gain is zero. Swing-up needs the torque to switch with the motion.
- **Where in the weights.** The logits are nearly one-dimensional, because W3 column 2 ≈ −(column 0) ≈ −(column 1) in every row. b3 gives action 2 a 0.18–0.2 head start. Across the low-energy states actually visited, h2·(W3[:,2] − W3[:,0]) never changes sign, so the policy never responds to the velocity sign.
- **Effect of the weaker motor.** The 30% weaker motor makes this worse. It lowers the energy injected per swing, so any policy that is not near energy-optimal cannot reach the target in time.

## The fix

I replace the policy with an explicit near-energy-greedy bang-bang law:

  **a = +0.7 if (dθ2 + 0.5·dθ1) > 0, else −0.7**

- **Why it pumps energy.** Following sign(dθ2) maximises the instantaneous power input τ·dθ2, so energy rises almost monotonically. The extra 0.5·dθ1 term slightly favours the in-phase "whole-body" swing mode. In that mode θ2 ≈ +2.8θ1, so the bias does not change the decision there. It also never contradicts the greedy choice in the opposite-phase mode, where |dθ2| ≈ 1.8|dθ1|.
- **No chattering.** The torque's own effect on the switching signal is positive: 1.76 − 0.5·0.68 > 0. So each torque choice reinforces itself, and it switches only when gravity reverses the motion. This gives full-amplitude swings rather than chattering.
- **Expected outcome.** The required energy gain is about 25 J. In the linear analysis, energy grows like t², reaching that level in roughly 60–70 steps. After that, the high-energy motion reaches the target height. I could not run this, so the timing is an estimate.

## Implementation

- **Layer 1:** hidden unit 0 computes tanh(5·dθ1 + 10·dθ2). All its other inputs and its bias are set to zero.
- **Layer 2:** unit 0 computes tanh(5·h1₀). All other incoming weights and its bias are set to zero, so it is a clean sign copy.
- **Output:** W3 row 0 = [−1, 0, +1], and every other W3 row and b3 are set to zero.
  - h > 0 gives action 2.
  - h < 0 gives action 0.
  - All other units are disconnected from the output.

EDITS:
W1[0,0] = 0.0
W1[1,0] = 0.0
W1[2,0] = 0.0
W1[3,0] = 0.0
W1[4,0] = 5.0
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
W3 row 0  -1.0 0.0 1.0
W3 row 1  0 0 0
W3 row 2  0 0 0
W3 row 3  0 0 0
W3 row 4  0 0 0
W3 row 5  0 0 0
W3 row 6  0 0 0
W3 row 7  0 0 0
W3 row 8  0 0 0
W3 row 9  0 0 0
W3 row 10  0 0 0
W3 row 11  0 0 0
W3 row 12  0 0 0
W3 row 13  0 0 0
W3 row 14  0 0 0
W3 row 15  0 0 0
W3 row 16  0 0 0
W3 row 17  0 0 0
W3 row 18  0 0 0
W3 row 19  0 0 0
W3 row 20  0 0 0
W3 row 21  0 0 0
W3 row 22  0 0 0
W3 row 23  0 0 0
W3 row 24  0 0 0
W3 row 25  0 0 0
W3 row 26  0 0 0
W3 row 27  0 0 0
W3 row 28  0 0 0
W3 row 29  0 0 0
W3 row 30  0 0 0
W3 row 31  0 0 0
W3 row 32  0 0 0
W3 row 33  0 0 0
W3 row 34  0 0 0
W3 row 35  0 0 0
W3 row 36  0 0 0
W3 row 37  0 0 0
W3 row 38  0 0 0
W3 row 39  0 0 0
W3 row 40  0 0 0
W3 row 41  0 0 0
W3 row 42  0 0 0
W3 row 43  0 0 0
W3 row 44  0 0 0
W3 row 45  0 0 0
W3 row 46  0 0 0
W3 row 47  0 0 0
W3 row 48  0 0 0
W3 row 49  0 0 0
W3 row 50  0 0 0
W3 row 51  0 0 0
W3 row 52  0 0 0
W3 row 53  0 0 0
W3 row 54  0 0 0
W3 row 55  0 0 0
W3 row 56  0 0 0
W3 row 57  0 0 0
W3 row 58  0 0 0
W3 row 59  0 0 0
W3 row 60  0 0 0
W3 row 61  0 0 0
W3 row 62  0 0 0
W3 row 63  0 0 0
b3 0 0 0
END_EDITS