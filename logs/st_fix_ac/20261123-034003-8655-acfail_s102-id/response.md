DIAGNOSIS: The net outputs action 2 (+1 torque) on all 500 steps. A constant torque only shifts θ2's rest angle and adds no net energy. The links just wobble ±0.2 rad near the bottom. The policy needs torque that switches sign with the motion to pump energy.

## Why it fails

**What the trace shows.** Action 2 is chosen on all 500 steps.
- A constant +1 torque only moves θ2's equilibrium: sin_t2 settles around +0.3 and oscillates around it.
- Power into the system is torque × dθ2. With a constant torque this averages to zero over each oscillation, so no energy accumulates.
- cos_t1 never drops below about 0.97, and the tip never gets near the target.

**Why the network does this.**
- In the output layer, the column for action 2 is almost exactly the negative of the columns for actions 0 and 1, for every hidden unit. So logit2 − logit0 is roughly 0.207 (from b3: +0.118 vs −0.089) plus a sum over hidden units of (±0.25) × h2_j.
- Near the hanging position the inputs are small: angles near 0 and velocities below 1.
- Layer-1 weights are about 0.2 and the biases are about ±0.1, so both hidden layers sit at nearly constant activations.
- I did not compute h2 exactly. But the trace shows that this weighted sum never becomes negative enough to cancel the 0.207 offset. Action 2 always wins, and the state-dependent part is far too weak to produce any switching.

## The fix: an energy-pumping controller

The motor torque a acts as the generalised force on θ2, so dE/dt = a·dθ2. Holding a for one step of dt = 0.2 s adds energy of about a·0.2·dθ2(t+0.1). The greedy energy-maximising choice is therefore a = sign of the *mid-step* velocity of θ2. This is a bang-bang version of the Xin–Kaneda / Spong energy swing-up law.

**Predicting the mid-step velocity.** I linearised the given dynamics near the hanging position:
- ddθ2 ≈ 1.76a + 4.78θ1 − 5.26θ2.
- So dθ2(t+0.1) ≈ dθ2 + 0.48 sinθ1 − 0.53 sinθ2.

The −sinθ2 term also acts as a spring that keeps link 2 from flipping into a runaway spin. I could not simulate this, so how quickly episodes reach the target is an estimate, not a tested result.

**How the network implements it.**
- **Hidden unit 0 of layer 1:** h1_0 = tanh(10·dθ2 + 4.5·sinθ1 − 5·sinθ2). All its other input weights and its bias are set to 0.
- **Hidden unit 0 of layer 2:** h2_0 = tanh(5·h1_0). Every other incoming weight and its bias are set to 0, so it is a clean sign detector.
- **Output layer:** logit0 = −5·h2_0 and logit2 = +5·h2_0. All other W3 rows are zeroed. b3 = [0, −1, 0], so action 1 never wins.
- **Result:** the policy applies +1 torque when the predicted dθ2 > 0 and −1 torque otherwise. Only the sign matters, so saturation is harmless.

EDITS:
W1[0,0] = 0.0
W1[1,0] = 4.5
W1[2,0] = 0.0
W1[3,0] = -5.0
W1[4,0] = 0.0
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
W3 row 0  -5.0 0.0 5.0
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
b3  0.0 -1.0 0.0
END_EDITS