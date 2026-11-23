DIAGNOSIS: The output layer is bias-dominated. The b2 signs line up with the W3 column-2 signs, and b3 favours action 2, so action 2 wins in every state. Constant +torque only shifts the rest pose (θ2≈+0.2) and never pumps energy. The free end stays at the bottom for all 500 steps.

**Why it fails**

- **Output layer.** In every row of W3, column 2 is roughly the negative of columns 0 and 1. So logit2 − logit0 ≈ 0.25·Σ±h2_j + 0.19, with b3 = (−0.080, −0.084, +0.113) adding +0.19.
- **Hidden layer 2 biases.** The b2 sign of each unit matches its W3 column-2 sign. Examples: b2[0]=+0.110 with W3[0,2]=+0.158, b2[2]=−0.097 with W3[2,2]=−0.145, b2[3]=−0.087 with W3[3,2]=−0.112. For the small near-hanging observations, every h2 unit therefore pushes toward action 2, and the state-dependent part never overcomes this.
- **The trace.** It shows action 2 on all 500 steps. A constant torque of +0.7 only moves the equilibrium. Linearising the dynamics predicts θ1≈−0.05 and θ2≈+0.19, and the trace matches: sin_t1 sits around −0.05 and sin_t2 around +0.2. The oscillations stay tiny (|dθ| < 0.7) and no energy is ever pumped in.

**The fix: energy pumping**

The total mechanical energy changes at rate dE/dt = τ·dθ2 exactly. So the policy τ = 0.7·sign(dθ2) adds energy as fast as possible at every instant.

- **Why sign(dθ2) and not sign(dθ1).** A linear mode analysis shows the torque mainly excites the fast anti-phase mode, and sign(dθ2) pumps both modes. Using sign(dθ1) would damp the fast mode and grow the slow mode far too slowly, about 0.09 rad per 17 steps.
- **Allowing for the held action.** Each action is held for 0.2 s, so I use the predicted mid-step velocity instead of the current one. The gravity part of ddθ2 near the hanging pose is ≈ 4.78·sinθ1 − 5.26·sinθ2. The switching signal is therefore dθ2 + 0.1·(4.78·sinθ1 − 5.26·sinθ2).

**How the network implements it**

1. h1 unit 0 = tanh(10·dθ2 + 4.8·sin_t1 − 5.3·sin_t2).
2. h2 unit 0 = tanh(5·h1_0), which is almost sign(...). All other inputs to it are set to zero, as is its bias.
3. W3 row 0 is set to (−1, 0, +1). Every other W3 row and b3 are set to zero.
4. Positive signal → action 2 (+torque); negative signal → action 0 (−torque). All other units are disconnected from the output.

I could not run this. I expect it to reach the height in many episodes within about 100 steps, though it will not always make it with the 30% weaker motor.

EDITS:
W1[0,0] = 0.0
W1[1,0] = 4.8
W1[2,0] = 0.0
W1[3,0] = -5.3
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
b3  0 0 0
END_EDITS