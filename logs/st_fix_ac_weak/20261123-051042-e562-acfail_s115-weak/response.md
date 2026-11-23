DIAGNOSIS: The output always picks action 2 (+torque). The logits barely depend on the joint velocities, and the biases plus the cos≈1 inputs fix the argmax, so the policy applies constant torque. That holds the arm at a fixed bend instead of pumping energy.

## Why it fails

- **The policy is constant.** The trace shows action 2 on all 500 steps.
  - Constant +torque only shifts the equilibrium. The arm sits at a fixed bend (sin_t2 ≈ +0.2…+0.4 throughout).
  - It oscillates slightly around that bend (|dt1| < 0.35, |dt2| < 0.65) and never gains energy.
- **The output layer reduces to one switching signal.** In W3, columns 0 and 1 are almost proportional (col1 ≈ 1.25·col0), and column 2 ≈ −1.4·col0, row after row.
  - So the network computes a single scalar u = Σ h2_j·W3[j,0].
  - The bias b3 = (−0.068, −0.076, +0.098) favours action 2 whenever u is small or negative.
- **The velocity inputs have almost no influence.** Their W1 weights (rows 4 and 5) are only ~0.1–0.4, and the velocities near the bottom are under 0.6.
  - The hidden layers are therefore dominated by constant terms: cos inputs ≈ 1, b1, b2.
  - u never changes sign, so the state-dependent switching needed for swinging never happens.
- **The weaker motor makes this worse.** With only ±0.7 torque, an energy-efficient bang-bang pump is required to reach the goal in about 100 steps.

## The fix: greedy energy pumping

- **Principle.** The joint torque is a generalized force on θ2, so total mechanical energy changes as dE/dt = τ·dθ2. Choosing τ = 0.7·sign(dθ2) maximizes the energy injected at every step.
- **Linearized check.** I linearized the dynamics at the bottom (d1 = 4.5, d2 = 1.75).
  - This rule strongly anti-damps the fast mode (ω ≈ 2.8 rad/s, θ2 ≈ −1.8·θ1).
  - Amplitude grows by roughly 0.14 rad of θ1 per half-cycle (about 5.6 steps).
  - That reaches the ~25–30 J needed for the tip height in roughly 65–75 steps. This is an estimate; I could not simulate it.
  - By comparison, a sign(dθ1) rule only pumps the slow mode, at about a third of that rate.
- **Final phase.** Near the end, link 2 whips over the top, which is the configuration that satisfies the height condition.

## How the edit implements it

1. **Layer 1, unit 0:** h1_0 = tanh(20·dθ2). All other inputs to it are zeroed and its bias is 0.
2. **Layer 2, unit 0:** h2_0 = tanh(5·h1_0). Its whole input column is zeroed except from h1_0, and b2[0] = 0.
3. **Output layer:** only h2_0 feeds the output, with W3 row 0 = (−1, 0, +1), all other W3 rows 0, and b3 = 0.
   - dθ2 > 0 gives action 2 (+torque).
   - dθ2 < 0 gives action 0 (−torque).

EDITS:
W1[0,0] = 0
W1[1,0] = 0
W1[2,0] = 0
W1[3,0] = 0
W1[4,0] = 0
W1[5,0] = 20
b1[0] = 0
W2[0,0] = 5
W2[1,0] = 0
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
W2[16,0] = 0
W2[17,0] = 0
W2[18,0] = 0
W2[19,0] = 0
W2[20,0] = 0
W2[21,0] = 0
W2[22,0] = 0
W2[23,0] = 0
W2[24,0] = 0
W2[25,0] = 0
W2[26,0] = 0
W2[27,0] = 0
W2[28,0] = 0
W2[29,0] = 0
W2[30,0] = 0
W2[31,0] = 0
W2[32,0] = 0
W2[33,0] = 0
W2[34,0] = 0
W2[35,0] = 0
W2[36,0] = 0
W2[37,0] = 0
W2[38,0] = 0
W2[39,0] = 0
W2[40,0] = 0
W2[41,0] = 0
W2[42,0] = 0
W2[43,0] = 0
W2[44,0] = 0
W2[45,0] = 0
W2[46,0] = 0
W2[47,0] = 0
W2[48,0] = 0
W2[49,0] = 0
W2[50,0] = 0
W2[51,0] = 0
W2[52,0] = 0
W2[53,0] = 0
W2[54,0] = 0
W2[55,0] = 0
W2[56,0] = 0
W2[57,0] = 0
W2[58,0] = 0
W2[59,0] = 0
W2[60,0] = 0
W2[61,0] = 0
W2[62,0] = 0
W2[63,0] = 0
b2[0] = 0
W3 row 0  -1 0 1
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