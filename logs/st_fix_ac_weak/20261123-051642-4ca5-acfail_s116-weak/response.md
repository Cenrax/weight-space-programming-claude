DIAGNOSIS: Every output column of W3 carries the same signal (W3[j,0]≈W3[j,1]≈-0.7·W3[j,2]), and b3 favours action 2. The policy therefore always applies +torque. A constant torque only bends the arm to a fixed offset (θ2≈0.3 rad) and never pumps energy into the swing.

**Why it fails**

- **The output layer is degenerate.** In every row of W3, the weights to logit 0 and logit 1 are nearly equal, and the weight to logit 2 is about -1.4 times as large with the opposite sign. Examples:
  - row 0: 0.106, 0.102, -0.151
  - row 5: -0.092, -0.088, 0.145
- **The policy collapses to one direction.** Because of this, the 64 hidden features reduce to a single scalar. Action 1 can essentially never win.
- **The scalar never changes sign.** Near the hanging state it stays on the "action 2" side, helped by b3 = (-0.082, -0.086, +0.106). The trace confirms this: action 2 is chosen in all 500 steps.
- **A constant torque does no net work.** The rate of energy input is exactly τ·dθ2. With τ fixed at +0.7, this averages to zero over an oscillation.
- **What the trace shows.** The arm sits bent at sin θ2 ≈ +0.2 to +0.4 (static torque balanced by gravity). It jiggles with |dθ1| < 0.35, and cos θ1 never drops below 0.98. The episode is truncated at 500 steps.

**How the fix works**

- **Bang-bang energy pumping.** Since dE/dt = τ·dθ2, the fastest way to add energy is to apply torque in the direction of dθ2.
- **Which swing it pumps.** I linearised the dynamics around the hanging state. This rule mainly excites the fast "scissor" mode, where θ2 ≈ -1.8·θ1 and the links move opposite each other.
- **Why that mode helps.** In that mode, the reaction torque on link 1 (-τ) pushes link 1 along its own velocity. That raises link 1, which must go past horizontal for the tip to reach the target height.
- **The final rule.** I add a small -0.5·dθ1 term so the policy also keeps pushing link 1 along its motion when dθ2 is small:
  - action = 2 if dθ2 - 0.5·dθ1 > 0
  - otherwise action = 0
- **Why this is a good fit for the weak motor.** With only ±0.7 torque, nearly maximal power transfer matters most for reaching the goal in under 100 steps. I could not simulate this, so success within 100 steps is not verified.

**How the edits implement it**

- **Hidden unit 0, layer 1:** h1[0] = tanh(10·dθ2 - 5·dθ1). All other input weights to this unit are zeroed and its bias is 0.
- **Hidden unit 0, layer 2:** h2[0] = tanh(3·h1[0]). All other inputs and the bias are zeroed. Since tanh is odd and there are no biases, sign(h2[0]) = sign(dθ2 - 0.5·dθ1).
- **Output layer:**
  - All other W3 rows are set to zero.
  - Row 0 becomes (-1, 0, +1), so logit 2 = h2[0] and logit 0 = -h2[0].
  - b3 = (0, -10, 0), so action 1 is never chosen.

EDITS:
W1[0,0] = 0
W1[1,0] = 0
W1[2,0] = 0
W1[3,0] = 0
W1[4,0] = -5.0
W1[5,0] = 10.0
b1[0] = 0
W2[0,0] = 3.0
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
W3 row 0 -1.0 0 1.0
W3 row 1 0 0 0
W3 row 2 0 0 0
W3 row 3 0 0 0
W3 row 4 0 0 0
W3 row 5 0 0 0
W3 row 6 0 0 0
W3 row 7 0 0 0
W3 row 8 0 0 0
W3 row 9 0 0 0
W3 row 10 0 0 0
W3 row 11 0 0 0
W3 row 12 0 0 0
W3 row 13 0 0 0
W3 row 14 0 0 0
W3 row 15 0 0 0
W3 row 16 0 0 0
W3 row 17 0 0 0
W3 row 18 0 0 0
W3 row 19 0 0 0
W3 row 20 0 0 0
W3 row 21 0 0 0
W3 row 22 0 0 0
W3 row 23 0 0 0
W3 row 24 0 0 0
W3 row 25 0 0 0
W3 row 26 0 0 0
W3 row 27 0 0 0
W3 row 28 0 0 0
W3 row 29 0 0 0
W3 row 30 0 0 0
W3 row 31 0 0 0
W3 row 32 0 0 0
W3 row 33 0 0 0
W3 row 34 0 0 0
W3 row 35 0 0 0
W3 row 36 0 0 0
W3 row 37 0 0 0
W3 row 38 0 0 0
W3 row 39 0 0 0
W3 row 40 0 0 0
W3 row 41 0 0 0
W3 row 42 0 0 0
W3 row 43 0 0 0
W3 row 44 0 0 0
W3 row 45 0 0 0
W3 row 46 0 0 0
W3 row 47 0 0 0
W3 row 48 0 0 0
W3 row 49 0 0 0
W3 row 50 0 0 0
W3 row 51 0 0 0
W3 row 52 0 0 0
W3 row 53 0 0 0
W3 row 54 0 0 0
W3 row 55 0 0 0
W3 row 56 0 0 0
W3 row 57 0 0 0
W3 row 58 0 0 0
W3 row 59 0 0 0
W3 row 60 0 0 0
W3 row 61 0 0 0
W3 row 62 0 0 0
W3 row 63 0 0 0
b3 0 -10.0 0
END_EDITS