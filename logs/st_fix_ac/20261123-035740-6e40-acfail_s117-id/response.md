DIAGNOSIS: The output layer prefers action 2 (+1 torque) on every state. Constant torque only bends the elbow (sin_t2 biased to about +0.3) and never pumps energy in phase with the swing, so the chain jiggles near the bottom (|dt1|<0.42) for 500 steps.

**Why it fails**

- **Output layer favours action 2 everywhere.** In W3, column 2 is almost exactly the negative of columns 0 and 1 for every hidden unit. Examples: row 0 is (-0.088, -0.082, +0.127) and row 1 is (+0.109, +0.114, -0.144). The bias b3 = (-0.083, -0.076, +0.102) also favours action 2. Layer 2 sits near its biases for the small observations seen near the bottom, and in that regime the summed evidence for action 2 always wins.
- **The trace confirms it.** Action 2 is chosen in all 500 steps.
- **Constant torque does no useful work.** A constant +1 torque just shifts the elbow's resting angle: sin_t2 stays around +0.1 to +0.5 and cos_t1 stays above 0.97. The link-1 speed never grows past about 0.42 rad/s. The joint torque only adds energy when it is applied in phase with the motion, so no energy is ever accumulated.

**How the fix works**

- **Energy pumping.** The rate of energy change is torque × dθ2.
- **Linearised dynamics near the bottom.** This is my own derivation from the masses, lengths and inertias in the source, not something I could run. The system has two modes:
  - a slow mode, about 1.9 rad/s, with θ2 ≈ +2.8·θ1 (the large, useful swing);
  - a fast mode, about 2.8 rad/s, with θ2 ≈ −1.8·θ1.
- **Chosen rule: torque = sign(dθ1).** In the slow mode, dθ2 has the same sign as dθ1, so this rule always adds energy. In the fast mode, dθ2 has the opposite sign, so the same rule removes energy and damps the wasteful fast oscillation. This is the classic swing-up heuristic, and the amplitude should grow every swing until the tip clears the line.
- **Expected result.** I could not test this, but I expect the tip to reach the target height within the 100-step budget in most episodes.

**How the rule is wired into the network**

- **Layer 1, unit 0:** h1[0] = tanh(10·dt1). All other inputs to this unit are zeroed and b1[0] = 0.
- **Layer 2, unit 0:** h2[0] = tanh(5·h1[0]). All other incoming weights are zeroed and b2[0] = 0. This makes h2[0] effectively sign(dt1).
- **Output layer:**
  - W3 row 0 is set to (−1, 0, +1);
  - all other W3 rows and b3 are set to 0.
  - So the logits are h2[0]·(−1, 0, 1):
    - when dt1 > 0, the policy picks action 2 (+1 torque);
    - when dt1 < 0, it picks action 0 (−1 torque).

EDITS:
W1[0,0] = 0.0
W1[1,0] = 0.0
W1[2,0] = 0.0
W1[3,0] = 0.0
W1[4,0] = 10.0
W1[5,0] = 0.0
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
W3 row 0 -1.0 0.0 1.0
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
b3 0 0 0
END_EDITS