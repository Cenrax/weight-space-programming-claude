DIAGNOSIS: The output layer is lopsided. In nearly every W3 row the action-2 weight is opposite in sign to the action-0/1 weights, and b3 favours action 2. The net outputs +1 torque at every step, which bends the arm to a fixed offset and never pumps energy.

**Why it fails**

- **The output layer is biased toward one action.** In almost every row of W3, the third weight has the opposite sign to the first two (for example row 0: −0.071, −0.093, +0.140; row 2: +0.104, +0.117, −0.165). The bias b3 = (−0.076, −0.097, +0.119) also favours action 2. The second-layer activations stay in a regime where logit 2 wins everywhere. The trace confirms this: action 2 was chosen in 500 of 500 steps.
- **Constant torque cannot swing the arm up.** A constant +1 torque only moves the system to a new static equilibrium. Linearising at the bottom gives an offset of θ2 ≈ +0.27 rad and θ1 ≈ −0.07 rad.
- **The trace shows exactly this.** sin_t2 hovers around 0.1–0.5 and sin_t1 is mostly slightly negative. The arm just wobbles around that offset with small velocities (|dt1| < 0.5).
- **No net energy goes in.** The power the motor delivers is τ·θ̇2. With τ fixed, this averages to zero over each oscillation, so the swing never grows.

**How the fix works**

The motor's power is τ·θ̇2, so the fastest way to add energy is bang-bang control: τ = sign(θ̇2).

- **Both swing modes get pumped.** Near the bottom the two linear modes have θ2/θ1 ratios of about +2.8 and −1.8. sign(θ̇2) feeds energy into both.
- **Rough timing.** The linearised estimate reaches the roughly 24.5 J needed to lift the tip to the target in about 9–10 s (around 50 steps). After that, the motion becomes chaotic and high-energy, so the tip soon crosses the line.
- **A small look-ahead correction.** Each action is held for 0.2 s, so I use the predicted mid-step velocity, θ̇2 + 0.1·θ̈2. The gravity part of θ̈2 is approximately 4.78·θ1 − 5.26·θ2.
- **Resulting rule:** z = θ̇2 + 0.48·sinθ1 − 0.53·sinθ2. Choose action 2 if z > 0, otherwise action 0.

I have not been able to run this, so the timing above is an estimate from the linearised model, not a measured result.

**How the network implements it**

1. Hidden unit h1[0] = tanh(z), with zero bias.
2. h2[0] = tanh(h1[0]); I zero all other inputs to h2[0] and its bias.
3. The logits are h2[0]·(−1, 0, +1) + (0, −1, 0). All other W3 rows are set to zero.

Since tanh preserves sign, the chosen action is exactly sign(z). Action 1 is never chosen.

EDITS:
W1[0,0] = 0
W1[1,0] = 0.48
W1[2,0] = 0
W1[3,0] = -0.53
W1[4,0] = 0
W1[5,0] = 1.0
b1[0] = 0
W2[0,0] = 1.0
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
W3 row 0 -1 0 1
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
b3 0 -1 0
END_EDITS