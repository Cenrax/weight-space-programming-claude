DIAGNOSIS: The output layer always favours action 2: b3[2]=+0.107 vs b3[0]=-0.089, and the hidden activity never pushes the logit-2 margin negative. The policy applies a constant +1 torque, which only shifts the equilibrium, so no energy is pumped and the arm stays near the bottom.

## Why it fails

**The output layer collapses to one score.** Look at W3. Column 0 and column 1 are almost proportional to each other (col1 ≈ 0.85·col0), and column 2 ≈ −1.25·col0. So the three logits are essentially one scalar s = h2·W3[:,2] with different signs and scales.

**That score never goes negative.** On top of s, the bias b3 = (−0.089, −0.075, +0.107) gives action 2 a head start of about 0.2 over action 0. Along the visited states the hidden activity never overturns that lead. Action counts confirm it: 500 of 500 steps were action 2.

**The trace shows the consequence.** A constant torque does no net work over an oscillation; it just shifts the resting pose (θ2 settles around +0.3 rad). The trace is the same small oscillation for all 500 steps:
- |sin θ1| stays at or below 0.23.
- |dt1| stays below 0.42.
- The tip never gets anywhere near the target height.

## The fix: bang-bang energy pumping on the sign of dθ1

**Linearised physics.** I linearised the dynamics about the hanging position (m=1, l1=1, lc=0.5, I=1). This gives a slow mode at ω ≈ 1.88 rad/s, a period of about 17 steps.
- In the slow mode, θ2 ≈ 2.8·θ1, so the two joints move in phase.
- The power delivered by the actuator is τ·dθ2.
- Choosing τ = sign(dθ1) therefore makes τ·dθ2 > 0 in the swinging mode.
- Energy is pumped into the mode that lifts link 1, not into the fast mode where link 2 merely flails.

This is the classic heuristic "torque in the direction of link-1 velocity". I recall it reaching the goal in roughly 60–100 steps, but I have not run it here.

**How the network implements it.** Only one pathway is used:
- **Hidden unit 1-0:** h1[0] = tanh(10·dt1). All other inputs to this unit and its bias are set to 0.
- **Hidden unit 2-0:** h2[0] = tanh(5·h1[0]). W2[0,0]=5, all other weights into h2[0] are zeroed, and b2[0]=0.
- **Output layer:** W3 row 0 = (−1, 0, +1), every other W3 row is 0, and b3 = 0.

The logits are then (−h, 0, +h) with sign(h) = sign(dt1). The policy picks action 2 when dθ1 > 0 and action 0 when dθ1 < 0. At exactly 0 there is a tie, which goes to action 0 and is harmless. All other units still compute values, but nothing reads them.

EDITS:
W1[0,0] = 0
W1[1,0] = 0
W1[2,0] = 0
W1[3,0] = 0
W1[4,0] = 10.0
W1[5,0] = 0
b1[0] = 0
W2[0,0] = 5.0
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
W3 row 0  -1.0 0 1.0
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