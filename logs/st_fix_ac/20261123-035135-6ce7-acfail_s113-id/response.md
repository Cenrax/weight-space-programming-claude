DIAGNOSIS: The policy outputs +1 torque in every state (500/500 steps). A constant torque only shifts the resting pose. Since power = torque·dθ2 and dθ2 keeps changing sign, net energy input is about zero, so the arm never swings up.

## Why it fails

**The output layer is degenerate.** For almost every hidden unit, column 2 of W3 has the opposite sign to columns 0 and 1, and about 1.4–1.5× their magnitude. Examples:
- row 0: −0.115, −0.102, +0.151
- row 12: +0.118, +0.104, −0.155
- row 58: −0.131, −0.112, +0.169

The bias b3 = (−0.088, −0.077, +0.106) also favours action 2. So the network effectively computes a single scalar s = Σ h2·w and picks "2 if s > 0, else 0". In practice s stays positive everywhere it goes, and no state on the trace changes the decision. The trace confirms this: action 2 is chosen all 500 times.

**Constant torque cannot pump energy.** The torque a is the generalized force on θ2. From the equations of motion, the energy changes at rate dE/dt = a·dθ2. With a fixed at +1:
- The joint just settles at a bent offset. sin_t2 sits around +0.1…+0.5 for the whole episode.
- dθ2 oscillates in sign (−0.8…+0.8 in the trace), so the injected energy averages to zero.
- The swing never grows: cos_t1 stays ≥ 0.97 throughout, and the tip stays near −2 instead of reaching above +1.

## The fix

Use energy-greedy bang-bang pumping: apply +1 when dθ2 > 0 and −1 when dθ2 < 0. This maximizes the instantaneous power |dθ2|. With this weak torque limit, it is close to the fastest way to collect the roughly 25 J needed to raise the tip above the target line.

A linearized analysis shows this mainly excites the strongly-actuated "whip" mode, and energy grows much faster than with first-link-velocity pumping. I could not run it, but a rough hand simulation suggests the required energy is reached in about 60–70 steps, after which the high-energy motion should carry the tip over the line. I have not verified that it succeeds within 100 steps on every episode.

## How the edit implements it

1. **Hidden layer 1, unit 0:** h1[0] = tanh(10·dθ2). All its other input weights and its bias are set to 0, so it acts as a sign detector on dθ2.
2. **Hidden layer 2, unit 0:** h2[0] = tanh(10·h1[0]). All other incoming weights in column 0 of W2 and b2[0] are set to 0, so the sign of dθ2 passes through unchanged.
3. **Output layer:** W3 row 0 = (−1, 0, +1) and every other W3 row = 0. The bias is b3 = (0, −1, 0).
   - If dθ2 > 0: logit 2 = h > 0 beats logit 0 = −h and logit 1 = −1, so action 2 (+1 torque).
   - If dθ2 < 0: action 0 (−1 torque).
   - Action 1 (no torque) is never chosen.

EDITS:
W1[0,0] = 0.0
W1[1,0] = 0.0
W1[2,0] = 0.0
W1[3,0] = 0.0
W1[4,0] = 0.0
W1[5,0] = 10.0
b1[0] = 0.0
W2[0,0] = 10.0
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
b3  0.0 -1.0 0.0
END_EDITS