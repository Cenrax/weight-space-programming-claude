DIAGNOSIS: The output layer always favours action 2: W3 col 2 ≈ −(col 0/col 1) and b3[2]=+0.10 vs −0.08. So the policy applies constant +torque. That only bends the arm to a fixed offset and never pumps energy, so link 1 stays near the bottom for all 500 steps.

**Why it fails**

- **The output layer is degenerate.** In every row of W3, columns 0 and 1 are nearly identical and column 2 has about the opposite sign. For example, row 0 is (−0.099, −0.100, +0.138) and row 1 is (+0.126, +0.124, −0.160).
- **The bias tips the balance.** b3 gives action 2 a head start of about 0.18 over action 0.
- **So only one hidden direction matters, and it never flips.** The logits depend on a single direction of h2, and over the whole reachable state set that direction never overcomes the bias. Action 2 is chosen in all 500 of 500 steps.
- **Constant torque does no useful work.** A constant torque (+0.7 here) just moves the arm to a new static equilibrium. My linear estimate puts it at θ2 ≈ +0.19 and θ1 ≈ −0.05, which matches the trace: sin_t2 hovers around +0.1 to +0.4 and sin_t1 is slightly negative.
- **The trace shows no growth.** The joint does work only through power τ·dθ2, which averages about zero here, so the energy never grows. cos_t1 stays ≥ 0.985 for the entire episode, and |dt1| never exceeds about 0.33.
- **The weaker motor makes it worse.** Any marginal pumping the policy might have had is reduced further by the 30% torque cut.

**The fix: greedy energy pumping**

The total mechanical energy changes at rate dE/dt = τ·dθ2. To increase energy as fast as possible, choose τ = sign of the mean dθ2 over the coming 0.2 s step. I approximate that as dθ2 + 0.1·ddθ2_free.

Linearising the given dynamics (m=1, l=1, lc=0.5, I=1) gives ddθ2_free ≈ 4.8·θ1 − 5.3·θ2. The switching function is therefore:

f = dθ2 + 0.48·sinθ1 − 0.53·sinθ2,  and the action is 2 if f > 0, else 0.

In my linear analysis this rule pumps both oscillation modes at the bottom. The energy grows roughly quadratically in time. With 0.7 torque I estimate the ≈24.5 J needed is reached in about 65–90 steps. I have not been able to simulate this, so that figure is an estimate only.

**How the network implements it**

- **Hidden unit h1[0]:** computes tanh(5·f). Its W1 column is (0, 2.4, 0, −2.65, 0, 5) and its bias is 0.
- **Hidden unit h2[0]:** computes tanh(10·h1[0]), which is effectively sign(f). All other W2 inputs into this unit are zeroed and b2[0] = 0.
- **Output:** W3 row 0 is (−1, 0, +1), every other W3 row is zeroed, and b3 = 0. So logit2 = sign(f) and logit0 = −sign(f), giving action 2 when f > 0 and action 0 otherwise.

EDITS:
W1[0,0] = 0.0
W1[1,0] = 2.4
W1[2,0] = 0.0
W1[3,0] = -2.65
W1[4,0] = 0.0
W1[5,0] = 5.0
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
b3  0.0 0.0 0.0
END_EDITS