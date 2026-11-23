DIAGNOSIS: The output is pinned to action 2 (+torque) in every state. A constant torque only shifts the equilibrium (θ2≈+0.2) and does no net work over a cycle. No energy is pumped, so the links just jiggle near the bottom for 500 steps.

**Why it fails**

- **The trace.** Action 2 is chosen at all 500 steps. Both links stay near the bottom the whole time: cos_t1 ≥ 0.985 and cos_t2 ≥ 0.9. sin_t2 sits around +0.1 to +0.4.
- **Physics of a constant torque.** A constant joint torque τ acts like an extra spring/potential term. The static deflection is K⁻¹[0, 0.7]·… ≈ (θ1 ≈ −0.05, θ2 ≈ +0.19), which matches the trace. Power into the system is τ·dθ2. With τ fixed, this integrates to τ·Δθ2, which averages to about zero over each oscillation. Energy can therefore never accumulate.
- **The weights that cause it.** In the output layer, columns 0 and 1 of W3 are nearly identical, and column 2 is roughly −1.3 times column 0 for every unit (e.g. row 2: −0.117/−0.120/+0.169; row 0: +0.107/+0.110/−0.145). b3[2] − b3[0] = +0.18. So logit2 − logit0 is a fixed weighted sum of h2 plus a positive bias. In the states visited near the bottom, this sum is always positive. The hidden layers (small, random-looking weights) carry no velocity-dependent switching signal that could flip it.
- **No useful torque reversal anywhere.** Action 0 (negative torque) is never chosen. A policy that never reverses torque cannot swing up, at either the 1.0 or the 0.7 torque level.

**The fix: greedy energy pumping**

Since dE/dt = τ·dθ2 exactly, choosing τ = +0.7·sign(dθ2) maximises the energy gain at every instant.

A linear-mode estimate supports this choice:
- The faster "jackknife" mode (ω ≈ 2.8 rad/s) dominates the response to joint torque.
- Under this switching rule, √E grows at roughly 0.38 per second.
- About 25–32 J are needed to reach the target height. That works out to roughly 65–85 steps, even with the weaker motor.

This is an estimate only; I could not run the policy to check it, so the margin under 100 steps is unverified.

I add a small phase lead, s = dt2 − 0.5·sin_t2. This approximates dθ2 at the middle of the 0.2 s hold interval, since ddθ2 is roughly −ω²θ2.

**How the network implements it**

- **Hidden unit 0 (layer 1).** h1[0] = tanh(20·dt2 − 10·sin_t2). All other inputs to it and its bias are set to 0.
- **Hidden unit 0 (layer 2).** h2[0] = tanh(10·h1[0]). All other layer-1 inputs to it and its bias are set to 0, so it is a clean sign signal.
- **Output layer.** Logits are (−10, 0, +10)·h2[0]. Every other W3 row is zeroed, and b3 = (0, −1, 0).
- **Result.** s > 0 gives action 2 (+torque). s < 0 gives action 0 (−torque). Action 1 is never chosen.

EDITS:
W1[0,0] = 0.0
W1[1,0] = 0.0
W1[2,0] = 0.0
W1[3,0] = -10.0
W1[4,0] = 0.0
W1[5,0] = 20.0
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
W3 row 0  -10.0 0.0 10.0
W3 row 1  0.0 0.0 0.0
W3 row 2  0.0 0.0 0.0
W3 row 3  0.0 0.0 0.0
W3 row 4  0.0 0.0 0.0
W3 row 5  0.0 0.0 0.0
W3 row 6  0.0 0.0 0.0
W3 row 7  0.0 0.0 0.0
W3 row 8  0.0 0.0 0.0
W3 row 9  0.0 0.0 0.0
W3 row 10  0.0 0.0 0.0
W3 row 11  0.0 0.0 0.0
W3 row 12  0.0 0.0 0.0
W3 row 13  0.0 0.0 0.0
W3 row 14  0.0 0.0 0.0
W3 row 15  0.0 0.0 0.0
W3 row 16  0.0 0.0 0.0
W3 row 17  0.0 0.0 0.0
W3 row 18  0.0 0.0 0.0
W3 row 19  0.0 0.0 0.0
W3 row 20  0.0 0.0 0.0
W3 row 21  0.0 0.0 0.0
W3 row 22  0.0 0.0 0.0
W3 row 23  0.0 0.0 0.0
W3 row 24  0.0 0.0 0.0
W3 row 25  0.0 0.0 0.0
W3 row 26  0.0 0.0 0.0
W3 row 27  0.0 0.0 0.0
W3 row 28  0.0 0.0 0.0
W3 row 29  0.0 0.0 0.0
W3 row 30  0.0 0.0 0.0
W3 row 31  0.0 0.0 0.0
W3 row 32  0.0 0.0 0.0
W3 row 33  0.0 0.0 0.0
W3 row 34  0.0 0.0 0.0
W3 row 35  0.0 0.0 0.0
W3 row 36  0.0 0.0 0.0
W3 row 37  0.0 0.0 0.0
W3 row 38  0.0 0.0 0.0
W3 row 39  0.0 0.0 0.0
W3 row 40  0.0 0.0 0.0
W3 row 41  0.0 0.0 0.0
W3 row 42  0.0 0.0 0.0
W3 row 43  0.0 0.0 0.0
W3 row 44  0.0 0.0 0.0
W3 row 45  0.0 0.0 0.0
W3 row 46  0.0 0.0 0.0
W3 row 47  0.0 0.0 0.0
W3 row 48  0.0 0.0 0.0
W3 row 49  0.0 0.0 0.0
W3 row 50  0.0 0.0 0.0
W3 row 51  0.0 0.0 0.0
W3 row 52  0.0 0.0 0.0
W3 row 53  0.0 0.0 0.0
W3 row 54  0.0 0.0 0.0
W3 row 55  0.0 0.0 0.0
W3 row 56  0.0 0.0 0.0
W3 row 57  0.0 0.0 0.0
W3 row 58  0.0 0.0 0.0
W3 row 59  0.0 0.0 0.0
W3 row 60  0.0 0.0 0.0
W3 row 61  0.0 0.0 0.0
W3 row 62  0.0 0.0 0.0
W3 row 63  0.0 0.0 0.0
b3  0.0 -1.0 0.0
END_EDITS