DIAGNOSIS: The output layer always picks action 2. b3 favours it, and every W3 row is a near-mirror (+,+,−)/(−,−,+) pattern. Near the bottom, h2 never flips the sign, so the policy applies constant +0.7 torque. That only shifts the equilibrium and adds no net energy.

## Why it fails

**The output layer acts as one fixed direction.**
- Every row of W3 has the form (+a, +b, −c) or (−a, −b, +c) with c ≈ a + b. Examples: row 0 is (−0.071, −0.093, 0.140) and row 2 is (0.104, 0.117, −0.165).
- So logit2 − logit0 is a single projection of h2. The bias favours action 2 from the start: b3 = (−0.076, −0.097, +0.119).
- Near the hanging state, the h2 pattern never changes much, so that projection never flips sign. The trace confirms it: action 2 is chosen in all 500 of 500 steps, whatever the sign of dt1 or dt2.

**Constant torque cannot swing the system up.**
- The energy injected by the motor is ∫τ·dθ2 dt = 0.7·Δθ2. This is bounded and oscillates; it does not accumulate.
- A constant torque simply moves the resting point. That is why sin_t2 sits around +0.1 to +0.4 throughout the trace.
- The system just wobbles at the bottom: cos_t1 never drops below about 0.985, and the episode is truncated at −500.

**The weaker motor raises the bar.** With torque limited to 0.7, only efficient energy pumping has a chance of reaching the target within about 100 steps.

## The fix: bang-bang energy pumping, τ = 0.7·sign(dθ2)

**Why this rule.**
- The rate of change of mechanical energy is τ·dθ2. Choosing torque in the direction of dθ2 therefore maximises energy injection at every step.
- This is the standard passivity-based swing-up rule for the Acrobot.
- Reaching the target requires an energy rise of about 24.5 from rest. A rough linearised estimate for this rule gives about 60–70 steps to supply that energy; this is an estimate, not a simulated result. As energy grows, the free end sweeps above the line.

**How the network implements it.**
- **Layer 1, unit 0:** h1[0] = tanh(50·dt2). Its other input weights and its bias are set to zero.
- **Layer 2, unit 0:** h2[0] = tanh(30·h1[0]). All other inputs to this unit are zeroed and its bias is set to zero, so h2[0] is essentially ±1 with the sign of dt2.
- **Output layer:** W3 row 0 = (−1, 0, +1), all other W3 rows are zero, and b3 = 0.
- **Result:** the logits are h2[0]·(−1, 0, 1). The policy outputs action 2 when dt2 > 0 and action 0 when dt2 < 0.
- All other hidden units still compute values, but they no longer affect the output.

EDITS:
W1[0,0] = 0.0
W1[1,0] = 0.0
W1[2,0] = 0.0
W1[3,0] = 0.0
W1[4,0] = 0.0
W1[5,0] = 50.0
b1[0] = 0.0
W2[0,0] = 30.0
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