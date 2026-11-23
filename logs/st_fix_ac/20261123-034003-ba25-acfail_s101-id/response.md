DIAGNOSIS: The output layer is one shared direction (col 2 opposite cols 0/1) plus bias b3[2] 0.18 above b3[0], so logit2 always wins. The policy is constant +1 torque: it bends link 2 to a fixed angle, injects no net energy, and the pendulum just jiggles at the bottom.

**Why it fails**

- Every row of W3 has the same structure: W3[j,0] ≈ W3[j,1] ≈ −0.7·W3[j,2].
  - So all 64 hidden units vote along a single axis, "+1 torque vs. the rest".
  - b3 = (−0.078, −0.087, +0.104) adds a +0.18 offset in favour of action 2.
- For the h2 patterns produced near the hanging state, this sum is always positive. The trace shows action 2 on all 500 steps.
- Constant torque +1 does not pump energy. It only shifts the equilibrium of the relative joint: sin_t2 hovers around +0.1…+0.5 throughout.
- The pendulum makes small oscillations. cos_t1 never drops below about 0.97, and dt1 and dt2 frequently have opposite signs (the fast "anti-phase" mode).
- The tip height never comes close to the target, so the episode is truncated at −500.

**The fix: a velocity-sign energy-pumping controller**

The rule is torque = sign(dθ1).

Linearising the given dynamics at the bottom:
- Mass matrix M = [[4.5, 1.75], [1.75, 1.25]].
- Gravity stiffness K = g·[[2, 0.5], [0.5, 0.5]].
- Slow mode: θ2 ≈ +2.8·θ1, so the links swing in phase.
- Fast mode: θ2 ≈ −1.8·θ1, the anti-phase motion seen in the trace.

The power injected by the actuator is τ·dθ2. With τ = sign(dθ1):
- In the slow mode, dθ1 and dθ2 have the same sign, so energy is pumped in and the swing grows.
- In the fast mode, they have opposite signs, so that mode is damped.
- The torque also pushes θ2 to follow θ1's motion, which reinforces the in-phase swing until the tip clears the line.

**Implementation**

- Hidden unit h1[0] = tanh(20·dθ1). Its other inputs and its bias are zeroed.
- h2[0] = tanh(5·h1[0]). All other W2 inputs to h2[0] and b2[0] are zeroed, so it carries exactly sign(dθ1).
- W3 reads only h2[0]: logits = (−h, 0, +h), and b3 = 0.
- Result: action 2 when dθ1 > 0, action 0 when dθ1 < 0. The other units are left alone but disconnected from the output.

EDITS:
W1[0,0] = 0.0
W1[1,0] = 0.0
W1[2,0] = 0.0
W1[3,0] = 0.0
W1[4,0] = 20.0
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
W3 row 1 0.0 0.0 0.0
W3 row 2 0.0 0.0 0.0
W3 row 3 0.0 0.0 0.0
W3 row 4 0.0 0.0 0.0
W3 row 5 0.0 0.0 0.0
W3 row 6 0.0 0.0 0.0
W3 row 7 0.0 0.0 0.0
W3 row 8 0.0 0.0 0.0
W3 row 9 0.0 0.0 0.0
W3 row 10 0.0 0.0 0.0
W3 row 11 0.0 0.0 0.0
W3 row 12 0.0 0.0 0.0
W3 row 13 0.0 0.0 0.0
W3 row 14 0.0 0.0 0.0
W3 row 15 0.0 0.0 0.0
W3 row 16 0.0 0.0 0.0
W3 row 17 0.0 0.0 0.0
W3 row 18 0.0 0.0 0.0
W3 row 19 0.0 0.0 0.0
W3 row 20 0.0 0.0 0.0
W3 row 21 0.0 0.0 0.0
W3 row 22 0.0 0.0 0.0
W3 row 23 0.0 0.0 0.0
W3 row 24 0.0 0.0 0.0
W3 row 25 0.0 0.0 0.0
W3 row 26 0.0 0.0 0.0
W3 row 27 0.0 0.0 0.0
W3 row 28 0.0 0.0 0.0
W3 row 29 0.0 0.0 0.0
W3 row 30 0.0 0.0 0.0
W3 row 31 0.0 0.0 0.0
W3 row 32 0.0 0.0 0.0
W3 row 33 0.0 0.0 0.0
W3 row 34 0.0 0.0 0.0
W3 row 35 0.0 0.0 0.0
W3 row 36 0.0 0.0 0.0
W3 row 37 0.0 0.0 0.0
W3 row 38 0.0 0.0 0.0
W3 row 39 0.0 0.0 0.0
W3 row 40 0.0 0.0 0.0
W3 row 41 0.0 0.0 0.0
W3 row 42 0.0 0.0 0.0
W3 row 43 0.0 0.0 0.0
W3 row 44 0.0 0.0 0.0
W3 row 45 0.0 0.0 0.0
W3 row 46 0.0 0.0 0.0
W3 row 47 0.0 0.0 0.0
W3 row 48 0.0 0.0 0.0
W3 row 49 0.0 0.0 0.0
W3 row 50 0.0 0.0 0.0
W3 row 51 0.0 0.0 0.0
W3 row 52 0.0 0.0 0.0
W3 row 53 0.0 0.0 0.0
W3 row 54 0.0 0.0 0.0
W3 row 55 0.0 0.0 0.0
W3 row 56 0.0 0.0 0.0
W3 row 57 0.0 0.0 0.0
W3 row 58 0.0 0.0 0.0
W3 row 59 0.0 0.0 0.0
W3 row 60 0.0 0.0 0.0
W3 row 61 0.0 0.0 0.0
W3 row 62 0.0 0.0 0.0
W3 row 63 0.0 0.0 0.0
b3 0.0 0.0 0.0
END_EDITS