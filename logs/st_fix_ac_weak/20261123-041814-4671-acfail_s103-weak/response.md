DIAGNOSIS: The output layer favours action 2 almost regardless of state, so the policy applies constant +torque for all 500 steps. A constant torque only shifts the resting pose and pumps no energy. In the trace, cos_t1 never drops below 0.985.

**Why it fails**

- **The trace.** The policy chose action 2 at all 500 steps. With no switching, the torque just holds the arm at a slightly bent equilibrium; sin_t2 hovers around +0.1 to +0.4. The arm then jiggles with tiny amplitude: |sin_t1| < 0.18 and |dt1| < 0.35 throughout. A constant torque does no net work over a swing cycle. Power into the system is torque·dθ2, which averages to zero, so the energy never grows.
- **Where it shows in the weights.** The W3 rows are almost all of the form (−a, −a, +b) or (+a, +a, −b). The two layer-2 groups therefore carry the same sign pattern, and the policy ends up stuck on action 2 for every state the arm visits near the bottom. b3 adds to this: +0.103 for action 2 versus −0.072 and −0.083 for the others. Nothing in the net produces a torque that alternates with the swing, which is what's needed to pump energy. The 30% weaker motor makes any marginal pumping even less effective.

**The fix: a swing-pumping controller**

The new policy applies torque in the direction of the first link's angular velocity: action 2 if dθ1 > 0, otherwise action 0. This is a bang-bang version of Spong's pumping strategy, where θ2 is driven toward the direction of dθ1.

Why this adds energy:
- In the low-frequency "swing" mode of the double pendulum, θ2 moves in phase with θ1, so dθ2 has the same sign as dθ1.
- Each time dθ1 reverses, the torque flips and drives θ2 the same way, again keeping dθ2 aligned with the torque.
- So torque·dθ2 is positive on average and the swing amplitude grows every half-cycle.
- With the 0.7 torque, θ2 cannot be driven far enough to make link 2 spin over (gravity restores it), so the energy goes into swinging link 1 up until the tip crosses the target height.

**How it is wired**

- **Hidden unit h1[0]** = tanh(20·dθ1). All other inputs to it and its bias are zeroed.
- **Hidden unit h2[0]** = tanh(5·h1[0]). Every other input to it and its bias are zeroed, so it is an essentially saturated ±1 sign of dθ1.
- **Output layer:** W3 row 0 is set to (−1, 0, +1), all other W3 rows to 0, and b3 to 0. The logits are then (−s, 0, s), so the policy picks action 2 when dθ1 > 0 and action 0 when dθ1 < 0.

EDITS:
W1[0,0] = 0
W1[1,0] = 0
W1[2,0] = 0
W1[3,0] = 0
W1[4,0] = 20.0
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