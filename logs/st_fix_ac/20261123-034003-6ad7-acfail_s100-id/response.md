DIAGNOSIS: The output depends on no velocity. b3 and the shared W3 readout make logit 2 win in every state, so torque is always +1. A constant torque only shifts the equilibrium (θ2≈+0.3) and pumps no energy, since ∫τ·dθ2≈0. The links barely swing.

## Why it fails

**The trace.** The policy chose action 2 on all 500 steps.

- Under a constant torque of +1, the acrobot just oscillates around a shifted equilibrium.
- I estimated that equilibrium by solving K·q = [0,1] with the gravity stiffness K linearized at the bottom. The result is θ1 ≈ −0.07 and θ2 ≈ +0.27.
- That matches the trace. sin_t2 hovers around +0.1 to +0.5, and sin_t1 is slightly negative on average.
- cos_t1 never drops below 0.97, so link 1 never swings.

**Why constant torque does nothing.** The torque does work on the system at rate τ·dθ2. With τ fixed at +1, this averages to zero over each oscillation. No energy is ever pumped in, and the amplitude stays at the initial-noise level for the whole episode.

**The weights.** The readout cannot express "switch direction with the motion":

- The columns of W3 are almost perfectly proportional across all 64 rows. Column 2 is roughly −1.4 times columns 0 and 1, e.g. row 5 is (−0.102, −0.114, +0.150) and row 6 is (+0.101, +0.108, −0.149).
- So the network effectively computes one scalar and compares it with the biases.
- b3 favours action 2 (+0.106 versus −0.076 and −0.085).
- The hidden units do not flip that scalar's sign with the sign of dθ2. The decision ends up constant.

## The fix: bang-bang energy pumping, τ = sign(dθ2)

The torque acts only on the relative joint, so the total mechanical energy changes at dE/dt = τ·dθ2. Choosing τ = sign(dθ2) maximises the energy gain on every step, and energy rises monotonically.

**Expected behaviour (from a linearized estimate, untested):**
- The fast anti-phase mode, with a period of about 11 steps, grows by roughly 0.36 rad of θ2 per half cycle.
- This should reach the nonlinear regime within about 30 steps.
- After that, link 2 whips or spins while gaining about |dθ2|·0.2 J per step.
- The joint torque is internal, so angular-momentum coupling forces link 1 to swing or counter-rotate over the top.
- The tip should then cross the target height. I estimate this happens within roughly 60–100 steps, but I could not run it.

**Implementation:**
- Hidden unit h1[0] = tanh(50·dθ2), using only input 5.
- h2[0] = tanh(5·h1[0]). I zero all other weights into this unit so the other units cannot bias the switching point.
- The output reads only h2[0]: logit0 = −10·h, logit2 = +10·h, and logit1 = −1.
- All other W3 rows are zeroed, so the remaining units have no effect.
- Result: action 2 when dθ2 > 0, action 0 when dθ2 < 0.

EDITS:
W1[0,0] = 0.0
W1[1,0] = 0.0
W1[2,0] = 0.0
W1[3,0] = 0.0
W1[4,0] = 0.0
W1[5,0] = 50.0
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
W3 row 0 -10.0 0.0 10.0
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
b3 0.0 -1.0 0.0
END_EDITS