DIAGNOSIS: The output layer is a single "+1 torque" detector: W3 col2 ≈ −1.4×col0 and b3 favours action 2, so the logits never leave the action-2 regime. Constant torque only offsets the pendulum and pumps no energy, so the swing stays tiny (|dt1|<0.42) for all 500 steps.

**Why it fails**

- **The output layer is effectively one-dimensional.** For every h2 unit, W3[j,2] ≈ −1.4·W3[j,0] and W3[j,1] ≈ 1.25·W3[j,0]. Two examples:
  - row 0 is (−0.077, −0.093, +0.116)
  - row 3 is (+0.076, +0.099, −0.136)
- **So one scalar decides everything.** If s = Σ_j h2_j·W3[j,2], then logit2 − logit0 ≈ 2.4·s + 0.166. That 0.166 comes from b3 = (−0.068, −0.076, +0.098), which already biases toward action 2.
- **That scalar never changes sign on the states the policy visits.** The hidden layers saturate into a fixed pattern, and the policy picks action 2 for 500 of 500 steps.
- **Constant torque cannot swing the system up.** A constant joint torque only shifts the equilibrium. The power injected into the system is τ·θ̇2, and with τ fixed at +1 this averages to about zero over each oscillation.
- **The trace confirms it.** The links wobble around a slightly bent pose (sin_t2 ≈ +0.3 to +0.5). The motion beats with a period of about 85 steps (t = 0, 90, 170, 260, 340, 430 look alike). The velocities never grow: |dt1| < 0.42 and |dt2| < 0.82. cos_t1 never drops below 0.97, so the tip never gets anywhere near height 1.

**What the controller must do**

- **Energy requirement.** From the equations, τ is the generalized force on θ2, so dE/dt = τ·θ̇2 exactly. The lowest-energy configuration that satisfies the goal is link 1 horizontal with link 2 pointing up. That requires about 24.5 J above the hanging rest state.
- **Low-frequency mode (links swinging together, ω ≈ 1.9 rad/s).** The torque couples only weakly into this mode. Pumping it alone needs about 19 s (around 97 steps) to reach the required energy, which is too slow.
- **High-frequency mode (links in opposition, ω ≈ 2.8 rad/s).** The bang-bang law τ = sign(θ̇2) gives the maximum possible energy gain per step, mostly through this mode. In the linearised model it reaches the required energy in about 9 s (around 46 steps).
- **How the swing should finish.** At that energy, link 1 swings to roughly horizontal while link 2 folds back toward −π relative to link 1. The same torque law then helps link 2 flip over the top while link 1 is high, which is the goal configuration.
- **Caveat.** This is based on linearised analysis, not simulation. I have not tested it, and the post-flip behaviour at high energy is uncertain.

**The edit**

The new policy is: action = 2 if dt2 > 0, else action 0.

- **Hidden layer 1:** unit 0 becomes h1_0 = tanh(10·dt2). All its other input weights and its bias are set to 0.
- **Hidden layer 2:** unit 0 becomes h2_0 = tanh(5·h1_0). Every other input into this unit is zeroed, so its sign always equals the sign of dt2.
- **Output layer:** only h2_0 feeds the logits, through W3 row 0 = (−5, 0, 5). All other W3 rows are zeroed. b3 is set to (0, −1, 0), so action 1 (zero torque) is never chosen.

EDITS:
W1[0,0] = 0.0
W1[1,0] = 0.0
W1[2,0] = 0.0
W1[3,0] = 0.0
W1[4,0] = 0.0
W1[5,0] = 10.0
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
W3 row 0  -5.0 0.0 5.0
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