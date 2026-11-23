DIAGNOSIS: The output layer is biased toward action 2 and the hidden code barely depends on the velocities, so the policy always applies +1 torque. A constant torque only shifts the resting pose and adds no net energy, so the arm never swings up.

## Why it fails

- **Output layer.** In W3, column 2 has the opposite sign to columns 0 and 1 in every row. For example, row 0 is (0.109, 0.115, -0.180) and row 2 is (-0.069, -0.052, 0.124). The output bias b3 = (-0.088, -0.085, +0.125) also favours action 2.
- **Layer-2 biases line up with that.** Units whose W3 column-2 weight is positive have positive b2:
  - Units 2, 3, 6, 10, 12 have b2 ≈ +0.11.
  - Units whose W3 column-2 weight is negative have negative b2: units 0, 1, 4, 5, 7 have b2 ≈ -0.11.
  
  So logit 2 gets a constant boost that does not depend on the state.
- **The state signal is too weak to overcome it.** The input-dependent part of the pre-activations is small: |W1| is about 0.2, and the velocities in the trace are only about 0.5. Action 2 therefore wins at every step (500/500 in the trace).
- **What constant +1 torque does physically.** It moves the equilibrium to θ2 ≈ +0.27 rad, θ1 ≈ -0.07 rad. The trace matches this: sin_t2 oscillates around about 0.3 and sin_t1 is slightly negative on average.
- **No energy is pumped.** The power the motor delivers is τ·dθ2. With τ fixed at +1, this averages to zero over an oscillation. Amplitudes stay tiny (cos_t1 > 0.97 throughout), and the tip never gets near height 1.

## The fix

Since the power delivered by the motor is τ·dθ2, the energy-maximising bang-bang rule is τ = sign(dθ2). I add a small phase-lead term to make up for the 0.2 s hold time of each action:

τ = sign(dθ2 − 0.4·sin θ2)

The −0.4·sin θ2 term does two things:
- It leads dθ2 by roughly the average actuation delay.
- It gives mild stiffness on the elbow, which works against runaway spinning of link 2.

My reasoning (not tested, since I cannot run it): in a linear analysis about the hanging position, this rule mainly pumps the faster swing mode. Energy then grows roughly quadratically in time, reaching the roughly 25–40 J needed in about 50–60 steps. Once the energy is that high, the motion becomes strongly nonlinear and the tip should cross the target line soon after. I expect this to land within the 100-step budget in most episodes, but that is an estimate.

## How the network implements it

- **Hidden unit 0 (layer 1):** h1[0] = tanh(10·dθ2 − 4·sin θ2). Its other input weights and its bias are set to 0.
- **Hidden unit 0 (layer 2):** h2[0] = tanh(5·h1[0]). All other inputs to this unit are zeroed, so it is effectively ±1.
- **Output layer:** W3 is zeroed except row 0, which is (−10, 0, +10). b3 is set to (0, −5, 0).
- **Result:** the action is +1 torque when dθ2 − 0.4·sin θ2 > 0, and −1 torque otherwise. All other units are disconnected from the output.

EDITS:
W1[0,0] = 0
W1[1,0] = 0
W1[2,0] = 0
W1[3,0] = -4.0
W1[4,0] = 0
W1[5,0] = 10.0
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
W3 row 0 -10.0 0 10.0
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
b3 0 -5.0 0
END_EDITS