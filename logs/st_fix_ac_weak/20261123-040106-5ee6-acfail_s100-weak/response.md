DIAGNOSIS: The net ignores velocities and outputs action 2 (+torque) on all 500 steps. A constant torque does no net work. It only shifts the hang angle, so the acrobot jiggles near the bottom (cos_t1 ≥ 0.985) and never gains energy.

## Why it fails

- **No variation in the output.** The trace shows action 2 on every step, whatever the state. The sign of dt1 and dt2 flips many times (for example dt2 is +0.52 at t=70 and −0.43 at t=100), yet the action never changes.
- **Velocity inputs are too weak to matter.** The velocity weights (W1 rows 4 and 5) are small, about ±0.1 to 0.3. The velocities seen at the bottom are only about ±0.5. So the first hidden layer barely responds to motion.
- **The output layer is biased toward action 2.** W3 column 2 has the opposite sign to columns 0 and 1 for every hidden unit, with roughly 1.4× their magnitude. b3[2] = +0.106 versus −0.076 and −0.085 for the other two. Together with the nearly constant layer-2 activation pattern, this keeps logit 2 on top in every state.
- **A constant torque injects no energy.** The power delivered by the motor is τ·dθ2. With τ fixed at +0.7, this averages to zero over each oscillation. The link just settles around a slightly bent equilibrium (sin_t2 ≈ +0.1 to 0.4) and oscillates with tiny amplitude. The run truncates at 500 steps with return −500.

## The fix

The policy needs to pump energy every step. The rule I implemented is:

τ = +0.7 if (dθ2 + 0.3·dθ1) > 0, else −0.7

Why this rule:

- **The dθ2 term maximises energy input.** Applying torque in the direction of dθ2 makes τ·dθ2 > 0 almost always, which is the most energy the 0.7 motor can inject.
- **Both oscillation modes get pumped.** In the linearised system there are two modes:
  - a fast "zig-zag" mode, where dθ2 ≈ −1.8·dθ1;
  - a slow mode, where dθ2 ≈ 2.8·dθ1.
  
  For any dθ1 coefficient below about 1.8, both modes get positive work.
- **The dθ1 term helps at turning points.** When dθ2 ≈ 0, the dθ1 term takes over and swings link 2 toward the direction link 1 is moving. This is the idea behind Spong's swing-up controller, and it helps lift link 1.

The required energy rise is at least 24.5 J. A rough estimate, based on linearised mode analysis and a crude hand simulation, puts swing-up near the 100-step budget. I could not run it, so success within 100 steps is not guaranteed, especially with the weaker motor.

## How the edit implements it

- **Hidden unit h1_0:** `h1_0 = tanh(6·dt1 + 20·dt2)`. Its other input weights and its bias are set to 0.
- **Hidden unit h2_0:** `h2_0 = tanh(10·h1_0)`. Column 0 of W2 is zeroed except row 0, and b2[0] = 0. So h2_0 is a sharp, unbiased sign of (dθ2 + 0.3·dθ1).
- **Output layer:**
  - All other W3 rows are zeroed.
  - W3 row 0 = (−10, 0, +10), so logit2 − logit0 = 20·h2_0.
  - b3 = (0, −1, 0), so action 1 (zero torque) is never chosen.
  - The result is action 2 when the signal is positive and action 0 otherwise.

EDITS:
W1[0,0] = 0
W1[1,0] = 0
W1[2,0] = 0
W1[3,0] = 0
W1[4,0] = 6
W1[5,0] = 20
b1[0] = 0
W2[0,0] = 10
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
W3 row 0  -10 0 10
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
b3  0 -1 0
END_EDITS