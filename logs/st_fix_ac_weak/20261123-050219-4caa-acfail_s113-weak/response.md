DIAGNOSIS: The net outputs action 2 (+torque) in every state. Constant torque only shifts the pendulum's rest point (θ2≈+0.19, θ1≈−0.05) and adds no net energy (∫τ·θ̇2 dt≈0). The links just wobble near the bottom for 500 steps.

## Why it fails

- **What the trace shows.** All 500 actions are 2. The state never leaves a small oscillation around a shifted rest point: sin_t2 stays between −0.07 and +0.44 (mean ≈0.2), sin_t1 averages ≈−0.05, and both velocities stay below ~0.65.
- **Why that offset appears.** With link stiffness K = g·[[2, .5], [.5, .5]] and torque 0.7 on joint 2, the static deflection is θ = [−0.048, +0.19]. That matches the trace.
- **Why no energy is gained.** The only energy input is the power τ·θ̇2. With τ held constant, this integrates to roughly zero over each oscillation, so the swing never grows.
- **What the weights show.** W3 is effectively one direction:
  - In every row, columns 0 and 1 are nearly equal and column 2 has the opposite sign, e.g. row 0 = (−0.115, −0.102, +0.151) and row 5 = (+0.089, +0.070, −0.133).
  - b3 = (−0.088, −0.077, +0.106) adds a further +0.19 bias toward action 2.
  - For the small near-bottom states this policy visits, the h2 pattern stays aligned with column 2, so logit2 always wins.
- **Possible link to the weaker motor.** One plausible reading is that the policy's switch to other actions sits in a region of larger swings that the full-strength motor might reach. The weaker motor's swings never get there, so the policy locks in "always +torque."

## The fix: bang-bang energy pumping, τ = 0.7·sign(θ̇2)

The input power is τ·θ̇2. Applying torque in the direction of the joint-2 velocity therefore gives power 0.7·|θ̇2| ≥ 0 at every instant, which is the fastest possible energy gain.

- **Speed estimate.** A linearized estimate says the relay mostly excites the fast, counter-swinging mode, because it absorbs energy about twice as fast as the slow mode. That mode reaches the ~24.5 J needed (tip height > 1) in about 13 s, roughly 65 steps.
- **Comparison.** Pumping with sign(θ̇1) excites only the slow mode and needs about 27 s, which is too slow for the 100-step limit.
- **Behaviour.** The pump starts immediately from the tiny initial velocities and has no deadband. Energy keeps rising until the large chaotic swings put the tip above the line.
- **Caveat.** I could not test this. The 65-step figure is a linear estimate, and whether the large swings put the tip over the line within 100 steps is plausible rather than proven.

## How the edit implements it

I repurpose a single path through the network and silence everything else:

- **Hidden unit h1_0** = tanh(10·θ̇2). Only W1[5,0] is nonzero, and b1[0] = 0.
- **Hidden unit h2_0** = tanh(10·h1_0). Only W2[0,0] is nonzero, and b2[0] = 0.
- **Output layer.** W3 row 0 = (−10, 0, +10), all other W3 rows are zero, and b3 = 0.
- **Resulting rule.** If θ̇2 > 0, the policy picks action 2 (+0.7 torque); if θ̇2 < 0, it picks action 0 (−0.7 torque). An exact tie goes to action 0.

EDITS:
W1[0,0] = 0
W1[1,0] = 0
W1[2,0] = 0
W1[3,0] = 0
W1[4,0] = 0
W1[5,0] = 10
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
b3  0 0 0
END_EDITS