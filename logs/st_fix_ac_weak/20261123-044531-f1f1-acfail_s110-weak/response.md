DIAGNOSIS: The output is effectively a single direction that always favours action 2. Constant +0.7 torque only bends the arm to a fixed offset (sin_t2≈0.3, sin_t1≈−0.05). Mean power τ·dθ2≈0, so no energy is pumped and the tip never rises.

**Why it fails**

- **The output layer only expresses one choice.** In every row of W3, columns 0 and 1 are nearly equal and column 2 is about −1.6× them (e.g. row 0: 0.109, 0.115, −0.180). The b3 gap also favours action 2 (0.125 vs −0.088). So the decision reduces to the sign of a single weighted sum of h2.
- **The network barely reacts to the velocities that matter.** The weights from dθ1 and dθ2 (W1 rows 4 and 5) are small, about 0.1–0.4. Near the bottom the velocities are only about ±0.3–0.6, so h2 hardly changes. The logit for +torque stays on top for all 500 steps.
- **I could not trace which hidden units hold it there.** That would need the full 64×64 forward pass, which I can't run. The trace shows the result: action 2 on every step.
- **Constant torque does no useful work.** A constant torque moves the arm to a new equilibrium instead of pumping it. The trace shows sin_t2 sitting around 0.2–0.4 and sin_t1 around −0.05, with small oscillations that never grow. The power put in, τ·dθ2, averages zero. With the weaker 0.7 motor there is no chance of stumbling onto a swing-up.

**How the fix works**

At the hanging position, positive elbow torque accelerates link 1 negatively (reaction torque −τ). Link 2's large inertia (I2 = 1) lets it act like a flywheel to push against.

So I pump link 1 the way you push a swing: apply τ = −sign(dθ1), so the reaction torque always points along link 1's motion.

- **It drives the fast mode.** In a small-angle analysis this policy drives the fast mode, where the links swing in anti-phase and link 1 moves a lot. The total power τ·dθ2 = 0.7·1.79·|dθ1| is always positive.
- **It damps the slow mode.** That mode is mostly link 2 whipping, which is useless here.
- **It cannot get stuck spinning.** Unlike pumping on sign(dθ2), link 2 can't be driven into endless spinning relative to link 1.
- **Rough timing estimate:** reaching the required ~25–32 J takes about 70–85 steps. In anti-phase, once link 1 passes about 135°, link 2 is above horizontal on the other side, so the tip clears the line.
- **Phase-lead term.** The switching function is σ = −dθ1 + 0.5·sinθ1. The small sinθ1 term makes the switch happen slightly before each swing extreme. This offsets the average 0.1 s delay from holding each action for 0.2 s.

**How it is wired into the network**

- **Hidden unit h1[0]** = tanh(10·(−dθ1 + 0.5·sinθ1)).
- **Hidden unit h2[0]** = tanh(10·h1[0]). All its other inputs and its bias are set to zero.
- **Output logits** are [−h2[0], 0, +h2[0]]. All other W3 rows and b3 are zeroed.
- **Resulting actions:** dθ1 > 0 gives action 0 (−0.7 torque), and dθ1 < 0 gives action 2 (+0.7 torque).

EDITS:
W1[0,0] = 0
W1[1,0] = 5
W1[2,0] = 0
W1[3,0] = 0
W1[4,0] = -10
W1[5,0] = 0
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
W3 row 0  -1 0 1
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
b3 0 0 0
END_EDITS