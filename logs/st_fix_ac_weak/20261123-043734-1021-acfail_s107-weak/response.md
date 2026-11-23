DIAGNOSIS: The output layer is biased toward action 2 regardless of state, so the policy applies a constant +torque. A constant torque only bends the chain to a fixed offset and adds no net energy, so the links never swing up.

## Why it fails

**Output layer.** The W3 columns for actions 0 and 1 are nearly identical, and the column for action 2 is roughly their negative (for example row 0 is 0.076, 0.064, -0.119 and row 1 is -0.106, -0.107, 0.140).

**Bias alignment.** For essentially every second-layer unit, the sign of b2[j] matches the sign of W3[j,2]:
- b2[0] = -0.099 with W3[0,2] = -0.119
- b2[1] = +0.095 with W3[1,2] = +0.140
- b2[3] = -0.103 with W3[3,2] = -0.145
- b2[13] = +0.017 with W3[13,2] = +0.043

The first-layer weights are small, and near the hanging position the inputs vary only slightly. So each h2 unit stays near the sign of its bias. Summed over 64 units, this gives logit2 about 1.5 more than the other logits, plus b3[2] = +0.104 versus -0.08 for the others. The state-dependent part of the logits never overcomes this.

**What the trace shows.**
- Action 2 is chosen on all 500 steps.
- Constant torque just holds link 2 at a small bend: sin_t2 sits around +0.1 to +0.4.
- The system jitters near the bottom: cos_t1 ≥ 0.985 throughout, and |dt1| < 0.35.
- Constant torque injects no net energy, since the energy rate equals torque × dθ2, which averages out to zero.

## The fix

I replace the policy with an energy-pumping controller wired through a single clean path. Every other hidden unit is disconnected from the output.

**Choice of controller.** I linearised the dynamics about the hanging position:
- Mass matrix M = [[4.5, 1.75], [1.75, 1.25]].
- Gravity stiffness K = [[19.6, 4.9], [4.9, 4.9]].

This gives two modes:
- A slow mode (ω ≈ 1.9 rad/s) with θ2 ≈ +2.8·θ1.
- A fast mode (ω ≈ 2.8 rad/s) with θ2 ≈ -1.8·θ1, where the links move in opposition.

Applying torque τ on joint 2 always accelerates θ1 in the opposite direction, because ∂ddθ1/∂τ = -d2/(d1·den) < 0 for all θ2. So τ = -sign(dθ1) directly pushes link 1 along its swing. In the fast mode this also equals sign(dθ2), so power τ·dθ2 ≥ 0 is maximal there. This matters because the fast mode is by far the most efficient way to lift link 1: it reaches the Λ-shaped configuration that crosses the target.

A rough linear estimate with the 0.7 torque gives about 70 to 85 steps to reach the target. Pumping only the slow mode would take about 140 steps. I also add a small +0.3·dθ2 term. This keeps power positive near link-1 turning points and avoids feeding a runaway spin of link 2.

**Implementation.** The policy is action 2 if (-dθ1 + 0.3·dθ2) > 0, otherwise action 0. It is wired as follows:
- h1[0] = tanh(-10·dθ1 + 3·dθ2), with the rest of its inputs and its bias set to zero.
- h2[0] = tanh(5·h1[0]), with all other inputs to h2[0] zeroed and b2[0] = 0.
- W3 keeps only row 0 = [-1, 0, 1], and b3 = 0. The logits become [-h, 0, h], so the sign of the pumping signal selects -torque or +torque.

I could not run this, so the step-count estimates are from the linearised model, not from simulation.

EDITS:
W1[0,0] = 0
W1[1,0] = 0
W1[2,0] = 0
W1[3,0] = 0
W1[4,0] = -10
W1[5,0] = 3
b1[0] = 0
W2[0,0] = 5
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
W3 row 0 -1 0 1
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