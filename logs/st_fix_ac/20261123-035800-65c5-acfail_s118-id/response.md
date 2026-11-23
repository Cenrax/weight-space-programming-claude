DIAGNOSIS: The output layer ignores the state. Logit 2 (+1 torque) beats logits 0 and 1 in every state the policy visits, so it applies constant +1 torque. Constant torque only shifts the resting pose (θ2 settles bent, sin_t2≈0.3) and adds no energy, so the links never swing up.

**Why it fails**

- **The output layer is one direction.** In every row of W3, columns 0 and 1 have nearly the same value, and column 2 has the opposite sign at about 1.4× the size. Examples: row 0 is (-0.103, -0.109, +0.152) and row 2 is (+0.098, +0.097, -0.140).
- **So the decision is just a sign test.** Logit 2 minus logit 0 equals 0.205 (from b3) plus a single weighted sum of h2.
- **That sum never flips.** The hidden layers apparently keep it positive for every state on the trace. All 500 actions are 2.
- **Constant torque cannot pump energy.** A fixed +1 torque is a conservative push. It moves the equilibrium to a bent pose, which is why sin_t2 hovers around +0.1 to +0.5 in the trace. The system just rocks slowly around that pose. cos_t1 never drops below about 0.97, and the tip never gets near the target height. The episode is truncated at 500 steps with return -500.

**How the fix works**

I linearised the dynamics around hanging straight down. That gives two oscillation patterns (normal modes):

- **Slow mode:** ω≈1.88 rad/s, with θ2 ≈ +2.8·θ1. Both links swing the same way. This is the large swing that lifts the tip.
- **Fast mode:** ω≈2.82 rad/s, with θ2 ≈ -1.79·θ1.

The motor's power input is τ·dθ2. With τ = sign(dθ1):

- In the slow mode, dθ2 has the same sign as dθ1, so energy is pumped in every step.
- In the fast mode, dθ2 has the opposite sign, so that mode is damped.

This is the classic bang-bang swing-up heuristic: torque in the direction of the first link's angular velocity. It should typically reach the target well within about 100 steps, though I could not simulate it to confirm.

**How the edit implements it**

- **Layer-1 unit 0:** reads only dθ1, so h1[0] = tanh(10·dθ1), roughly sign(dθ1).
- **Layer-2 unit 0:** reads only h1[0], so h2[0] = tanh(3·h1[0]).
- **Output layer:** all other contributions are zeroed. W3 row 0 is set to (-1, 0, +1) and b3 to 0.
- **Result:** logits = (-h2[0], 0, +h2[0]). The policy chooses action 2 when dθ1 > 0 and action 0 when dθ1 < 0. If dθ1 is exactly 0, the three-way tie also gives action 0.

EDITS:
W1[0,0] = 0.0
W1[1,0] = 0.0
W1[2,0] = 0.0
W1[3,0] = 0.0
W1[4,0] = 10.0
W1[5,0] = 0.0
b1[0] = 0.0
W2[0,0] = 3.0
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
b3  0.0 0.0 0.0
END_EDITS