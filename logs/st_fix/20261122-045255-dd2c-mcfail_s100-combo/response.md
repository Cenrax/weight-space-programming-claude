DIAGNOSIS: The output always favours action 2. b3 gives action 2 a +0.235 head start over action 0, and the hidden layers never produce a velocity-sign signal large enough to flip it. So the car pushes right every step and just rocks between about -0.47 and -0.30.

## Why it fails

- **The trace.** All 200 actions are 2 ("accelerate right"). The car swings between about -0.47 and -0.30, period about 75 steps, and the swing never grows.
- **Why constant pushing can't work.** A constant force can't pump energy into the oscillation. The engine force (0.001) is smaller than the gravity term (up to 0.0025). Pushing right all the time only shifts where the car settles; it is still a fixed-amplitude oscillation. Pushing right while the car moves left (t=40–75, 120–150, 195–199) actively removes energy.
- **The weights.** W3 has an almost rank-1 structure. Each row is roughly c·(+0.12, +0.045, -0.14) or its negative. The logit difference between action 2 and action 0 is therefore about 0.26·(signed sum of h2) + 0.235, where the 0.235 comes from b3[2] = 0.125 minus b3[0] = -0.110.
- **No velocity signal.** The first layer has tiny weights on velocity (|W1[1,j]| ≲ 0.47), and velocities are only ~0.007. So velocity moves the first-layer pre-activations by at most ~0.003, which is negligible. The h2 sum therefore barely changes along the trajectory and never overcomes the +0.235 bias.
- **Result.** The network is effectively a constant "push right" policy.

## The fix

I implement the classic energy-pumping controller: accelerate in the direction the car is already moving.

- action = 2 if v > 0
- action = 0 if v ≤ 0

At v = 0 all logits tie, and ties go to index 0, so the car pushes left. From any start in [-0.6, -0.4], this policy adds energy on every half-swing and reaches the flag in roughly 100–120 steps, well under the 200-step limit.

How it is wired:
- **Hidden unit 0 of layer 1:** h1[0] = tanh(100·v). I zero its position weight and bias.
- **Hidden unit 0 of layer 2:** h2[0] = tanh(10·h1[0]). Every other input to it (column 0 of W2, and b2[0]) is set to 0. This makes h2[0] an exact odd, monotone function of v, with the same sign as v.
- **Output layer:**
  - All W3 rows except row 0 are zeroed, and b3 = 0.
  - W3 row 0 = (-1, 0, +1), so the logits are (-h, 0, +h) with h = h2[0].
  - h > 0 gives action 2, h < 0 gives action 0, and h = 0 is a tie, which goes to action 0.
- **Other units:** all other hidden units still compute values, but nothing reads them.

EDITS:
W1[0,0] = 0
W1[1,0] = 100
b1[0] = 0
W2 row 0  10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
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
W2[64,0] = 0
W2[65,0] = 0
W2[66,0] = 0
W2[67,0] = 0
W2[68,0] = 0
W2[69,0] = 0
W2[70,0] = 0
W2[71,0] = 0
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
W3 row 64  0 0 0
W3 row 65  0 0 0
W3 row 66  0 0 0
W3 row 67  0 0 0
W3 row 68  0 0 0
W3 row 69  0 0 0
W3 row 70  0 0 0
W3 row 71  0 0 0
b3  0 0 0
END_EDITS