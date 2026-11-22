DIAGNOSIS: The net outputs action 2 (push right) in every state, whatever the velocity. The engine alone cannot beat gravity, so the car rocks between about -0.47 and -0.30 and never builds the swing needed to reach the flag.

## Why it fails

**What the trace shows.** All 200 actions are 2. Velocity changes sign many times (around t=40, 75, 115, 155, 190), but the action never changes. The car settles into a fixed oscillation with position between about -0.47 and -0.30. Pushing right while the car rolls left fights the motion and removes energy. The amplitude never grows, and the episode is truncated at -200.

**What the weights show.** The output layer is nearly antisymmetric. Every W3 row is roughly `(+0.115, +0.045, -0.137)` or `(-0.115, -0.045, +0.137)`. So the decision reduces to one signal: logit2 − logit0 ≈ 0.25 · Σ ±h2. On top of that, b3 adds a fixed preference for right: 0.125 − (−0.110) = +0.235.

**Why velocity doesn't matter.** In the first layer, the velocity weights (W1 row 1, about ±0.3) multiply velocities of only about ±0.007. Velocity therefore barely moves any hidden unit. The hidden activity is dominated by biases and position, so it is almost constant over the visited states. Combined with the b3 offset, the argmax is always action 2.

## The fix

I replace the policy with the classic energy-pumping rule: push in the direction of motion. That is action 2 if v > 0, and action 0 if v < 0. This adds energy on every swing and reaches the flag in roughly 100–125 steps from every start in [-0.6, -0.4]. The rule is wired through one isolated path:

**First layer (hidden unit 0).** W1[1,0] = 1000, W1[0,0] = 0, b1[0] = 0, so h1[0] = tanh(1000·v). This is a sharp sign detector for velocity.

**Second layer (hidden unit 0).** W2[0,0] = 10, all other inputs into this unit are set to 0, and b2[0] = 0. So h2[0] = tanh(10·h1[0]) carries only the velocity sign.

**Output layer.**
- W3 row 0 = (-1, 0, 1), every other W3 row = 0, and b3 = 0.
- The logits become (−h, 0, h) with h = h2[0].
- If v > 0, the policy picks action 2. If v < 0, it picks action 0.

**Starting velocity of exactly 0.** All three logits tie at 0, and ties go to the lowest index, so the car pushes left first. That simply starts the pumping in the other direction, which also works.

EDITS:
W1[0,0] = 0.0
W1[1,0] = 1000.0
b1[0] = 0.0
W2[0,0] = 10.0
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
W3 row 0 -1.0 0.0 1.0
W3 row 1 0.0 0.0 0.0
W3 row 2 0.0 0.0 0.0
W3 row 3 0.0 0.0 0.0
W3 row 4 0.0 0.0 0.0
W3 row 5 0.0 0.0 0.0
W3 row 6 0.0 0.0 0.0
W3 row 7 0.0 0.0 0.0
W3 row 8 0.0 0.0 0.0
W3 row 9 0.0 0.0 0.0
W3 row 10 0.0 0.0 0.0
W3 row 11 0.0 0.0 0.0
W3 row 12 0.0 0.0 0.0
W3 row 13 0.0 0.0 0.0
W3 row 14 0.0 0.0 0.0
W3 row 15 0.0 0.0 0.0
W3 row 16 0.0 0.0 0.0
W3 row 17 0.0 0.0 0.0
W3 row 18 0.0 0.0 0.0
W3 row 19 0.0 0.0 0.0
W3 row 20 0.0 0.0 0.0
W3 row 21 0.0 0.0 0.0
W3 row 22 0.0 0.0 0.0
W3 row 23 0.0 0.0 0.0
W3 row 24 0.0 0.0 0.0
W3 row 25 0.0 0.0 0.0
W3 row 26 0.0 0.0 0.0
W3 row 27 0.0 0.0 0.0
W3 row 28 0.0 0.0 0.0
W3 row 29 0.0 0.0 0.0
W3 row 30 0.0 0.0 0.0
W3 row 31 0.0 0.0 0.0
W3 row 32 0.0 0.0 0.0
W3 row 33 0.0 0.0 0.0
W3 row 34 0.0 0.0 0.0
W3 row 35 0.0 0.0 0.0
W3 row 36 0.0 0.0 0.0
W3 row 37 0.0 0.0 0.0
W3 row 38 0.0 0.0 0.0
W3 row 39 0.0 0.0 0.0
W3 row 40 0.0 0.0 0.0
W3 row 41 0.0 0.0 0.0
W3 row 42 0.0 0.0 0.0
W3 row 43 0.0 0.0 0.0
W3 row 44 0.0 0.0 0.0
W3 row 45 0.0 0.0 0.0
W3 row 46 0.0 0.0 0.0
W3 row 47 0.0 0.0 0.0
W3 row 48 0.0 0.0 0.0
W3 row 49 0.0 0.0 0.0
W3 row 50 0.0 0.0 0.0
W3 row 51 0.0 0.0 0.0
W3 row 52 0.0 0.0 0.0
W3 row 53 0.0 0.0 0.0
W3 row 54 0.0 0.0 0.0
W3 row 55 0.0 0.0 0.0
W3 row 56 0.0 0.0 0.0
W3 row 57 0.0 0.0 0.0
W3 row 58 0.0 0.0 0.0
W3 row 59 0.0 0.0 0.0
W3 row 60 0.0 0.0 0.0
W3 row 61 0.0 0.0 0.0
W3 row 62 0.0 0.0 0.0
W3 row 63 0.0 0.0 0.0
b3 0.0 0.0 0.0
END_EDITS