DIAGNOSIS: Velocity enters only via W1 row 1 weights of about 0.1–0.5, while |v| ≤ 0.007, so hidden units barely see it. The output is dominated by b3 (+0.104 for action 2, −0.103 for action 0), so the net always pushes right and never pumps energy.

**Why it fails**

- **The trace.** All 200 actions are 2 (push right), whatever the sign of the velocity. The car swings back and forth between about −0.47 and −0.30 with velocity peaking near ±0.007. Constant right thrust only moves the car's rest point slightly to the right of the valley floor. No energy is ever added, so it never climbs the hill.
- **Velocity is invisible to the hidden layer.** The weights from velocity, W1 row 1, have magnitude of about 0.1–0.5. Multiplied by |v| ≤ 0.007, each contributes about 0.003 to a pre-activation. That is negligible next to b1 (about ±0.1) and the position terms (about 0.3 × 0.4).
- **The output is effectively one-dimensional.** In W3, column 0 is roughly the negative of column 2, and column 1 is small. So the decision is the sign of one hidden aggregate plus the bias gap between actions 2 and 0 (b3[2] − b3[0] ≈ 0.21).
- **The result is a constant decision.** Over the visited states the aggregate does not flip sign with velocity, so argmax is always action 2.

**The fix: a hard-wired energy-pumping controller**

The rule is: push right if v > 0, otherwise push left. This classic bang-bang policy solves MountainCar-v0 from all starts in [−0.6, −0.4] in roughly 85–125 steps.

1. **Velocity detector in layer 1.** I repurpose hidden unit h1[0]:
   - W1[0,0] = 0, W1[1,0] = 1000, b1[0] = 0.
   - So h1[0] = tanh(1000·v), which is ±1 once |v| > 0.003 and carries the correct sign otherwise.
2. **Isolated relay in layer 2.** I set h2[0] = tanh(10·h1[0]):
   - W2[0,0] = 10 and b2[0] = 0.
   - Every other entry in column 0 of W2 is set to 0, so no other unit feeds h2[0].
3. **Output layer reads only h2[0].**
   - W3 row 0 = [−5, 0, 5], all other W3 rows = 0.
   - b3 = [0, −1, 0], so "no push" (logit −1) never wins.
   - For v > 0 the policy picks action 2; for v < 0 it picks action 0.
   - At exactly v = 0 (the start), logits tie at 0 and argmax picks action 0. Pushing left first is the efficient way to begin swinging.

EDITS:
W1[0,0] = 0
W1[1,0] = 1000
b1[0] = 0
W2[0,0] = 10
b2[0] = 0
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
W3 row 0 -5 0 5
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
W3 row 64 0 0 0
W3 row 65 0 0 0
W3 row 66 0 0 0
W3 row 67 0 0 0
W3 row 68 0 0 0
W3 row 69 0 0 0
W3 row 70 0 0 0
W3 row 71 0 0 0
b3 0 -1 0
END_EDITS