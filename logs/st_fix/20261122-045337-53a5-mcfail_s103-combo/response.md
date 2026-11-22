DIAGNOSIS: The output layer is effectively rank 1: every W3 row is about (a, a/2, -1.35a) and b3 favours action 2. The policy reduces to one scalar that stays on the "right" side, so it always pushes right and the car rocks between -0.47 and -0.30 without building energy.

**Why it fails**

- **The output layer encodes almost one direction.** Every W3 row has the same shape, roughly (a, 0.5a, -1.35a). For example, row 0 is (-0.090, -0.049, 0.125) and row 1 is (0.049, 0.024, -0.064). So the logits are essentially one scalar s = Σ h2_j·a_j. This scalar trades action 0 against action 2, and action 1 never wins. Since b3 = (-0.080, -0.040, 0.115) adds a bias of about 0.2 toward action 2, and the hidden layers keep s on the "right" side for every observation seen, the argmax is always 2.
- **The trace confirms this.** All 200 actions are 2, including steps 40–75 and 115–150 where velocity is negative.
- **Constant right-thrust cannot reach the goal.** Pushing right against the slope only shifts the equilibrium. The car oscillates between about -0.47 and -0.30 with an amplitude that never grows, and the episode is truncated at -200.
- **The missing behaviour is energy pumping.** The policy needs to accelerate in the direction of motion, which raises total energy every swing.

**The fix: hard-wire "push in the direction of velocity"**

1. **Velocity detector in layer 1.** Hidden unit h1[0] becomes tanh(100·v), using W1[1,0]=100, W1[0,0]=0 and b1[0]=0.
2. **Relay in layer 2.** Hidden unit h2[0] becomes tanh(10·h1[0]). I zero the rest of W2 column 0 and set b2[0]=0. Its sign is therefore exactly sign(v).
3. **Read-out.** All of W3 is zeroed except row 0, which becomes (-1, 0, +1), and b3 is set to 0.
   - If v > 0, action 2 (push right) wins.
   - If v < 0, action 0 (push left) wins.
   - If v = 0 (at reset, or at the left wall), all logits tie and the lowest index wins, giving action 0. Pushing left first is a fine way to start the swing.

At the left wall, gravity plus the left push still produces a positive velocity, so the car cannot get stuck there. This bang-bang energy-pumping policy is known to solve MountainCar from starts in [-0.6, -0.4] in roughly 90–125 steps, well under the 200-step limit. I could not run it to confirm this here.

EDITS:
W1[0,0] = 0.0
W1[1,0] = 100.0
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
W2[64,0] = 0.0
W2[65,0] = 0.0
W2[66,0] = 0.0
W2[67,0] = 0.0
W2[68,0] = 0.0
W2[69,0] = 0.0
W2[70,0] = 0.0
W2[71,0] = 0.0
b2[0] = 0.0
W3 row 0  -1.0 0.0 1.0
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