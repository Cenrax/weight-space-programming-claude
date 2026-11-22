DIAGNOSIS: Velocity is tiny (|v|<0.07) and the W1 velocity weights are only about 0.2, so hidden units barely react to it. b3 (+0.224 toward action 2) dominates, so the policy always pushes right and never pumps energy by swinging left.

## Why it fails

MountainCar can only be solved by building momentum: push in the direction the car is already moving, so energy grows with each swing.

- **Velocity barely reaches the network.** The velocity weights in W1 row 1 are roughly ±0.1 to 0.4. Velocities in the trace are about ±0.007, so velocity shifts each hidden pre-activation by only about 0.002. That is negligible next to b1 (about ±0.1) and the position term (about 0.1 to 0.3 × 0.4).
- **The logits are effectively constant.** The hidden activations, and therefore the logits, depend almost only on position, which only moves within about [-0.47, -0.30].
- **The output layer favours "right".** The W3 rows are nearly collinear (every row is about ±[0.12, 0.04, -0.13]), and b3 adds +0.224 in favour of action 2 over action 0.
- **The result is a car stuck in a weak oscillation.** The argmax is action 2 at every step: the counts show 200 out of 200. Constant right thrust (0.001) cannot beat gravity on the slope. In the trace the car oscillates between -0.47 and -0.30 with |v| ≤ 0.0073, and the amplitude never grows. It truncates at 200 steps.

## The fix

I replace the policy with the classic energy-pumping rule: accelerate right if v > 0, otherwise accelerate left. This bang-bang controller reaches the goal in roughly 85–125 steps from every start in [-0.6, -0.4]. I haven't run it, but this is the known behaviour of this rule.

1. **Layer 1, unit 0:** set `W1[0,0]=0`, `W1[1,0]=1000`, `b1[0]=0`. This gives h1₀ = tanh(1000·v), whose sign is exactly sign(v).
2. **Layer 2, unit 0:** set `W2[0,0]=10`, zero all other inputs into column 0, and set `b2[0]=0`. This gives h2₀ = tanh(10·h1₀), whose sign is still exactly sign(v).
3. **Output layer:** set `W3 row 0 = [-1, 0, 1]`, all other W3 rows to 0, and b3 to 0. The logits become h2₀·[-1, 0, 1].
   - If v > 0, action 2 (push right).
   - If v < 0, action 0 (push left).
   - If v = 0 (episode start), the logits tie and the lowest index wins, so the car pushes left. That is fine, because gravity on the left side of the valley also pulls left there.

Because all other paths into h2₀ and into the logits are zeroed, the sign of the decision exactly follows the sign of the velocity, even for very small velocities.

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
b3  0 0 0
END_EDITS