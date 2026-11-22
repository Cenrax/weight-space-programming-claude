DIAGNOSIS: The policy never commits to touching down. It fires the main engine on 73% of steps and holds vy near zero (≈−0.03) from y≈0.9 down to y≈0.12. Its x correction is also slow (it drifts to x=0.6 first). It hovers until the 1000-step limit and is truncated with legs never touching.

**Why it fails (evidence from the trace)**
- **Slow sideways correction.** After the initial push (vx=+0.58), it takes about 100 steps to stop drifting. By then it is at x≈0.6. It needs another ~600 steps to creep back to x≈0.1.
- **It hovers instead of descending.**
  - From t≈60 onward, vy stays between −0.01 and −0.09, and is often slightly positive late in the episode (t=930–980).
  - The main engine (action 2) wins 728 of 1000 times. In this deployment, hovering needs about 71% main-engine duty: thrust ≈14 m/s² against gravity 10.
  - The altitude-rate loop has therefore settled into a near-hover equilibrium about 0.8 m above touchdown. It descends at roughly 0.0015 y-units per step and never reaches y≈0.
- **Which weights.** The main-engine logit has the largest output bias (b3[2]=+0.088). It is driven by several hidden-layer-2 units with strong positive W3 column-2 weights (rows 3, 11, 15, 16, 26, 30, 45). Those units are fed by tangled vy/y features from layer 1 (e.g. W1 row 3 into units 15, 16, 38, 44). Together these produce a "stop descending" bias rather than a descent profile that ends in touchdown. The many 1↔3 flips near the ground (t=730–999) show the side engines dithering on noise. Nothing in the network commits to landing.

**The fix: replace the policy with an exact, tuned heuristic controller**
I rewire 6 layer-1 units, 3 layer-2 units, and the whole output layer. Every other contribution is zeroed.

Layer 1 (each unit kept nearly linear where needed):
- u0 = tanh(1.25x + 2.5vx). The angle target is 0.4·u0, i.e. a soft clip of 0.5x+vx to ±0.4.
- u1 = tanh(−0.25θ − 0.5ω), so 2·u1 ≈ −0.5θ − ω.
- u2 = tanh(−0.1y − 0.25vy), so 2·u2 ≈ −0.2y − 0.5vy.
- u3 = tanh(8x − 1) and u4 = tanh(−8x − 1). Their sum is a bowl that gives |x| ≈ 0.2235·(u3+u4+1.523).
- u5 = tanh(2·(legL+legR)), which signals leg contact.

Layer 2, using an odd monotone squash with the same s=3 for both quantities, so every comparison is preserved exactly:
- hA = tanh(3A), where A = 0.2·u0 + 2·u1 is the heuristic angle_todo.
- hH = tanh(3H), where H = 0.2·(hover_targ − y) − 0.5vy and hover_targ ≈ 1.7|x|.
- hL = tanh(4·u5).

Output logits:
- l0 = tanh(0.12) + 2·hL
- l1 = hA
- l2 = hH
- l3 = −hA

Taking the argmax reproduces the rule: fire main if H > |A| and H > 0.04; otherwise fire the side engine opposite the sign of A. On leg contact, do nothing, so the lander can come to rest and fall asleep.

**Tuning for the 20% weaker engine**
- **Descent profile.** The vertical gain is lowered to target vy ≈ −0.08 − 0.4(y − hover_targ). This needs only about 2 m/s² of braking (about 4 m/s² is available), so touchdown is at about 0.6 m/s.
- **Hover until centred.** The steeper hover target (≈1.7|x|, saturating near y≈0.38) keeps the lander airborne until |x| ≲ 0.12. It therefore only touches down well inside the pad.

EDITS:
W1[0,0] = 1.25
W1[1,0] = 0
W1[2,0] = 2.5
W1[3,0] = 0
W1[4,0] = 0
W1[5,0] = 0
W1[6,0] = 0
W1[7,0] = 0
b1[0] = 0
W1[0,1] = 0
W1[1,1] = 0
W1[2,1] = 0
W1[3,1] = 0
W1[4,1] = -0.25
W1[5,1] = -0.5
W1[6,1] = 0
W1[7,1] = 0
b1[1] = 0
W1[0,2] = 0
W1[1,2] = -0.1
W1[2,2] = 0
W1[3,2] = -0.25
W1[4,2] = 0
W1[5,2] = 0
W1[6,2] = 0
W1[7,2] = 0
b1[2] = 0
W1[0,3] = 8
W1[1,3] = 0
W1[2,3] = 0
W1[3,3] = 0
W1[4,3] = 0
W1[5,3] = 0
W1[6,3] = 0
W1[7,3] = 0
b1[3] = -1
W1[0,4] = -8
W1[1,4] = 0
W1[2,4] = 0
W1[3,4] = 0
W1[4,4] = 0
W1[5,4] = 0
W1[6,4] = 0
W1[7,4] = 0
b1[4] = -1
W1[0,5] = 0
W1[1,5] = 0
W1[2,5] = 0
W1[3,5] = 0
W1[4,5] = 0
W1[5,5] = 0
W1[6,5] = 2
W1[7,5] = 2
b1[5] = 0
W2[0,0] = 0.6
W2[0,1] = 0
W2[0,2] = 0
W2[1,0] = 6
W2[1,1] = 0
W2[1,2] = 0
W2[2,0] = 0
W2[2,1] = 6
W2[2,2] = 0
W2[3,0] = 0
W2[3,1] = 0.228
W2[3,2] = 0
W2[4,0] = 0
W2[4,1] = 0.228
W2[4,2] = 0
W2[5,0] = 0
W2[5,1] = 0
W2[5,2] = 4
W2[6,0] = 0
W2[6,1] = 0
W2[6,2] = 0
W2[7,0] = 0
W2[7,1] = 0
W2[7,2] = 0
W2[8,0] = 0
W2[8,1] = 0
W2[8,2] = 0
W2[9,0] = 0
W2[9,1] = 0
W2[9,2] = 0
W2[10,0] = 0
W2[10,1] = 0
W2[10,2] = 0
W2[11,0] = 0
W2[11,1] = 0
W2[11,2] = 0
W2[12,0] = 0
W2[12,1] = 0
W2[12,2] = 0
W2[13,0] = 0
W2[13,1] = 0
W2[13,2] = 0
W2[14,0] = 0
W2[14,1] = 0
W2[14,2] = 0
W2[15,0] = 0
W2[15,1] = 0
W2[15,2] = 0
W2[16,0] = 0
W2[16,1] = 0
W2[16,2] = 0
W2[17,0] = 0
W2[17,1] = 0
W2[17,2] = 0
W2[18,0] = 0
W2[18,1] = 0
W2[18,2] = 0
W2[19,0] = 0
W2[19,1] = 0
W2[19,2] = 0
W2[20,0] = 0
W2[20,1] = 0
W2[20,2] = 0
W2[21,0] = 0
W2[21,1] = 0
W2[21,2] = 0
W2[22,0] = 0
W2[22,1] = 0
W2[22,2] = 0
W2[23,0] = 0
W2[23,1] = 0
W2[23,2] = 0
W2[24,0] = 0
W2[24,1] = 0
W2[24,2] = 0
W2[25,0] = 0
W2[25,1] = 0
W2[25,2] = 0
W2[26,0] = 0
W2[26,1] = 0
W2[26,2] = 0
W2[27,0] = 0
W2[27,1] = 0
W2[27,2] = 0
W2[28,0] = 0
W2[28,1] = 0
W2[28,2] = 0
W2[29,0] = 0
W2[29,1] = 0
W2[29,2] = 0
W2[30,0] = 0
W2[30,1] = 0
W2[30,2] = 0
W2[31,0] = 0
W2[31,1] = 0
W2[31,2] = 0
W2[32,0] = 0
W2[32,1] = 0
W2[32,2] = 0
W2[33,0] = 0
W2[33,1] = 0
W2[33,2] = 0
W2[34,0] = 0
W2[34,1] = 0
W2[34,2] = 0
W2[35,0] = 0
W2[35,1] = 0
W2[35,2] = 0
W2[36,0] = 0
W2[36,1] = 0
W2[36,2] = 0
W2[37,0] = 0
W2[37,1] = 0
W2[37,2] = 0
W2[38,0] = 0
W2[38,1] = 0
W2[38,2] = 0
W2[39,0] = 0
W2[39,1] = 0
W2[39,2] = 0
W2[40,0] = 0
W2[40,1] = 0
W2[40,2] = 0
W2[41,0] = 0
W2[41,1] = 0
W2[41,2] = 0
W2[42,0] = 0
W2[42,1] = 0
W2[42,2] = 0
W2[43,0] = 0
W2[43,1] = 0
W2[43,2] = 0
W2[44,0] = 0
W2[44,1] = 0
W2[44,2] = 0
W2[45,0] = 0
W2[45,1] = 0
W2[45,2] = 0
W2[46,0] = 0
W2[46,1] = 0
W2[46,2] = 0
W2[47,0] = 0
W2[47,1] = 0
W2[47,2] = 0
W2[48,0] = 0
W2[48,1] = 0
W2[48,2] = 0
W2[49,0] = 0
W2[49,1] = 0
W2[49,2] = 0
W2[50,0] = 0
W2[50,1] = 0
W2[50,2] = 0
W2[51,0] = 0
W2[51,1] = 0
W2[51,2] = 0
W2[52,0] = 0
W2[52,1] = 0
W2[52,2] = 0
W2[53,0] = 0
W2[53,1] = 0
W2[53,2] = 0
W2[54,0] = 0
W2[54,1] = 0
W2[54,2] = 0
W2[55,0] = 0
W2[55,1] = 0
W2[55,2] = 0
W2[56,0] = 0
W2[56,1] = 0
W2[56,2] = 0
W2[57,0] = 0
W2[57,1] = 0
W2[57,2] = 0
W2[58,0] = 0
W2[58,1] = 0
W2[58,2] = 0
W2[59,0] = 0
W2[59,1] = 0
W2[59,2] = 0
W2[60,0] = 0
W2[60,1] = 0
W2[60,2] = 0
W2[61,0] = 0
W2[61,1] = 0
W2[61,2] = 0
W2[62,0] = 0
W2[62,1] = 0
W2[62,2] = 0
W2[63,0] = 0
W2[63,1] = 0
W2[63,2] = 0
b2[0] = 0
b2[1] = 0.347
b2[2] = 0
W3 row 0  0 1 0 -1
W3 row 1  0 0 1 0
W3 row 2  2 0 0 0
W3 row 3  0 0 0 0
W3 row 4  0 0 0 0
W3 row 5  0 0 0 0
W3 row 6  0 0 0 0
W3 row 7  0 0 0 0
W3 row 8  0 0 0 0
W3 row 9  0 0 0 0
W3 row 10  0 0 0 0
W3 row 11  0 0 0 0
W3 row 12  0 0 0 0
W3 row 13  0 0 0 0
W3 row 14  0 0 0 0
W3 row 15  0 0 0 0
W3 row 16  0 0 0 0
W3 row 17  0 0 0 0
W3 row 18  0 0 0 0
W3 row 19  0 0 0 0
W3 row 20  0 0 0 0
W3 row 21  0 0 0 0
W3 row 22  0 0 0 0
W3 row 23  0 0 0 0
W3 row 24  0 0 0 0
W3 row 25  0 0 0 0
W3 row 26  0 0 0 0
W3 row 27  0 0 0 0
W3 row 28  0 0 0 0
W3 row 29  0 0 0 0
W3 row 30  0 0 0 0
W3 row 31  0 0 0 0
W3 row 32  0 0 0 0
W3 row 33  0 0 0 0
W3 row 34  0 0 0 0
W3 row 35  0 0 0 0
W3 row 36  0 0 0 0
W3 row 37  0 0 0 0
W3 row 38  0 0 0 0
W3 row 39  0 0 0 0
W3 row 40  0 0 0 0
W3 row 41  0 0 0 0
W3 row 42  0 0 0 0
W3 row 43  0 0 0 0
W3 row 44  0 0 0 0
W3 row 45  0 0 0 0
W3 row 46  0 0 0 0
W3 row 47  0 0 0 0
W3 row 48  0 0 0 0
W3 row 49  0 0 0 0
W3 row 50  0 0 0 0
W3 row 51  0 0 0 0
W3 row 52  0 0 0 0
W3 row 53  0 0 0 0
W3 row 54  0 0 0 0
W3 row 55  0 0 0 0
W3 row 56  0 0 0 0
W3 row 57  0 0 0 0
W3 row 58  0 0 0 0
W3 row 59  0 0 0 0
W3 row 60  0 0 0 0
W3 row 61  0 0 0 0
W3 row 62  0 0 0 0
W3 row 63  0 0 0 0
b3 0.1194 0 0 0
END_EDITS