DIAGNOSIS: The net acts as a vy≈0 hover regulator, not a lander. It fires main ~72% of steps (725/1000) to hold vy≈0 at y≈0.65–0.9. Its weak x-correction lets it drift to x≈0.4–0.67, off the pad, so it never touches down and times out.

## Why the current network fails

**What the trace shows.** The policy never tries to land.
- It brakes the initial fall almost immediately. From about t=60 onward, vy stays in roughly [-0.05, +0.02].
- Height then creeps down only about 0.003 per 10 steps, from y=0.97 to y=0.65 over 900 steps.
- Main is fired 725 times out of 1000. That is about what is needed just to hold altitude with the 20%-weaker engine (needed share ≈ g / thrust-acceleration ≈ 10/14 ≈ 0.7).
- So the decision to fire main is driven by "vy slightly negative". Examples: t=480 (vy=+0.002) and t=790 (vy=+0.005) still fire main.
- The main-engine logit is pushed by hidden units that read vy strongly. W1 row 3 has large weights such as -0.605, 0.638, -0.722 and -0.756, and these feed units with big W3 column-2 weights (rows 25, 27, 29, 31, 41). Nothing in the network trades that against altitude to produce a descent profile.

**Horizontal error.** The initial drift (vx=+0.58) carries the lander to x≈0.67. It never brings it back below |x|≤0.2. It sits at x≈0.42–0.53 with angle≈0, hovering until truncation.

## The fix: replace the policy with an exact hand-built controller

I rebuild the network as a version of the classic heuristic lander, made more conservative vertically for the weaker engine. The controller is:

- **Angle error:** A = 0.5·(0.4·clip((0.5x+vx)/0.4) − angle) − angvel.
- **Hover error:** H = 0.5·(0.55|x| − y) − 1.0·vy.
  - The vy gain is doubled from 0.5 to 1.0. The target descent speed is then −0.56·height (m/s), so the braking it needs is at most about 3 m/s². That stays within the roughly 4 m/s² net upward acceleration the weakened engine can supply.
- **Action rule:** argmax over the four logits (0.05-equivalent threshold, A, H, −A).
  - Fire main (2) if H > |A| and H exceeds the threshold.
  - Otherwise fire left (1) if A is above the threshold, or right (3) if −A is above it.
  - Otherwise do nothing (0).
  - Because tanh is monotone, applying tanh(5·A) and tanh(5·H) does not change the outcome of any of these comparisons. The threshold becomes tanh(0.25)=0.2449.
- **Leg contact:** a leg-contact unit adds about +10 to logit 0, so the engines cut out on touchdown and the body can fall asleep (which ends the episode as a landing).

**Layer 1** (units 0–7, all other inputs to them zeroed):
- u0 = tanh(1.25x + 2.5vx), giving the clipped angle target.
- u1 = tanh(0.5·angle) and u2 = tanh(0.5·angvel).
- u3 and u4 = tanh(1 ± 3.33x). The sum u3 + u4 is an even function of x, which approximates |x|.
- u5 = tanh(0.3y) and u6 = tanh(0.3vy).
- u7 is the leg-contact detector.

**Layer 2** (only the three used columns are set; every other input to them is zeroed):
- h0 = tanh(5A).
- h1 = tanh(5H).
- h2 = legs.

**Output:** logit0 = 0.2449 plus the leg term, logit1 = h0, logit2 = h1, logit3 = −h0. All other W3 rows are zeroed.

EDITS:
W1[0,0] = 1.25
W1[1,0] = 0
W1[2,0] = 2.5
W1[3,0] = 0
W1[4,0] = 0
W1[5,0] = 0
W1[6,0] = 0
W1[7,0] = 0
W1[0,1] = 0
W1[1,1] = 0
W1[2,1] = 0
W1[3,1] = 0
W1[4,1] = 0.5
W1[5,1] = 0
W1[6,1] = 0
W1[7,1] = 0
W1[0,2] = 0
W1[1,2] = 0
W1[2,2] = 0
W1[3,2] = 0
W1[4,2] = 0
W1[5,2] = 0.5
W1[6,2] = 0
W1[7,2] = 0
W1[0,3] = 3.3333
W1[1,3] = 0
W1[2,3] = 0
W1[3,3] = 0
W1[4,3] = 0
W1[5,3] = 0
W1[6,3] = 0
W1[7,3] = 0
W1[0,4] = -3.3333
W1[1,4] = 0
W1[2,4] = 0
W1[3,4] = 0
W1[4,4] = 0
W1[5,4] = 0
W1[6,4] = 0
W1[7,4] = 0
W1[0,5] = 0
W1[1,5] = 0.3
W1[2,5] = 0
W1[3,5] = 0
W1[4,5] = 0
W1[5,5] = 0
W1[6,5] = 0
W1[7,5] = 0
W1[0,6] = 0
W1[1,6] = 0
W1[2,6] = 0
W1[3,6] = 0.3
W1[4,6] = 0
W1[5,6] = 0
W1[6,6] = 0
W1[7,6] = 0
W1[0,7] = 0
W1[1,7] = 0
W1[2,7] = 0
W1[3,7] = 0
W1[4,7] = 0
W1[5,7] = 0
W1[6,7] = 3.0
W1[7,7] = 3.0
b1[0] = 0
b1[1] = 0
b1[2] = 0
b1[3] = 1.0
b1[4] = 1.0
b1[5] = 0
b1[6] = 0
b1[7] = -1.5
W2[0,0] = 1.0
W2[1,0] = -5.0
W2[2,0] = -10.0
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
W2[0,1] = 0
W2[1,1] = 0
W2[2,1] = 0
W2[3,1] = -0.6875
W2[4,1] = -0.6875
W2[5,1] = -8.3333
W2[6,1] = -16.6667
W2[7,1] = 0
W2[8,1] = 0
W2[9,1] = 0
W2[10,1] = 0
W2[11,1] = 0
W2[12,1] = 0
W2[13,1] = 0
W2[14,1] = 0
W2[15,1] = 0
W2[16,1] = 0
W2[17,1] = 0
W2[18,1] = 0
W2[19,1] = 0
W2[20,1] = 0
W2[21,1] = 0
W2[22,1] = 0
W2[23,1] = 0
W2[24,1] = 0
W2[25,1] = 0
W2[26,1] = 0
W2[27,1] = 0
W2[28,1] = 0
W2[29,1] = 0
W2[30,1] = 0
W2[31,1] = 0
W2[32,1] = 0
W2[33,1] = 0
W2[34,1] = 0
W2[35,1] = 0
W2[36,1] = 0
W2[37,1] = 0
W2[38,1] = 0
W2[39,1] = 0
W2[40,1] = 0
W2[41,1] = 0
W2[42,1] = 0
W2[43,1] = 0
W2[44,1] = 0
W2[45,1] = 0
W2[46,1] = 0
W2[47,1] = 0
W2[48,1] = 0
W2[49,1] = 0
W2[50,1] = 0
W2[51,1] = 0
W2[52,1] = 0
W2[53,1] = 0
W2[54,1] = 0
W2[55,1] = 0
W2[56,1] = 0
W2[57,1] = 0
W2[58,1] = 0
W2[59,1] = 0
W2[60,1] = 0
W2[61,1] = 0
W2[62,1] = 0
W2[63,1] = 0
W2[0,2] = 0
W2[1,2] = 0
W2[2,2] = 0
W2[3,2] = 0
W2[4,2] = 0
W2[5,2] = 0
W2[6,2] = 0
W2[7,2] = 5.0
W2[8,2] = 0
W2[9,2] = 0
W2[10,2] = 0
W2[11,2] = 0
W2[12,2] = 0
W2[13,2] = 0
W2[14,2] = 0
W2[15,2] = 0
W2[16,2] = 0
W2[17,2] = 0
W2[18,2] = 0
W2[19,2] = 0
W2[20,2] = 0
W2[21,2] = 0
W2[22,2] = 0
W2[23,2] = 0
W2[24,2] = 0
W2[25,2] = 0
W2[26,2] = 0
W2[27,2] = 0
W2[28,2] = 0
W2[29,2] = 0
W2[30,2] = 0
W2[31,2] = 0
W2[32,2] = 0
W2[33,2] = 0
W2[34,2] = 0
W2[35,2] = 0
W2[36,2] = 0
W2[37,2] = 0
W2[38,2] = 0
W2[39,2] = 0
W2[40,2] = 0
W2[41,2] = 0
W2[42,2] = 0
W2[43,2] = 0
W2[44,2] = 0
W2[45,2] = 0
W2[46,2] = 0
W2[47,2] = 0
W2[48,2] = 0
W2[49,2] = 0
W2[50,2] = 0
W2[51,2] = 0
W2[52,2] = 0
W2[53,2] = 0
W2[54,2] = 0
W2[55,2] = 0
W2[56,2] = 0
W2[57,2] = 0
W2[58,2] = 0
W2[59,2] = 0
W2[60,2] = 0
W2[61,2] = 0
W2[62,2] = 0
W2[63,2] = 0
b2[0] = 0
b2[1] = 1.0472
b2[2] = 0
W3 row 0  0 1 0 -1
W3 row 1  0 0 1 0
W3 row 2  5 0 0 0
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
b3 5.2437 0 0 0
END_EDITS