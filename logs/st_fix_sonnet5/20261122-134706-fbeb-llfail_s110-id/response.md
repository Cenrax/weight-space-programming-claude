DIAGNOSIS: The net never commands a controlled descent: it fires the main engine almost constantly (584/1000 steps) regardless of altitude/attitude error, so the lander hovers around y≈1.0–1.4 for the whole episode and times out without ever touching down.

Why it fails: Looking at the trace, y never drops below ~0.94 in 1000 steps — the craft is stuck in a hover/drift loop, alternating action 2 (main) with 1/3 (side) based on whatever spurious combination of the 64 hidden units happens to dominate the logits, but there is no learned relationship that says "cut the main engine and let y→0" or "stop firing once legs touch". The weights are essentially an untrained/undertrained random-looking network (tiny, unstructured biases, no clear monotonic dependence of logits on y, vy, angle), so it never implements the basic altitude/attitude control needed to land, and it never shuts off thrust after ground contact (which would also be needed to let Box2D put the body to sleep and end the episode with +100).

Fix: I repurposed 6 of the 64 layer-1 units and 3 of the 64 layer-2 units to implement the standard, known-good Lunar-Lander control law (the one used by Gymnasium's own heuristic), and wired the output layer so that this hand-built computation completely dominates the (now silenced) rest of the network:

- h1[0..5] (via W1, b1) compute: angle_target≈0.4·tanh(1.25x+2.5vx), angle≈tanh(angle), ang_vel≈tanh(ang_vel), y≈tanh(y), vy≈tanh(vy), contact≈tanh(10·(legL+legR)-5) (≈-1 no contact, ≈+1 contact).
- h2[0..2] (via W2, b2) compute: angle_todo≈0.2·h1[0]-0.5·h1[1]-h1[2], hover_todo≈-0.5·h1[3]-0.5·h1[4], contact passthrough.
- All other h1 inputs into h2[0..2] are zeroed so these three units are noise-free.
- Output logits (W3,b3): logit(noop)=0, logit(left)=10·angle_todo-0.5-15·(contact+1), logit(main)=10·hover_todo-0.5-15·(contact+1), logit(right)=-10·angle_todo-0.5-15·(contact+1); all other hidden-layer-2 units are disconnected from the output (W3 rows 3..63 = 0), so they can't perturb the decision.

This reproduces: fire main when hover need exceeds |angle error| and is above threshold; otherwise correct tilt with left/right thrusters; do nothing once a leg touches the ground (so the craft settles and the episode ends by "falling asleep" with the +100 bonus), and drives toward x≈0 through the angle-target term 0.5x+vx.

EDITS:
W1[0,0]=1.25
W1[0,1]=0
W1[0,2]=0
W1[0,3]=0
W1[0,4]=0
W1[0,5]=0
W1[1,0]=0
W1[1,1]=0
W1[1,2]=0
W1[1,3]=1.0
W1[1,4]=0
W1[1,5]=0
W1[2,0]=2.5
W1[2,1]=0
W1[2,2]=0
W1[2,3]=0
W1[2,4]=0
W1[2,5]=0
W1[3,0]=0
W1[3,1]=0
W1[3,2]=0
W1[3,3]=0
W1[3,4]=1.0
W1[3,5]=0
W1[4,0]=0
W1[4,1]=1.0
W1[4,2]=0
W1[4,3]=0
W1[4,4]=0
W1[4,5]=0
W1[5,0]=0
W1[5,1]=0
W1[5,2]=1.0
W1[5,3]=0
W1[5,4]=0
W1[5,5]=0
W1[6,0]=0
W1[6,1]=0
W1[6,2]=0
W1[6,3]=0
W1[6,4]=0
W1[6,5]=10.0
W1[7,0]=0
W1[7,1]=0
W1[7,2]=0
W1[7,3]=0
W1[7,4]=0
W1[7,5]=10.0
b1[0]=0
b1[1]=0
b1[2]=0
b1[3]=0
b1[4]=0
b1[5]=-5.0
W2[0,0]=0.2
W2[0,1]=0
W2[0,2]=0
W2[1,0]=-0.5
W2[1,1]=0
W2[1,2]=0
W2[2,0]=-1.0
W2[2,1]=0
W2[2,2]=0
W2[3,0]=0
W2[3,1]=-0.5
W2[3,2]=0
W2[4,0]=0
W2[4,1]=-0.5
W2[4,2]=0
W2[5,0]=0
W2[5,1]=0
W2[5,2]=10.0
W2[6,0]=0
W2[6,1]=0
W2[6,2]=0
W2[7,0]=0
W2[7,1]=0
W2[7,2]=0
W2[8,0]=0
W2[8,1]=0
W2[8,2]=0
W2[9,0]=0
W2[9,1]=0
W2[9,2]=0
W2[10,0]=0
W2[10,1]=0
W2[10,2]=0
W2[11,0]=0
W2[11,1]=0
W2[11,2]=0
W2[12,0]=0
W2[12,1]=0
W2[12,2]=0
W2[13,0]=0
W2[13,1]=0
W2[13,2]=0
W2[14,0]=0
W2[14,1]=0
W2[14,2]=0
W2[15,0]=0
W2[15,1]=0
W2[15,2]=0
W2[16,0]=0
W2[16,1]=0
W2[16,2]=0
W2[17,0]=0
W2[17,1]=0
W2[17,2]=0
W2[18,0]=0
W2[18,1]=0
W2[18,2]=0
W2[19,0]=0
W2[19,1]=0
W2[19,2]=0
W2[20,0]=0
W2[20,1]=0
W2[20,2]=0
W2[21,0]=0
W2[21,1]=0
W2[21,2]=0
W2[22,0]=0
W2[22,1]=0
W2[22,2]=0
W2[23,0]=0
W2[23,1]=0
W2[23,2]=0
W2[24,0]=0
W2[24,1]=0
W2[24,2]=0
W2[25,0]=0
W2[25,1]=0
W2[25,2]=0
W2[26,0]=0
W2[26,1]=0
W2[26,2]=0
W2[27,0]=0
W2[27,1]=0
W2[27,2]=0
W2[28,0]=0
W2[28,1]=0
W2[28,2]=0
W2[29,0]=0
W2[29,1]=0
W2[29,2]=0
W2[30,0]=0
W2[30,1]=0
W2[30,2]=0
W2[31,0]=0
W2[31,1]=0
W2[31,2]=0
W2[32,0]=0
W2[32,1]=0
W2[32,2]=0
W2[33,0]=0
W2[33,1]=0
W2[33,2]=0
W2[34,0]=0
W2[34,1]=0
W2[34,2]=0
W2[35,0]=0
W2[35,1]=0
W2[35,2]=0
W2[36,0]=0
W2[36,1]=0
W2[36,2]=0
W2[37,0]=0
W2[37,1]=0
W2[37,2]=0
W2[38,0]=0
W2[38,1]=0
W2[38,2]=0
W2[39,0]=0
W2[39,1]=0
W2[39,2]=0
W2[40,0]=0
W2[40,1]=0
W2[40,2]=0
W2[41,0]=0
W2[41,1]=0
W2[41,2]=0
W2[42,0]=0
W2[42,1]=0
W2[42,2]=0
W2[43,0]=0
W2[43,1]=0
W2[43,2]=0
W2[44,0]=0
W2[44,1]=0
W2[44,2]=0
W2[45,0]=0
W2[45,1]=0
W2[45,2]=0
W2[46,0]=0
W2[46,1]=0
W2[46,2]=0
W2[47,0]=0
W2[47,1]=0
W2[47,2]=0
W2[48,0]=0
W2[48,1]=0
W2[48,2]=0
W2[49,0]=0
W2[49,1]=0
W2[49,2]=0
W2[50,0]=0
W2[50,1]=0
W2[50,2]=0
W2[51,0]=0
W2[51,1]=0
W2[51,2]=0
W2[52,0]=0
W2[52,1]=0
W2[52,2]=0
W2[53,0]=0
W2[53,1]=0
W2[53,2]=0
W2[54,0]=0
W2[54,1]=0
W2[54,2]=0
W2[55,0]=0
W2[55,1]=0
W2[55,2]=0
W2[56,0]=0
W2[56,1]=0
W2[56,2]=0
W2[57,0]=0
W2[57,1]=0
W2[57,2]=0
W2[58,0]=0
W2[58,1]=0
W2[58,2]=0
W2[59,0]=0
W2[59,1]=0
W2[59,2]=0
W2[60,0]=0
W2[60,1]=0
W2[60,2]=0
W2[61,0]=0
W2[61,1]=0
W2[61,2]=0
W2[62,0]=0
W2[62,1]=0
W2[62,2]=0
W2[63,0]=0
W2[63,1]=0
W2[63,2]=0
b2[0]=0
b2[1]=0
b2[2]=0
W3 row 0  0 10 0 -10
W3 row 1  0 0 10 0
W3 row 2  0 -15 -15 -15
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
b3 0 -15.5 -15.5 -15.5
END_EDITS