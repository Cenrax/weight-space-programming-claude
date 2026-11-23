DIAGNOSIS: The policy is biased to action 2 (main engine) and ignores horizontal drift; in the trace it fires main 127/158 steps while x rises from 0.006 to 0.999 and vx stays positive, so it exits/crashes at x>1.

The original network has a positive bias toward action 2 (`b3[2]=0.145`) and weak x/vx influence on orientation actions. The recorded episode shows almost no horizontal correction: x increases steadily to +0.999 while vx remains positive, and the lander leaves the pad/screen.

I edited the network to implement a direct bang-bang controller using four hidden units:
- `h1_0`/`h1_1` encode damped angle error: `angle - 2*x - 0.5*vx + 0.3*ang_vel` and its negative.
- `h1_2` encodes altitude-dependent vertical speed error: `vy + 0.1*y + 0.10`, so descent is faster high up and slower near the ground.
- `h1_3` encodes leg contact.

The second layer converts these into four action logits: do nothing, fire left, fire main, fire right. Unused second-layer outputs are zeroed at the output layer so the original random weights do not interfere.

EDITS:
W1[0,0] = -2.0
W1[1,0] = 0.0
W1[2,0] = -0.5
W1[3,0] = 0.0
W1[4,0] = 1.0
W1[5,0] = 0.3
W1[6,0] = 0.0
W1[7,0] = 0.0
W1[0,1] = 2.0
W1[1,1] = 0.0
W1[2,1] = 0.5
W1[3,1] = 0.0
W1[4,1] = -1.0
W1[5,1] = -0.3
W1[6,1] = 0.0
W1[7,1] = 0.0
W1[0,2] = 0.0
W1[1,2] = 0.1
W1[2,2] = 0.0
W1[3,2] = 1.0
W1[4,2] = 0.0
W1[5,2] = 0.0
W1[6,2] = 0.0
W1[7,2] = 0.0
W1[0,3] = 0.0
W1[1,3] = 0.0
W1[2,3] = 0.0
W1[3,3] = 0.0
W1[4,3] = 0.0
W1[5,3] = 0.0
W1[6,3] = 1.0
W1[7,3] = 1.0
b1[0] = -0.05
b1[1] = -0.05
b1[2] = 0.10
b1[3] = -0.5
W2 row 0 -10 -10 20 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1 100 0 0 -20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2 -10 -10 -20 -20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3 0 100 0 -20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2[0] = 8.24
b2[1] = -9.24
b2[2] = -10.24
b2[3] = -9.24
W3 row 0 10 0 0 0
W3 row 1 0 15 0 0
W3 row 2 0 0 10 0
W3 row 3 0 0 0 15
W3 row 4 0 0 0 0
W3 row 5 0 0 0 0
W3 row 6 0 0 0 0
W3 row 7 0 0 0 0
W3 row 8 0 0 0 0
W3 row 9 0 0 0 0
W3 row 10 0 0 0 0
W3 row 11 0 0 0 0
W3 row 12 0 0 0 0
W3 row 13 0 0 0 0
W3 row 14 0 0 0 0
W3 row 15 0 0 0 0
W3 row 16 0 0 0 0
W3 row 17 0 0 0 0
W3 row 18 0 0 0 0
W3 row 19 0 0 0 0
W3 row 20 0 0 0 0
W3 row 21 0 0 0 0
W3 row 22 0 0 0 0
W3 row 23 0 0 0 0
W3 row 24 0 0 0 0
W3 row 25 0 0 0 0
W3 row 26 0 0 0 0
W3 row 27 0 0 0 0
W3 row 28 0 0 0 0
W3 row 29 0 0 0 0
W3 row 30 0 0 0 0
W3 row 31 0 0 0 0
W3 row 32 0 0 0 0
W3 row 33 0 0 0 0
W3 row 34 0 0 0 0
W3 row 35 0 0 0 0
W3 row 36 0 0 0 0
W3 row 37 0 0 0 0
W3 row 38 0 0 0 0
W3 row 39 0 0 0 0
W3 row 40 0 0 0 0
W3 row 41 0 0 0 0
W3 row 42 0 0 0 0
W3 row 43 0 0 0 0
W3 row 44 0 0 0 0
W3 row 45 0 0 0 0
W3 row 46 0 0 0 0
W3 row 47 0 0 0 0
W3 row 48 0 0 0 0
W3 row 49 0 0 0 0
W3 row 50 0 0 0 0
W3 row 51 0 0 0 0
W3 row 52 0 0 0 0
W3 row 53 0 0 0 0
W3 row 54 0 0 0 0
W3 row 55 0 0 0 0
W3 row 56 0 0 0 0
W3 row 57 0 0 0 0
W3 row 58 0 0 0 0
W3 row 59 0 0 0 0
W3 row 60 0 0 0 0
W3 row 61 0 0 0 0
W3 row 62 0 0 0 0
W3 row 63 0 0 0 0
b3[0] = 0.0
b3[1] = 0.0
b3[2] = 0.0
b3[3] = 0.0
END_EDITS