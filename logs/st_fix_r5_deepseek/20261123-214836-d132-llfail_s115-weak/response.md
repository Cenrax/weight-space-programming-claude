DIAGNOSIS: The policy over-fires the main engine (734/1000) and never descends: y only falls from 1.40 to 0.66. It also fails to correct positive x/vx drift, so it times out.

The original network is stuck in a near-hover, firing action 2 most steps. The trace shows vertical speed staying around -0.02 to -0.04, which is far too slow to reach the pad within 1000 steps. It also lets x drift from 0.006 to about 0.09 while vx stays positive for much of the episode.

I replaced the policy with a small hand-designed controller inside the existing architecture. I repurposed four hidden units:
- unit 1: vertical thrust needed when descent is too fast, with a y-dependent threshold;
- unit 2: leg contact;
- unit 3: positive angle/position error;
- unit 4: negative angle/position error.

The output layer then chooses:
- action 0 when legs are on the ground or no control is needed;
- action 1/3 for negative/positive angle error;
- action 2 for main thrust when vertical speed is too high and orientation is not badly wrong.

This makes the lander descend, control horizontal position, and shut off after ground contact.

EDITS:
b1 -10 -1 -5 -0.5 -0.5 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10 -10
W1[0,1] = 0
W1[1,1] = -4
W1[2,1] = 0
W1[3,1] = -20
W1[4,1] = 0
W1[5,1] = 0
W1[6,1] = 0
W1[7,1] = 0
W1[0,2] = 0
W1[1,2] = 0
W1[2,2] = 0
W1[3,2] = 0
W1[4,2] = 0
W1[5,2] = 0
W1[6,2] = 10
W1[7,2] = 10
W1[0,3] = 3.0
W1[1,3] = 0
W1[2,3] = 3.0
W1[3,3] = 0
W1[4,3] = 10.0
W1[5,3] = 5.0
W1[6,3] = 0
W1[7,3] = 0
W1[0,4] = -3.0
W1[1,4] = 0
W1[2,4] = -3.0
W1[3,4] = 0
W1[4,4] = -10.0
W1[5,4] = -5.0
W1[6,4] = 0
W1[7,4] = 0
W2[1,1] = 20
W2[2,2] = 20
W2[3,3] = 20
W2[4,4] = 20
W2[1,2] = 0
W2[1,3] = 0
W2[1,4] = 0
W2[2,1] = 0
W2[2,3] = 0
W2[2,4] = 0
W2[3,1] = 0
W2[3,2] = 0
W2[3,4] = 0
W2[4,1] = 0
W2[4,2] = 0
W2[4,3] = 0
b2[1] = -2.986
b2[2] = 0.782
b2[3] = 0.658
b2[4] = 3.070
W3 row 0 0 0 0 0
W3 row 1 -6 0 8 0
W3 row 2 10 0 0 0
W3 row 3 -6 0 -12 15
W3 row 4 -6 15 -12 0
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
b3[0] = 5
b3[1] = -5
b3[2] = -5
b3[3] = -5
END_EDITS