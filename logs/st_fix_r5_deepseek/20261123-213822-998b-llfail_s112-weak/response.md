DIAGNOSIS: The policy is biased to action 2 (main engine) by b3[2]=+0.105 and many positive W3 rows, so it hovers at y~0.6 and never descends; angle/x control is too weak, x stays ~0.5, and it times out.

The original network defaults to firing the main engine almost constantly, which prevents descent and landing. The trace shows action 2 on 727/1000 steps, with y stuck around +0.6 and x around +0.5. I replaced the policy with a small set of saturating hidden units that implement a bang-bang controller:

- leg contact -> action 0
- angle error vs target `0.4*x + 0.2*vx` -> side engines
- vertical speed too high -> main engine, with a higher threshold at high altitude and a lower threshold near the ground
- all other existing output rows are zeroed to remove the old main-engine bias

This forces descent, keeps the lander upright, and steers it toward the pad.

EDITS:
W1[6,0] = 40.0
W1[7,0] = 40.0
b1[0] = -20.0
W1[4,1] = 40.0
W1[0,1] = -16.0
W1[2,1] = -8.0
b1[1] = -2.0
W1[4,2] = -40.0
W1[0,2] = 16.0
W1[2,2] = 8.0
b1[2] = -2.0
W1[3,3] = -40.0
b1[3] = -3.2
W1[3,4] = -40.0
b1[4] = -12.0
W1[1,5] = 40.0
b1[5] = -1.0
W2[0,0] = 100.0
W2[1,1] = 100.0
W2[2,2] = 100.0
W2[4,4] = 100.0
W2[3,5] = 100.0
W2[5,5] = -100.0
b2[0] = 0.0
b2[1] = 0.0
b2[2] = 0.0
b2[4] = 0.0
b2[5] = -100.0
W3 row 0 50.0 0.0 0.0 0.0
W3 row 1 0.0 0.0 0.0 30.0
W3 row 2 0.0 30.0 0.0 0.0
W3 row 3 0.0 0.0 0.0 0.0
W3 row 4 0.0 0.0 40.0 0.0
W3 row 5 0.0 0.0 20.0 0.0
W3 row 6 0.0 0.0 0.0 0.0
W3 row 7 0.0 0.0 0.0 0.0
W3 row 8 0.0 0.0 0.0 0.0
W3 row 9 0.0 0.0 0.0 0.0
W3 row 10 0.0 0.0 0.0 0.0
W3 row 11 0.0 0.0 0.0 0.0
W3 row 12 0.0 0.0 0.0 0.0
W3 row 13 0.0 0.0 0.0 0.0
W3 row 14 0.0 0.0 0.0 0.0
W3 row 15 0.0 0.0 0.0 0.0
W3 row 16 0.0 0.0 0.0 0.0
W3 row 17 0.0 0.0 0.0 0.0
W3 row 18 0.0 0.0 0.0 0.0
W3 row 19 0.0 0.0 0.0 0.0
W3 row 20 0.0 0.0 0.0 0.0
W3 row 21 0.0 0.0 0.0 0.0
W3 row 22 0.0 0.0 0.0 0.0
W3 row 23 0.0 0.0 0.0 0.0
W3 row 24 0.0 0.0 0.0 0.0
W3 row 25 0.0 0.0 0.0 0.0
W3 row 26 0.0 0.0 0.0 0.0
W3 row 27 0.0 0.0 0.0 0.0
W3 row 28 0.0 0.0 0.0 0.0
W3 row 29 0.0 0.0 0.0 0.0
W3 row 30 0.0 0.0 0.0 0.0
W3 row 31 0.0 0.0 0.0 0.0
W3 row 32 0.0 0.0 0.0 0.0
W3 row 33 0.0 0.0 0.0 0.0
W3 row 34 0.0 0.0 0.0 0.0
W3 row 35 0.0 0.0 0.0 0.0
W3 row 36 0.0 0.0 0.0 0.0
W3 row 37 0.0 0.0 0.0 0.0
W3 row 38 0.0 0.0 0.0 0.0
W3 row 39 0.0 0.0 0.0 0.0
W3 row 40 0.0 0.0 0.0 0.0
W3 row 41 0.0 0.0 0.0 0.0
W3 row 42 0.0 0.0 0.0 0.0
W3 row 43 0.0 0.0 0.0 0.0
W3 row 44 0.0 0.0 0.0 0.0
W3 row 45 0.0 0.0 0.0 0.0
W3 row 46 0.0 0.0 0.0 0.0
W3 row 47 0.0 0.0 0.0 0.0
W3 row 48 0.0 0.0 0.0 0.0
W3 row 49 0.0 0.0 0.0 0.0
W3 row 50 0.0 0.0 0.0 0.0
W3 row 51 0.0 0.0 0.0 0.0
W3 row 52 0.0 0.0 0.0 0.0
W3 row 53 0.0 0.0 0.0 0.0
W3 row 54 0.0 0.0 0.0 0.0
W3 row 55 0.0 0.0 0.0 0.0
W3 row 56 0.0 0.0 0.0 0.0
W3 row 57 0.0 0.0 0.0 0.0
W3 row 58 0.0 0.0 0.0 0.0
W3 row 59 0.0 0.0 0.0 0.0
W3 row 60 0.0 0.0 0.0 0.0
W3 row 61 0.0 0.0 0.0 0.0
W3 row 62 0.0 0.0 0.0 0.0
W3 row 63 0.0 0.0 0.0 0.0
b3 0.0 0.0 0.0 0.0
END_EDITS