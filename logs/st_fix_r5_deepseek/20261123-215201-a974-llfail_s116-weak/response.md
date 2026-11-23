DIAGNOSIS: The policy over-fires the main engine (728/1000 steps), hovering instead of descending; it times out at y=+0.119. Side-engine corrections are too weak/sporadic to force a landing.

The recorded trace shows the lander descending very slowly and never reaching the pad. The main engine is on about 73% of steps, which is close to the hover duty cycle. I installed a simple bang-bang controller in the first hidden layer:

- Hidden unit 0 fires main when `vy < -0.05 - 0.05*y`, allowing a controlled descent.
- Hidden unit 1 fires left when angle is too negative, or vx/x/ang_vel require a left correction.
- Hidden unit 2 fires right symmetrically.
- Large W2/W3 weights make these new units dominate the old noisy weights.

EDITS:
W1[0,0] = 0.0
W1[1,0] = -1.0
W1[2,0] = 0.0
W1[3,0] = -20.0
W1[4,0] = 0.0
W1[5,0] = 0.0
W1[6,0] = 0.0
W1[7,0] = 0.0
b1[0] = -1.0
W1[0,1] = 10.0
W1[1,1] = 0.0
W1[2,1] = 20.0
W1[3,1] = 0.0
W1[4,1] = -20.0
W1[5,1] = -10.0
W1[6,1] = 0.0
W1[7,1] = 0.0
b1[1] = -1.0
W1[0,2] = -10.0
W1[1,2] = 0.0
W1[2,2] = -20.0
W1[3,2] = 0.0
W1[4,2] = 20.0
W1[5,2] = 10.0
W1[6,2] = 0.0
W1[7,2] = 0.0
b1[2] = -1.0
W2 row 0 200.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
W2 row 1 0.0 200.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
W2 row 2 0.0 0.0 200.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
b2[0] = 0.0
b2[1] = 0.0
b2[2] = 0.0
W3 row 0 0.0 0.0 100.0 0.0
W3 row 1 0.0 80.0 0.0 0.0
W3 row 2 0.0 0.0 0.0 80.0
b3 -10.0 -5.0 0.0 -5.0
END_EDITS