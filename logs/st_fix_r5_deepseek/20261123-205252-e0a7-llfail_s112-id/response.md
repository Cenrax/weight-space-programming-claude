DIAGNOSIS: The network overuses main engine (action 2) and never descends: b3[2]=0.105 is the largest output bias, and the trace shows 580 main firings with y stuck near 0.7 until the 1000-step time limit.

The failure is a hover policy, not a landing policy. The output layer has a positive bias for action 2 and no strong default “off” or side-engine signal, so the greedy policy keeps firing the main engine enough to stay aloft. I repurposed three first-hidden units as threshold detectors:

- h1[0] detects “need main”: `vy + 0.15*y + 0.03 < 0`, disabled by leg contact.
- h1[1] detects “need left”: `0.4*x + 0.4*vx - angle - 0.1*ang_vel > 0.02`, disabled by leg contact.
- h1[2] detects “need right” symmetrically.

Then h2[0..2] are saturated flags from these detectors, and W3/b3 map them to actions with main-engine priority over side engines. When no flag is active, action 0 wins.

EDITS:
W1[0,0] = 0.0
W1[1,0] = -3.0
W1[2,0] = 0.0
W1[3,0] = -20.0
W1[4,0] = 0.0
W1[5,0] = 0.0
W1[6,0] = -10.0
W1[7,0] = -10.0
b1[0] = -0.6
W1[0,1] = 4.0
W1[1,1] = 0.0
W1[2,1] = 4.0
W1[3,1] = 0.0
W1[4,1] = -10.0
W1[5,1] = -1.0
W1[6,1] = -10.0
W1[7,1] = -10.0
b1[1] = -0.2
W1[0,2] = -4.0
W1[1,2] = 0.0
W1[2,2] = -4.0
W1[3,2] = 0.0
W1[4,2] = 10.0
W1[5,2] = 1.0
W1[6,2] = -10.0
W1[7,2] = -10.0
b1[2] = -0.2
W2[0,0] = 20.0
W2[1,1] = 20.0
W2[2,2] = 20.0
b2[0] = 0.0
b2[1] = 0.0
b2[2] = 0.0
W3[0,2] = 40.0
W3[1,1] = 20.0
W3[2,3] = 20.0
b3[0] = 0.0
b3[1] = -1.0
b3[2] = -1.0
b3[3] = -1.0
END_EDITS