DIAGNOSIS: The policy hovers at y≈1.0 because action 2 is over-selected (585/1000) and vertical control lacks a descent threshold; W3/b3 biases main engine, so gravity is cancelled and the 1000-step limit ends the episode.

The current trace shows the lander descends only from y=1.399 to y=0.910 over 1000 steps, with vy near zero and action 2 dominating. The network has no explicit “descend until slow enough” logic, so it fires the main engine enough to cancel gravity and never lands.

I repurposed three first-hidden units as feature detectors:
- h1[0] detects attitude error too positive.
- h1[1] detects attitude error too negative.
- h1[2] detects that vertical speed is too negative for the current altitude, or legs are in contact.

Then h2[0..2] select right-side, left-side, and main engine respectively. The final layer uses large logits so these new detectors override the existing noisy weights. The resulting greedy policy is a bang-bang controller: fix attitude first, otherwise fire main only when descending too fast, and do nothing otherwise, allowing the lander to descend and land.

EDITS:
W1[0,0] = -8.0
W1[1,0] = 0.0
W1[2,0] = -2.0
W1[3,0] = 0.0
W1[4,0] = 20.0
W1[5,0] = 4.0
W1[6,0] = -10.0
W1[7,0] = -10.0
b1[0] = -0.6
W1[0,1] = 8.0
W1[1,1] = 0.0
W1[2,1] = 2.0
W1[3,1] = 0.0
W1[4,1] = -20.0
W1[5,1] = -4.0
W1[6,1] = -10.0
W1[7,1] = -10.0
b1[1] = -0.6
W1[0,2] = 0.0
W1[1,2] = -1.0
W1[2,2] = 0.0
W1[3,2] = -20.0
W1[4,2] = 0.0
W1[5,2] = 0.0
W1[6,2] = -10.0
W1[7,2] = -10.0
b1[2] = -0.4
W2[0,0] = 30.0
W2[1,0] = 0.0
W2[2,0] = 0.0
b2[0] = -5.0
W2[0,1] = 0.0
W2[1,1] = 30.0
W2[2,1] = 0.0
b2[1] = -5.0
W2[0,2] = -20.0
W2[1,2] = -20.0
W2[2,2] = 20.0
b2[2] = -30.0
W3 row 0 0 0 0 300
W3 row 1 0 300 0 0
W3 row 2 0 0 200 0
b3 100 0 0 0
END_EDITS