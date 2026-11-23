DIAGNOSIS: The policy fires the main engine almost continuously, so it hovers and descends too slowly; y stays around 0.95-0.73 and it times out before landing.

The recorded trace shows action 2 was chosen 729/1000 steps, with y only falling from 1.399 to 0.730. The network has effectively learned a near-hover policy, not a landing policy. I replaced the first three hidden units with explicit detectors: one for “falling too fast for current altitude” (main engine), and two for lateral/attitude error (left/right orientation engines). The final layer maps these detectors to actions, with main-engine priority and engine cutoff when a leg touches.

EDITS:
W1[0,0] = 0.0
W1[1,0] = -4.0
W1[2,0] = 0.0
W1[3,0] = -20.0
W1[4,0] = 0.0
W1[5,0] = 0.0
W1[6,0] = -30.0
W1[7,0] = -30.0
b1[0] = -2.0
W1[0,1] = 10.0
W1[1,1] = 0.0
W1[2,1] = 6.0
W1[3,1] = 0.0
W1[4,1] = 20.0
W1[5,1] = 10.0
W1[6,1] = -30.0
W1[7,1] = -30.0
b1[1] = -1.0
W1[0,2] = -10.0
W1[1,2] = 0.0
W1[2,2] = -6.0
W1[3,2] = 0.0
W1[4,2] = -20.0
W1[5,2] = -10.0
W1[6,2] = -30.0
W1[7,2] = -30.0
b1[2] = -1.0
W2[0,0] = 200.0
W2[1,1] = 200.0
W2[2,2] = 200.0
b2[0] = 0.0
b2[1] = 0.0
b2[2] = 0.0
W3 row 0 0.0 0.0 20.0 0.0
W3 row 1 0.0 10.0 0.0 0.0
W3 row 2 0.0 0.0 0.0 10.0
b3 0.0 -5.0 -5.0 -5.0
END_EDITS