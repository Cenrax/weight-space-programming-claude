DIAGNOSIS: Policy never descends - y drifts from 1.40 to 1.44 over 1000 steps (never approaches 0), because the learned weights produce a degenerate hovering behavior; it just thrashes side engines and never commits to a controlled descent, so it always times out.

**Why it fails:** Looking at the trace, y never trends toward 0 - it actually slowly *increases* (1.399→1.437) while x wanders (0→0.57→0.22). The network fires action 2 (main engine) 581/1000 steps essentially independent of height/vertical velocity (e.g. at t=40, y=1.147 vy=-0.073 it fires main engine hard, and at t=480 y=1.314 vy=0.011 it also fires main). There is no coherent height-dependent or velocity-dependent control signal in the weights - W1/W2/W3 were seemingly optimized for a shaping reward proxy and got stuck producing a "hover forever" policy. Since the episode always ends in truncation (never reaches the ground), it can never get the landing success condition, hence reliably bad scores.

**Fix:** I overwrote the weights to implement a classical PD-style landing heuristic (same family as the documented Box2D heuristic controller) using a handful of hidden units, zeroing out everything else so the pretrained noise doesn't leak through:

- Hidden1 units 0-5 extract: (0) clipped horizontal angle target `tanh(1.25x+2.5vx)` ≈ clip(0.5x+vx,-0.4,0.4)/0.4, (1) angle, (2) angular velocity, (3) vy, (4) y, (5) leg-contact indicator.
- Hidden2 unit0 = angle_todo = 0.2·h0 − 0.5·h1 − 1.0·h2 (drives lander to tilt to reduce x, vx, and damp angular velocity).
- Hidden2 unit1 = hover_todo = −0.5·h4 − 0.5·h3 (a proportional descent law: desired vy ≈ −y, i.e. free-fall when high, brake near ground).
- Hidden2 unit2 = leg-contact gate.
- Output logits implement, via argmax, exactly "fire main if hover_todo>|angle_todo| and hover_todo>0.05; else fire left/right if angle_todo ≷ ±0.05; else do nothing", with the leg-contact gate strongly biasing toward "do nothing" once legs touch so the body can fall asleep (triggering the landing-success condition) instead of jittering forever.

All other weights feeding these units are zeroed so the old (dysfunctional) sub-network cannot contaminate the new control law.

EDITS:
W1 row 0  1.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0 1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 10.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 10.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 -5.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0.2
W2[0,1] = 0
W2[0,2] = 0
W2[1,0] = -0.5
W2[1,1] = 0
W2[1,2] = 0
W2[2,0] = -1.0
W2[2,1] = 0
W2[2,2] = 0
W2[3,0] = 0
W2[3,1] = -0.5
W2[3,2] = 0
W2[4,0] = 0
W2[4,1] = -0.5
W2[4,2] = 0
W2[5,0] = 0
W2[5,1] = 0
W2[5,2] = 3.0
b2[0] = 0
b2[1] = 0
b2[2] = 0
W3 row 0  0 10 0 -10
W3 row 1  0 0 10 0
W3 row 2  2.5 -2.5 -2.5 -2.5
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
b3  2.5 -3.0 -3.0 -3.0
END_EDITS