DIAGNOSIS: The main-engine logit (b3[2]=+0.134 plus large positive W3 column 2) wins almost every step, so the policy fires main 104/109 times. It never fires the right engine to undo the clockwise tilt and the rightward drift (vx 0.58→1.16), so it flies off the screen at x>1.

## Why the current network fails

- **Main engine almost always wins.** The output bias for main is the only positive one (b3 = −0.067, −0.053, **+0.134**, −0.039). Many hidden units also feed W3 column 2 with large positive weights (rows 0, 2, 18, 38, 51, 53, …). As a result, logit 2 wins in nearly every state the lander visits: 104 of 109 actions were 2, and action 3 was never chosen.
- **It tilts the wrong way and never corrects.** The trace starts with vx = +0.58 at x ≈ 0. The angle drifts negative, reaching −0.23 by step 40. A negative angle means a clockwise tilt, which points the main thrust rightward.
- **Nothing in the network corrects drift.** Sideways speed has almost no say in the decision. A correct controller would tilt left (positive angle) when moving right, using the right engine (action 3) to rotate. This network fires main continuously instead.
- **Result.** vx climbs from 0.58 to 1.16, x passes 1.0 at step 108, and the episode ends with −100.

## The fix: hard-code the standard heuristic lander

I rewrite the network to compute Gymnasium's heuristic controller, retuned for the weaker engine.

**What the controller computes:**
- Target angle: `angle_targ = clip(0.5x + vx, ±0.4)`, approximated as `0.4·tanh((0.5x+vx)/0.4)`.
- Angle error: `A = 0.5(angle_targ − angle) − angvel`.
- Height/speed error in flight: `H = g·0.5(0.55|x| − y) − 0.5vy`, with **g = 0.5** instead of 1.
- On leg contact: `A = 0` and `H = −0.5vy`.

**Why g = 0.5.** With the main engine 20% weaker, the net upward acceleration while firing is only about 4 m/s². At the original gain, the descent profile would demand more braking than the engine can give near the ground. Halving the gain roughly halves the descent rate, so the needed braking is about 2.8 m/s², within what the engine can deliver. Landing then takes a few hundred steps, well inside the 1000-step limit. Near the ground, the 0.05 deadband keeps touchdown at about 0.75–1 m/s.

**Decision rule.** The logits are set to:
- action 0: 0.05
- action 1 (left engine): tanh(A)
- action 2 (main engine): tanh(H)
- action 3 (right engine): −tanh(A)

tanh is monotone and odd, so argmax reproduces the heuristic exactly:
- Fire main if H > |A| and H > 0.05.
- Otherwise fire the right engine if A < −0.05, or the left engine if A > 0.05.
- Otherwise do nothing.

**Layer 1** (all unused units are zeroed, so they output exactly 0):
- Units 0–3 hold angle, angvel, y and vy in near-linear form, each as tanh(0.1·s).
- Unit 4 is tanh(1.25x + 2.5vx), which gives the clipped target angle.
- Unit 5 is a saturated leg-contact flag: tanh(10(legL+legR) − 5).
- Units 6–15 form a smooth staircase that approximates |x|: |x| ≈ 1 + 0.1·Σu.

**Layer 2:**
- Unit 0 computes tanh(A) and unit 1 computes tanh(−A). Each has −5·(u5+1) added, so on contact both drop to −1 and the side engines are disabled.
- Unit 2 computes tanh(H_flight); it is likewise gated off on contact.
- Unit 3 computes tanh(−0.5vy); it is gated off in flight.

**Output.**
- Logit 2 is unit 2 + unit 3 + 1. In flight this equals tanh(H_flight); on contact it equals tanh(−0.5vy).
- After touchdown the policy outputs "do nothing", which lets the body fall asleep and ends the episode as a landing.

EDITS:
W1 row 0  0 0 0 0 1.25 0 10 -10 10 -10 10 -10 10 -10 10 -10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  0 0 0 0 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 -5 -1 -1 -3 -3 -5 -5 -7 -7 -9 -9 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = -5
W2[0,1] = 5
W2[0,2] = 0
W2[0,3] = 0
W2[1,0] = -10
W2[1,1] = 10
W2[1,2] = 0
W2[1,3] = 0
W2[2,0] = 0
W2[2,1] = 0
W2[2,2] = -2.5
W2[2,3] = 0
W2[3,0] = 0
W2[3,1] = 0
W2[3,2] = -5
W2[3,3] = -5
W2[4,0] = 0.2
W2[4,1] = -0.2
W2[4,2] = 0
W2[4,3] = 0
W2[5,0] = -5
W2[5,1] = -5
W2[5,2] = -5
W2[5,3] = 5
W2[6,0] = 0
W2[6,1] = 0
W2[6,2] = 0.01375
W2[6,3] = 0
W2[7,0] = 0
W2[7,1] = 0
W2[7,2] = 0.01375
W2[7,3] = 0
W2[8,0] = 0
W2[8,1] = 0
W2[8,2] = 0.01375
W2[8,3] = 0
W2[9,0] = 0
W2[9,1] = 0
W2[9,2] = 0.01375
W2[9,3] = 0
W2[10,0] = 0
W2[10,1] = 0
W2[10,2] = 0.01375
W2[10,3] = 0
W2[11,0] = 0
W2[11,1] = 0
W2[11,2] = 0.01375
W2[11,3] = 0
W2[12,0] = 0
W2[12,1] = 0
W2[12,2] = 0.01375
W2[12,3] = 0
W2[13,0] = 0
W2[13,1] = 0
W2[13,2] = 0.01375
W2[13,3] = 0
W2[14,0] = 0
W2[14,1] = 0
W2[14,2] = 0.01375
W2[14,3] = 0
W2[15,0] = 0
W2[15,1] = 0
W2[15,2] = 0.01375
W2[15,3] = 0
b2[0] = -5
b2[1] = -5
b2[2] = -4.8625
b2[3] = -5
W3 row 0  0 1 0 0
W3 row 1  0 0 0 1
W3 row 2  0 0 1 0
W3 row 3  0 0 1 0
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
b3  0.05 0 1 0
END_EDITS