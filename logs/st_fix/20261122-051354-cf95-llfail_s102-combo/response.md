DIAGNOSIS: The policy hovers instead of landing. It fires the main engine about 58% of the time with nothing driving it down, so vy stays near 0 or positive. The lander climbs from y≈1.16 to 1.67, drifts to x≈0.7 and back to 0.39, and never touches down before the 1000-step limit.

## Why it fails

The trace shows a lander that never tries to land:
- After about step 40, vertical speed vy stays between roughly −0.01 and +0.07. Altitude creeps up from y≈1.16 to y≈1.67.
- The main engine (action 2) wins 581 of 1000 steps, including at states like t=50–100 where the lander is high and already rising. Its decisions do not depend on altitude.
- Horizontal control is weak. The lander drifts out to x≈0.74 and only slowly returns. The side engines (1 and 3) fire alternately in a noisy way around angle≈0.
- The result is a truncated episode with return −150.

Several weights contribute:
- The output bias already favours the main engine: b3[2]=+0.125 against b3[0]=−0.082.
- Many large layer-1 weights on vy are mixed in with weights on the other inputs, for example W1[3,8]=0.626, W1[3,55]=0.733 and W1[3,61]=0.732.
- Several hidden units feed the main-engine logit strongly, for example W3[48,2]=0.386, W3[5,2]=0.370 and W3[61,2]=0.370.

Together these produce what is effectively a "hold vy≈0" behaviour. Nowhere in the network does altitude y push toward descending. Neither the ground nor the pad target ever enters the decision.

## The fix: hard-code the known-good heuristic controller

I clear the network and rebuild Gymnasium's own heuristic lander inside it. That heuristic reliably lands on the pad.

```
angle_targ = clip(0.5x + vx, ±0.4)
hover_targ = 0.55|x|
angle_todo = 0.5(angle_targ − angle) − angvel
hover_todo = 0.5(hover_targ − y) − 0.5vy
```
- Fire main (action 2) if hover_todo > |angle_todo| and hover_todo > 0.05.
- Otherwise fire right (action 3) if angle_todo < −0.05, or left (action 1) if angle_todo > 0.05.
- Otherwise do nothing.
- Once a leg touches the ground, do nothing.

**Layer 1.** All weights are cleared, so unused units output tanh(0)=0. The units I use are:
- **Units 0–3** carry y, vy, angle and angvel, each multiplied by 0.1. At that scale tanh is essentially linear.
- **Unit 4** is tanh(1.25x + 2.5vx). Multiplied by 0.4, this gives a soft version of the ±0.4 clip on angle_targ.
- **Unit 5** is a leg-contact detector.
- **Units 6–13** are eight steep tanh steps at |x| = 0.1, 0.3, 0.5 and 0.7, one on each side. Their sum approximates |x|.

**Layer 2.** Four units:
- **Unit 0** = tanh(angle_todo).
- **Unit 1** = tanh(hover_todo). Its bias corrects the offset in the |x| step approximation.
- **Unit 2** = tanh(0.05), the firing threshold.
- **Unit 3** = the leg flag.

**Output.**
- logit0 = threshold + 3·leg
- logit1 = tanh(angle_todo)
- logit2 = tanh(hover_todo)
- logit3 = −tanh(angle_todo)

All three signal logits pass through the same odd, monotonic function tanh. So argmax reproduces the heuristic's comparisons exactly: hover against |angle|, against 0.05, and the sign of angle. When a leg is in contact, "do nothing" wins, which lets the lander settle and go to sleep (+100).

EDITS:
W1 row 0  0 0 0 0 1.25 0 10 -10 10 -10 10 -10 10 -10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  0 0 0 0 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 0 -1 -1 -3 -3 -5 -5 -7 -7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0
W2[0,1] = -5
W2[0,2] = 0
W2[0,3] = 0
W2[1,0] = 0
W2[1,1] = -5
W2[1,2] = 0
W2[1,3] = 0
W2[2,0] = -5
W2[2,1] = 0
W2[2,2] = 0
W2[2,3] = 0
W2[3,0] = -10
W2[3,1] = 0
W2[3,2] = 0
W2[3,3] = 0
W2[4,0] = 0.2
W2[4,1] = 0
W2[4,2] = 0
W2[4,3] = 0
W2[5,0] = 0
W2[5,1] = 0
W2[5,2] = 0
W2[5,3] = 3
W2[6,0] = 0
W2[6,1] = 0.0275
W2[6,2] = 0
W2[6,3] = 0
W2[7,0] = 0
W2[7,1] = 0.0275
W2[7,2] = 0
W2[7,3] = 0
W2[8,0] = 0
W2[8,1] = 0.0275
W2[8,2] = 0
W2[8,3] = 0
W2[9,0] = 0
W2[9,1] = 0.0275
W2[9,2] = 0
W2[9,3] = 0
W2[10,0] = 0
W2[10,1] = 0.0275
W2[10,2] = 0
W2[10,3] = 0
W2[11,0] = 0
W2[11,1] = 0.0275
W2[11,2] = 0
W2[11,3] = 0
W2[12,0] = 0
W2[12,1] = 0.0275
W2[12,2] = 0
W2[12,3] = 0
W2[13,0] = 0
W2[13,1] = 0.0275
W2[13,2] = 0
W2[13,3] = 0
b2[0] = 0
b2[1] = 0.2068
b2[2] = 0.05
b2[3] = 0
W3 row 0  0 1 0 -1
W3 row 1  0 0 1 0
W3 row 2  1 0 0 0
W3 row 3  3 0 0 0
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
W3 row 64  0 0 0 0
W3 row 65  0 0 0 0
W3 row 66  0 0 0 0
W3 row 67  0 0 0 0
W3 row 68  0 0 0 0
W3 row 69  0 0 0 0
W3 row 70  0 0 0 0
W3 row 71  0 0 0 0
b3  0 0 0 0
END_EDITS