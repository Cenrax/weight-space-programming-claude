DIAGNOSIS: The policy holds vy near 0 instead of descending. It never lands: it hovers at y≈1.15→0.83 for 1000 steps, spends fuel (578 main firings), and is truncated. Altitude barely affects the main-engine logit, so the policy has no descent goal.

## Why it fails

The trace shows a hover, not a landing.
- **Steps 0–50:** the lander brakes its fall and settles at y≈1.15 with vy≈0.
- **Steps 50–999:** it toggles main/side engines (actions 2/1/3) to keep vy within about ±0.03. The height creeps down only about 0.0003 per step. By the time limit y is still 0.83 and the legs never touch.
- **Lateral drift:** it overshoots to x≈0.65 and only slowly drifts back toward the pad. It is at x≈0.19 when truncated.
- **Score:** the shaping reward roughly cancels the fuel cost, giving −63.8.

The weights are consistent with this:
- **Altitude input is weak.** First-layer weights from y (W1 row 1, mostly |w|<0.2) are small compared with those from vy (W1 row 3, many around ±0.4–0.84). As a result, the main-engine logit (W3 column 2, b3[2]=+0.102 favouring main) responds to "am I falling?" rather than "how high am I?".
- **No descent target.** The learned controller drives vy toward 0 at any altitude. A vertical target that shrinks as y→0 is missing, so the policy never commits to a descent.
- **No touchdown logic.** There is no explicit leg-contact behaviour to go quiet and let the body fall asleep.

## The fix

I replace the network with an exact neural implementation of Gymnasium's reference heuristic lander. All other units are silenced: their W1 columns and b1 are zero, so they output 0, and their W3 rows are zero.

The heuristic, in observation units:
- angle_todo = 0.5·(clip(0.5x+vx, ±0.4) − angle) − ang_vel
- hover_todo = 0.275|x| − 0.5y − 0.5vy
- Fire main if hover_todo > |angle_todo| and hover_todo > 0.05.
- Otherwise fire right (3) if angle_todo < −0.05, or left (1) if angle_todo > 0.05.
- Otherwise do nothing.
- After leg contact, do nothing, except brake (main engine) if falling fast.

**Layer 1** (units scaled small enough that tanh is nearly linear where needed):
- **u0** = tanh(−0.25·angle − 0.5·ang_vel), which is about half of −0.5·angle − ang_vel.
- **u1** = tanh(1.25x + 2.5vx). Since 0.4·u1 is approximately 0.5x + vx, this gives the angle target with a soft ±0.4 clip.
- **u2** = tanh(−0.125y − 0.125vy), which is about a quarter of −0.5y − 0.5vy.
- **u3–u10 and u11–u18** = tanh(±10x − 10c), with c = 0.05, 0.15, …, 0.75. These are smooth steps whose sum 0.05·Σ + 0.8 approximates |x|.
- **u19** = tanh(6·legL + 6·legR − 3). This is a contact gate, ≈ −1 with no contact and ≈ +1 with contact.

**Layer 2:**
- **z0** = tanh(u0 + 0.1·u1), which is about 0.5·angle_todo.
- **z1** = tanh(2·u2 + 0.006875·Σsteps + 0.11), which is about 0.5·hover_todo.
- **z2** = tanh(3·u19), which is ≈ ±0.995 depending on contact.

**Output logits:**
- L0 = 2.55 + 2.5·z2. This is about 0.06 in flight (the deadband) and about 5.04 on contact.
- L1 = 2·z0, which is angle_todo.
- L3 = −2·z0, which is −angle_todo.
- L2 = 2·z1 + 2.45 + 2.45·z2.
  - In flight this is hover_todo + 0.012, so main fires when hover_todo exceeds 0.05.
  - On contact it is hover_todo + 4.89. Main fires only if hover_todo > 0.15, i.e. as a brake when the lander is falling fast. Side engines are never chosen on contact.

So the argmax reproduces the heuristic's decision rule. The lander tilts toward the pad, descends along a target height that shrinks toward the pad, and goes silent on touchdown so Box2D can put it to sleep.

EDITS:
W1 row 0  0 1.25 0 10 10 10 10 10 10 10 10 -10 -10 -10 -10 -10 -10 -10 -10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.125 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  0 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.125 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  -0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 6 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 6 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 -0.5 -1.5 -2.5 -3.5 -4.5 -5.5 -6.5 -7.5 -0.5 -1.5 -2.5 -3.5 -4.5 -5.5 -6.5 -7.5 -3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 1.0
W2[0,1] = 0
W2[0,2] = 0
W2[1,0] = 0.1
W2[1,1] = 0
W2[1,2] = 0
W2[2,0] = 0
W2[2,1] = 2.0
W2[2,2] = 0
W2[3,0] = 0
W2[3,1] = 0.006875
W2[3,2] = 0
W2[4,0] = 0
W2[4,1] = 0.006875
W2[4,2] = 0
W2[5,0] = 0
W2[5,1] = 0.006875
W2[5,2] = 0
W2[6,0] = 0
W2[6,1] = 0.006875
W2[6,2] = 0
W2[7,0] = 0
W2[7,1] = 0.006875
W2[7,2] = 0
W2[8,0] = 0
W2[8,1] = 0.006875
W2[8,2] = 0
W2[9,0] = 0
W2[9,1] = 0.006875
W2[9,2] = 0
W2[10,0] = 0
W2[10,1] = 0.006875
W2[10,2] = 0
W2[11,0] = 0
W2[11,1] = 0.006875
W2[11,2] = 0
W2[12,0] = 0
W2[12,1] = 0.006875
W2[12,2] = 0
W2[13,0] = 0
W2[13,1] = 0.006875
W2[13,2] = 0
W2[14,0] = 0
W2[14,1] = 0.006875
W2[14,2] = 0
W2[15,0] = 0
W2[15,1] = 0.006875
W2[15,2] = 0
W2[16,0] = 0
W2[16,1] = 0.006875
W2[16,2] = 0
W2[17,0] = 0
W2[17,1] = 0.006875
W2[17,2] = 0
W2[18,0] = 0
W2[18,1] = 0.006875
W2[18,2] = 0
W2[19,0] = 0
W2[19,1] = 0
W2[19,2] = 3.0
b2[0] = 0
b2[1] = 0.11
b2[2] = 0
W3 row 0  0 2 0 -2
W3 row 1  0 0 2 0
W3 row 2  2.5 0 2.45 0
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
b3  2.55 0 2.45 0
END_EDITS