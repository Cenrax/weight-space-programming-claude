DIAGNOSIS: The main-engine logit wins in nearly every state (114 of 119 steps are action 2). The side engines never correct the +vx drift: the lander tilted the wrong way, accelerated right while descending slowly, and left the screen at x>1.

## Why the original network fails

- **The trace shows a fixed policy, not a controller.** From t=0 to t=118 the greedy action is 2 (main engine) almost every step: 114 times, plus 5 left-engine firings. The other logits never win.
- **The main logit is held up structurally.**
  - The output bias favours it: `b3[2] = +0.120` against roughly −0.03 to −0.08 for the others.
  - Many hidden units with large positive main-engine weights are active in this regime. Examples are W3 rows 28, 46, 52 and 59, with weights 0.41, 0.40, 0.37 and 0.35.
- **There is no horizontal correction.**
  - In steps 0–40 the angle drifts negative to −0.20 while vx is positive and growing.
  - Main thrust along a negatively tilted body pushes the lander further right, so vx climbs from 0.58 to about 1.0.
  - The braking attitude (positive angle, via side engines) is never commanded in time.
- **The vertical behaviour does not land either.** Constant main thrust keeps vy at about −0.2 to −0.5, a slow sink.
- **Result:** x passes 1.0 at step 118 and the episode terminates with −100.
- **The weaker engine changes the requirements.** With MAIN_ENGINE_POWER = 10.4 the engine gives only about 14.4 m/s² against gravity of 10. A hover/descent rule must therefore start braking much earlier than the standard heuristic does.

## The fix

I rewired the network to implement the classic LunarLander heuristic, with the descent profile retuned for the weaker engine. I have not run or tested this edit.

**Layer 1: smooth, near-linear features.** Units not listed get zero weights and zero bias, so they output exactly 0.

| Unit | Formula | Approximates |
|---|---|---|
| u0 | tanh(1.25x + 2.5vx) | target angle ≈ 0.4·u0, a clipped version of 0.5x + vx |
| u1 | tanh(0.5·angle) | angle ≈ 2u1 |
| u2 | tanh(0.5·angvel) | angvel ≈ 2u2 |
| u3 | tanh(0.25·y) | y ≈ 4u3 |
| u4 | tanh(0.5·vy) | vy ≈ 2u4 |
| u5, u6 | tanh(2x + 1), tanh(2x − 1) | \|x\| ≈ 1.18 − 0.775·u5 + 0.775·u6 |
| u7 | tanh(legL + legR) | leg contact |

**Combined quantities.**
- Attitude error: A = 0.2·u0 − u1 − 2·u2, i.e. (target angle − angle)·0.5 − angvel.
- Hover error: H = 0.2(|x| − y) − 0.5·vy.
  - The y gain is reduced from 0.5 to 0.2.
  - This makes the target sink rate −(0.4y + 0.1) in observation units. That profile needs only about 2 m/s² of braking, which the weaker engine can deliver with margin.
  - The heuristic's original profile would hit the ground at roughly 3 m/s with this engine.

**Layer 2: steep comparators (gain 50).** Each unit is a near step function:

| Unit | Fires when |
|---|---|
| h0 | H > 0.05 |
| h1 | H > A |
| h2 | H > −A |
| h3 | A > 0.05 |
| h4 | A < −0.05 |

Every comparator also gets −200·u7, so any leg contact turns all of them off.

**Logits.**
- Main engine: logit2 = h0 + h1 + h2 − 2. This is +1 only when H > |A| and H > 0.05; otherwise it is about −1 or lower.
- Left engine: logit1 = 0.5·h3.
- Right engine: logit3 = 0.5·h4.
- Do nothing: logit0 = 0.

**Resulting behaviour.**
- The lander fires the main engine when it is sinking too fast relative to the profile.
- Otherwise it corrects attitude, tilting toward the pad and braking horizontal speed.
- Otherwise it does nothing.
- After any leg touches, it does nothing, so the lander settles and goes to sleep (success).

EDITS:
W1 row 0  1.25 0 0 0 0 2 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 1 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0
W2[1,0] = 0
W2[2,0] = 0
W2[3,0] = -40
W2[4,0] = -50
W2[5,0] = -7.75
W2[6,0] = 7.75
W2[7,0] = -200
W2[0,1] = -10
W2[1,1] = 50
W2[2,1] = 100
W2[3,1] = -40
W2[4,1] = -50
W2[5,1] = -7.75
W2[6,1] = 7.75
W2[7,1] = -200
W2[0,2] = 10
W2[1,2] = -50
W2[2,2] = -100
W2[3,2] = -40
W2[4,2] = -50
W2[5,2] = -7.75
W2[6,2] = 7.75
W2[7,2] = -200
W2[0,3] = 10
W2[1,3] = -50
W2[2,3] = -100
W2[3,3] = 0
W2[4,3] = 0
W2[5,3] = 0
W2[6,3] = 0
W2[7,3] = -200
W2[0,4] = -10
W2[1,4] = 50
W2[2,4] = 100
W2[3,4] = 0
W2[4,4] = 0
W2[5,4] = 0
W2[6,4] = 0
W2[7,4] = -200
b2[0] = 9.3
b2[1] = 11.8
b2[2] = 11.8
b2[3] = -2.5
b2[4] = -2.5
W3 row 0  0 0 1 0
W3 row 1  0 0 1 0
W3 row 2  0 0 1 0
W3 row 3  0 0.5 0 0
W3 row 4  0 0 0 0.5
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
b3  0 0 -2 0
END_EDITS