DIAGNOSIS: The policy fires main whenever it sinks slightly (724/1000 steps), so it hovers at y≈0.47–0.5 with vy≈0 and never lands. It also drifts out to x≈0.79 first. The weaker engine makes this worse: a hover now needs about 71% main duty.

## Why it fails

**What the trace shows.** After about step 150 the lander does not descend. It sits at vy ≈ 0 ± 0.05 while y creeps from 0.9 down to 0.47 over 850 steps, and the episode is truncated.

The cause is the output layer. The main-engine logit wins whenever vy dips even slightly negative, and the side engines chatter in between.

**Weights that look responsible.** I couldn't run the network, so this is inferred from the weights, not traced through them:
- **Output biases.** b3[2] = +0.102 versus b3[0] = −0.095 gives main a head start of about 0.2 over "do nothing".
- **vy input.** W1 row 3 (vy) has large weights (±0.3 to 0.75) into many hidden units. These feed W3 column 2 (e.g. h2 units 32, 34, 47, 63 with +0.23 to +0.29).
- **Net effect.** Any small downward speed flips the argmax to action 2.

**Why the weaker engine matters.** I estimate the lander mass at about 4.96 kg.
- The main impulse is about 1.39 N·s per step, which is 14 m/s² of thrust against 10 m/s² of gravity. Holding altitude therefore needs about 71% main duty, which is exactly the 72% seen in the trace.
- The policy's "brake if sinking" reflex, tuned for a 17.5 m/s² engine, now becomes a stable hover.

**Horizontal drift.** Horizontal correction is weak: the tilt goes the wrong way early (angle −0.1 while vx = +0.6), so it drifts to x = 0.79 before slowly coming back.

## The fix: a hand-built controller

I replaced the network with an exact implementation of the Gymnasium heuristic lander. I made its descent slower to suit the weaker engine.

**Layer 1 (only units 0–7 are used; all other units get zero weights and bias, so they output 0):**

| Unit | Formula | Meaning |
|---|---|---|
| u0 | tanh(1.25x + 2.5vx) | soft clip, so angle_target ≈ 0.4·u0 (clipped to ±0.4) |
| u1 | tanh(0.2·angle) | near-linear copy of angle |
| u2 | tanh(0.2·ang_vel) | near-linear copy of angular velocity |
| u3 | tanh(0.1·y) | near-linear copy of y |
| u4 | tanh(0.2·vy) | near-linear copy of vy |
| u5, u6 | tanh(±5x − 1) | f = u5 + u6 + 1.523 is a soft \|x\| |
| u7 | tanh(legL + legR) | leg contact |

The hover target is ht = 0.4·f, which rises with \|x\|.

**Layer 2 (only units 0–2 are used; b2 is zero elsewhere, so the rest output 0):**
- **h0 = tanh(A)**, where A = (angle_target − angle)·0.5 − ang_vel.
- **h1 = tanh(H)**, where H = 0.625·(−0.4·(y − ht) − vy).
  - Main fires when vy < −0.4(y − ht) − 0.08.
  - This descent profile only needs about 2 m/s² of braking, which fits the 4 m/s² margin the weaker engine has.
  - It touches down at about 0.6 m/s.
- **h2 = tanh(2·u7)**, the leg-contact signal.

**Output logits:**

| Logit | Value |
|---|---|
| L0 (nothing) | 0.05 + 0.5·h2 |
| L1 (left engine) | tanh(A) |
| L2 (main) | tanh(H) |
| L3 (right engine) | −tanh(A) |

**Why the argmax reproduces the heuristic.** tanh is monotone, so comparing these logits gives the same decisions as the heuristic:
- Main fires if H > max(\|A\|, 0.05).
- Otherwise left/right fires if A > 0.05 or A < −0.05.
- Otherwise do nothing.

**After touchdown.** The leg bonus makes "do nothing" win, so the lander settles and goes to sleep.

**Staying high when off the pad.** The hover target makes the lander hold altitude while \|x\| is large. It only lets itself land once roughly within the pad.

EDITS:
W1 row 0  1.25 0 0 0 0 5 -5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 -1 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  -2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  -5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 -2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 -3.125 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6  0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 7  0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0.1523 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 1 0 -1
W3 row 1  0 0 1 0
W3 row 2  0.5 0 0 0
b3  0.05 0 0 0
END_EDITS