DIAGNOSIS: The policy regulates vertical speed to about zero instead of following a descent profile. The y input barely matters, so with the 20% weaker engine it hovers at y≈1, sinking about 0.0005 per step, and the episode is truncated at 1000 steps without landing.

## Why it fails

**What the trace shows.** After the first ~40 steps the lander sits at y≈1.1 and only sinks to y=0.91 by step 1000. That is about −0.0005 in observation units per step. Over the whole episode:
- vy oscillates around −0.02…+0.02.
- The main engine fires 58.5% of the time, which is roughly the duty cycle needed just to cancel gravity with a thrust-to-weight ratio of about 1.4.
- Side engines fire on the remaining ~41% of steps, chasing angle and vx noise.
- The legs never touch, and the episode ends by truncation with return −67.7.

**What the weights show.**
- The main-engine decision is driven by the vy input. W1 row 3 has the largest weights in the first layer (e.g. unit 62: 0.902, unit 40: 0.729, unit 30: 0.655, unit 47: 0.606, unit 15: 0.562).
- The height input (W1 row 1) only has weights of |w| ≤ 0.39 spread across units.
- The main logit also has the largest bias (b3[2] = +0.101).
- So the net behaves as a "keep vy ≈ 0" regulator with no meaningful "lower altitude means descend at a controlled rate" term. Presumably in the standard environment this balance happened to produce a slow descent. With the weaker engine it settles into a near-hover that never reaches the ground within 1000 steps.

## The fix: a hand-built controller in the network

I replace the network with an exact implementation of the Gymnasium heuristic lander, retuned for the weaker engine.

**Retuning.** The heuristic's height gain is halved: hover_todo = 0.25·(hover_targ − y) − 0.5·vy instead of 0.5·(…).
- This makes the target descent speed v ≈ −0.56·h − 0.75 m/s.
- The worst-case deceleration that profile demands (about 3 m/s² when it is first intercepted at h≈8.5 m, v≈5.6 m/s) is below the available ~4 m/s² net (thrust ≈14 m/s² minus gravity 10 m/s²).
- Expected touchdown speed is about 0.75 m/s, and descent takes about 4–6 s.

**Hidden layer 1** (units 0–5; all other units are zeroed so they output exactly 0):
- h0 = tanh(1.25x + 2.5vx), so angle_targ = 0.4·h0. This is the heuristic's angle target clipped to ±0.4.
- h1 = tanh(0.5·(−0.5·angle − ang_vel)), approximately half of the angle damping term.
- h2 = tanh(0.5·(−0.25y − 0.5vy)), approximately half of the vertical term.
- h3 = tanh(3x − 0.9) and h4 = tanh(−3x − 0.9). Their sum plus 1.433 approximates 2|x|, giving hover_targ ≈ 0.55|x|.
- h5 = tanh(10·(legL + legR) − 5), a leg-contact flag (≈ −1 with no contact, ≈ +1 with contact).

**Hidden layer 2** (units 0–4; the others get exactly zero input and zero bias, so they output 0). Each is a sharp comparator with gain K=40:
- h2_0 = sign(hover − angle_todo)
- h2_1 = sign(hover + angle_todo)
- h2_2 = sign(hover − 0.05)
- h2_3 = sign(angle_todo − 0.05)
- h2_4 = sign(−angle_todo − 0.05)

Leg contact adds −60 to all five, which forces "do nothing" so the lander can settle and fall asleep.

**Logits:**
- logit2 = 2·(h2_0 + h2_1 + h2_2) − 4.5. This equals +1.5 only when hover > |angle_todo| and hover > 0.05; otherwise it is ≤ −2.5.
- logit1 = h2_3 (left orientation engine).
- logit3 = h2_4 (right orientation engine).
- logit0 = 0 (do nothing).

So the priority order matches the heuristic: main engine first, then the side engine indicated by the sign of angle_todo, otherwise do nothing.

**Check on step 0 of the recorded episode.** angle_todo ≈ 0.31, so the left engine fires to tilt and brake vx. hover ≈ −0.09, so the main engine stays off. Both match the heuristic.

EDITS:
W1 row 0  1.25 0 0 3 -3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.125 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 -0.9 -0.9 -5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  -8 8 0 8 -8 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  -80 80 0 80 -80 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  80 80 80 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  2.75 2.75 2.75 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  2.75 2.75 2.75 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  -30 -30 -30 -30 -30 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  -26.059 -26.059 -28.059 -32 -32 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 0 2 0
W3 row 1  0 0 2 0
W3 row 2  0 0 2 0
W3 row 3  0 1 0 0
W3 row 4  0 0 0 1
b3  0 0 -4.5 0
END_EDITS