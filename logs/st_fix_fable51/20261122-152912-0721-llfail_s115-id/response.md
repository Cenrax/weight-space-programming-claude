DIAGNOSIS: The net is a pure hover controller: main engine (b3[2]=+0.104, W3 col 2 dominant, vy the strongest input) fires whenever vy<0, "do nothing" is almost never argmax (5/1000). vy is pinned near 0, y only drifts 1.14→0.75 in 1000 steps, legs never touch, so it times out.

## Why it fails

- **Output layer is biased to the main engine.** `b3 = [-0.051, -0.047, +0.104, -0.021]`: action 2 starts with the largest bias, and W3 column 2 contains most of the large-magnitude weights (e.g. rows 0, 2, 4, 8, 20, 21, 44: ≈ +0.2; rows 7, 13, 17, 35, 39, 57: ≈ −0.2), while column 0 ("do nothing") is tiny everywhere (|W3[:,0]| ≤ 0.144, bias −0.051). So action 0 is essentially never the argmax (5 of 1000 steps).
- **The first layer mostly reads vertical velocity.** The biggest W1 entries are in row 3 (vy): 0.632 (unit 10), 0.637 (unit 46), −0.778 (unit 53), −0.546 (unit 7), −0.510 (unit 25), row 4 (angle) and row 5 (ang-vel); row 1 (y) is weak. The network has effectively learned "fire main when vy < 0, use side engines to keep angle ≈ 0", with almost no dependence on altitude.
- **Trace:** from t≈40 on, vy stays in [−0.06, +0.04] while y creeps from 1.14 to 0.75 over ~960 steps; angle is held near 0 by alternating actions 1/3 (213/203 uses), and x wanders to 0.65 and slowly back. Legs never touch; the episode is truncated at 1000 steps with −52.5 (fuel costs and tiny shaping). This is the classic local optimum: hovering avoids the −100 crash but never collects the +100 landing.

## The fix: rebuild the net as the LunarLander heuristic controller

I repurpose 7 first-layer units and 4 second-layer units to implement the standard Gymnasium `heuristic()` (angle_targ = clip(0.5x+vx, ±0.4), hover_targ = 0.55|x|, angle_todo = 0.5(angle_targ−angle)−ang_vel, hover_todo = 0.5(hover_targ−y)−0.5vy, legs-contact override, then: main if hover_todo > |angle_todo| and > 0.05, else side engines if |angle_todo| > 0.05, else nothing). All other hidden units are zeroed (W1 columns and b1 set to 0, so h1 = 0 for them; W2 columns/b2 set to 0 so h2 = 0 for the unused second-layer units; their W3 rows are then irrelevant).

Layer 1 (all weights/biases scaled so the tanh units stay near-linear, |arg| ≲ 0.5):
- h1[0] = tanh(1.25x + 2.5vx): soft clip, 0.4·h1[0] ≈ angle_targ.
- h1[1] = tanh(−0.25·angle − 0.5·ang_vel) ≈ 0.5·(−0.5·angle − ang_vel).
- h1[2] = tanh(0.25·vy), h1[3] = tanh(0.25·y).
- h1[4] = tanh(6x − 0.9), h1[5] = tanh(6x + 0.9): |x| ≈ 0.45 + 0.314(h1[4] − h1[5]) (0 at x=0, ~linear to 0.3, saturates ≈0.45).
- h1[6] = tanh(10·legL + 10·legR − 5): −1 with no contact, +1 with contact (gate).

Layer 2 (gating trick: tanh(q + 12·contact) − tanh(12·contact) = tanh(q) when free, exactly 0 when in contact):
- h2[0] = tanh(0.1·h1[0] + h1[1] + 6·h1[6] + 6) ≈ 0.5·angle_todo (free) / ≈1 (contact).
- h2[1] = tanh(6·h1[6] + 6) = 0 (free) / ≈1 (contact).
- h2[2] = tanh(0.062 + 0.0432·h1[4] − 0.0432·h1[5] − h1[3] + 6·h1[6] + 6) ≈ 0.25·(0.55|x| − y) (free) / ≈1 (contact).
- h2[3] = tanh(h1[2]) ≈ 0.25·vy (never gated).

Output (K = 10):
- logit0 = 0
- logit1 = 20(h2[0] − h2[1]) − 0.5 ≈ 10(angle_todo − 0.05)
- logit3 = −20(h2[0] − h2[1]) − 0.5 ≈ 10(−angle_todo − 0.05)
- logit2 = 20(h2[2] − h2[1]) − 20·h2[3] − 0.5 ≈ 10(hover_todo − 0.05)

The argmax over these four reproduces the heuristic's decision rule exactly: main engine iff hover_todo > |angle_todo| and hover_todo > 0.05; otherwise the side engine matching sign(angle_todo) if |angle_todo| > 0.05; otherwise nothing. With a leg in contact, logits 1 and 3 collapse to −0.5 (never chosen, so the lander is not kept awake by side thrusters) and the main engine only fires if vy < −0.1, which lets the lander settle and go to sleep (+100). Checked by hand on the trace's first state (x=0.006, y=1.40, vx=0.58, vy=−0.53, angle≈0, ω=−0.13): logits ≈ (0, 2.6, −4.4, −3.6) → action 1, matching the heuristic (angle_todo ≈ 0.33, hover_todo ≈ −0.44); at y=0.5, vy=−0.7, x=0 → logit2 ≈ +0.46 (main fires, as the heuristic does); on the ground with vy=0 → all non-zero logits are −0.5 → action 0 → body sleeps.

EDITS:
W1 row 0  1.25 0 0 0 6 6 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 -0.9 0.9 -5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 0 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 0 0.0432 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0 -0.0432 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6  6 6 6 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  6 6 6.062 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 20 0 -20
W3 row 1  0 -20 -20 20
W3 row 2  0 0 20 0
W3 row 3  0 0 -20 0
b3  0 -0.5 -0.5 -0.5
END_EDITS