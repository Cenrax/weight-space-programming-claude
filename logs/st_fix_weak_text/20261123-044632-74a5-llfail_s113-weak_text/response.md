DIAGNOSIS: The net never commits to a descent. Near y≈1.1–1.4 its main-engine logit wins whenever vy is even slightly negative, so it hovers and drifts upward (y 1.13→1.44, vy≈+0.01–0.03) until the 1000-step time limit, burning fuel.

**Why it fails**

- **The trace shows hovering, not landing.** After about step 50 the lander never descends again. It holds vy ≈ 0 to +0.03 and climbs slowly from y≈1.13 to 1.44. It fires the main engine on 581 of 1000 steps and the side engines on the other 419. Doing nothing (action 0) is essentially never chosen.
- **Where this behaviour plausibly lives in the weights** (inferred from the weights and the trace; I could not run the network to confirm it):
  - b3[2] = +0.12 biases toward the main engine.
  - The vertical-velocity weights (W1 row 3) are large and of mixed sign, e.g. unit 18 at -0.80, unit 35 at +0.83, unit 47 at -0.83, unit 7 at +0.73. They feed layer-2 units with large positive W3[:,2], e.g. rows 28, 46, 52, 59. Any small sink in vy seems to tip the argmax to "main".
  - No position-dependent term drives y toward 0, so the net has learned a stable hover instead of a descent.
- **The weaker engine (10.4) makes this worse.** Hovering now needs about 72% main duty. The net's corrections are side-engine-heavy, which makes them noisy, and the remaining net deceleration is only about 4 m/s².

**The fix: hard-wire a PD landing controller**

I replace the network with a hand-built version of the Gymnasium heuristic lander, re-tuned for the weaker engine.

Layer 1 uses six units; all other units get zero weights and bias, so they output 0.

| Unit | Pre-activation | Purpose |
|---|---|---|
| h0 | tanh(1.25x + 2.5vx) | Gives the clipped angle target: 0.4·h0 ≈ clip(0.5x + vx, ±0.4) |
| h1 | tanh(3x − 0.9) | With h2, forms an even (abs-like) function of x |
| h2 | tanh(−3x − 0.9) | hover_targ ≈ 0.28·(h1 + h2 + 1.4326) ≈ 0.55·\|x\| |
| h3 | 0.25·(−0.5·angle − ang_vel) | Linear angle-damping term |
| h4 | 0.25·(−0.2y − 0.5vy) | Linear height/velocity term |
| h5 | tanh(5·(legL + legR)) | Leg-contact flag |

Layer 2 uses three units, kept near-linear:

- **v0 ≈ 0.5·angle_todo**, where angle_todo = 0.5·(angle_targ − angle) − ang_vel.
- **v1 ≈ 0.5·hover_todo**, where hover_todo = 0.2·(hover_targ − y) − 0.5·vy.
  - I lowered the position gain from 0.5 to 0.2. The descent profile then needs only about 2.2 m/s² of braking, which the weakened engine can deliver.
  - Touchdown speed is about 0.75 m/s.
- **v2 = leg-contact flag.**

The output logits reproduce the heuristic's decision rule:

- L0 = 0 (do nothing).
- L2 (main) = 10·(hover_todo − 0.05 − 0.03·legs).
- L1 (left) = 10·(angle_todo − 0.05) − 40·legs.
- L3 (right) = 10·(−angle_todo − 0.05) − 40·legs.

With these, argmax fires the main engine exactly when hover_todo > |angle_todo| and hover_todo exceeds its threshold. Otherwise it fires the side engine that corrects attitude and steers toward the pad. When nothing passes its threshold it does nothing.

On ground contact the side engines are disabled. The main engine then fires only if the lander is still sinking at more than about 1 m/s, so it can settle and go to sleep.

EDITS:
W1 row 0  1.25 3 -3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 -0.125 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0 0 -0.125 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0 -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 -0.9 -0.9 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  0 0.028 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 0.028 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0 2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0.0401 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 20 0 -20
W3 row 1  0 0 20 0
W3 row 2  0 -40 -0.31 -40
b3  0 -0.5 -0.5 -0.5
END_EDITS