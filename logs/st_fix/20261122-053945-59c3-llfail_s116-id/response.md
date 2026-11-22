DIAGNOSIS: The policy never picks action 0, because no-op's logit is never the largest. It fires main 58% of the time, which hovers: vy stays near 0 and y only creeps from 1.0 to 0.30. It never lands and times out after 1000 steps. Fix: rewrite the weights as the env's heuristic lander.

## Why it fails

- **No coasting.** Across all 1000 steps the action counts are 215, 580 and 205 for actions 1, 2 and 3. Action 0 never appears.
- **Weak no-op output.** Column 0 of W3 has only small weights (|w| ≤ 0.17) and b3[0] = −0.033. Meanwhile b3[2] = +0.088, and many W3 rows push the main logit up.
- **Learned hovering.** The argmax is always one of the engines. Firing main about 58% of the time roughly cancels gravity, so the lander hovers instead of descending.
- **Evidence in the trace:**
  - From t≈60 on, vy stays between about −0.09 and +0.01, and is mostly around −0.02 to −0.05 late in the episode.
  - y falls only from 1.07 to 0.30 in about 940 steps.
  - The legs never touch the ground, and the episode is truncated at 1000 steps with return −11.
  - Early on it also lets vx = +0.58 carry it out to x≈0.48 before correcting.

## The fix: embed the gymnasium heuristic lander exactly in the network

The heuristic computes two quantities:

- **Angle error:** A = 0.5·(clip(0.5x+vx, ±0.4) − angle) − ang_vel
- **Hover error:** H = 0.5·(0.55|x| − y) − 0.5·vy

It then picks main if H > |A| and H > 0.05; otherwise right if A < −0.05; otherwise left if A > 0.05; otherwise nothing.

This rule is exactly the argmax of four linear logits:

- logit0 = 0
- logit1 = A − 0.05
- logit2 = H − 0.05
- logit3 = −A − 0.05

**Layer 1.** All other weights are zeroed, so unused units output exactly 0.

| Unit | Computes | Purpose |
|---|---|---|
| u0 | tanh(0.1·(−0.5·angle − ang_vel)) | linear regime |
| u1 | tanh(1.25x + 2.5vx) | 0.4·u1 is a soft version of the ±0.4 clip |
| u2 | tanh(0.1·(−0.5y − 0.5vy)) | linear regime |
| u3, u4 | tanh(±2.5x − 1) | g = u3 + u4 + 1.523 is an even, abs-like function of x (g(0) = 0) |
| u5 | tanh(3·(legL + legR)) | leg-contact flag |

**Layer 2.**

- v0 = tanh(0.1·A).
- v1 = tanh(0.1·H), with 0.55|x| approximated by 0.344·g.
- v2 is the leg flag.
- v0 and v1 pass through the same monotone tanh, so the comparison H vs. |A| is preserved exactly.
- All other layer-2 units are 0.

**Output.**

- logit1 = 10·v0 − 0.05 and logit3 = −10·v0 − 0.05.
- logit2 = 10·v1 − 0.05.
- After touchdown, a −20·v2 term disables the side engines, as the heuristic does.
- After touchdown, a −0.104·v2 term on logit2 means main only fires to cushion a fast fall. Otherwise the lander idles and Box2D puts it to sleep, which is the success condition.

EDITS:
W1 row 0 0 1.25 0 2.5 -2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2 0 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6 0 0 0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7 0 0 0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1 0 0 0 -1 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1 0.02 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3 0 0.0172 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4 0 0.0172 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2 0 0.0262 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0 0 10 0 -10
W3 row 1 0 0 10 0
W3 row 2 0 -20 -0.104 -20
b3 0 -0.05 -0.05 -0.05
END_EDITS