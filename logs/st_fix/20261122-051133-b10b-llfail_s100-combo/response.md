DIAGNOSIS: The net zeroes vertical speed but has no working height or descent term. It hovers at y≈0.65–1.1, firing the main engine 58% of the time while slowly drifting, and the 1000-step limit truncates it before it ever touches down.

## Why it fails

The trace shows a hover, not a landing:

- **Height barely changes.** After about step 40, vy stays pinned near 0 (−0.05…+0.02). y creeps from 1.11 to 0.64 over 960 steps, and no leg ever touches the ground.
- **The main engine fires whenever the lander sinks.** Action 2 is chosen 578 times. Each burn pushes vy back to about 0, at any altitude.
- **This comes from the vy input row.** W1 row 3 has the largest first-layer weights (for example W1[3,21]=−0.742, W1[3,48]=−0.742, W1[3,1]=+0.693, W1[3,36]=+0.634). Through W3 column 2 they make the main-engine logit roughly a function of −vy.
- **Altitude has almost no say.** W1 row 1 (y) is weak and inconsistent, and b3[2]=+0.083 biases toward the main engine. So the network has no "descend while high, slow down only near the ground" behaviour.
- **The side engines just jitter.** Actions 1 and 3 fire constantly around angle≈0 to fix tiny tilts.

The lander never commits to descending, so every episode ends by truncation.

## The fix

I replace the policy with Gymnasium's own heuristic lander controller, built from a few hidden units. I zero all other units, so none of their old influence survives. The heuristic is:

- angle_targ = clip(0.5x + vx, ±0.4)
- hover_targ = 0.55|x|
- A = (angle_targ − angle)·0.5 − angvel
- H = (hover_targ − y)·0.5 − 0.5·vy
- Choose: main if H > |A| and H > 0.05; else right if A < −0.05; else left if A > 0.05; else nothing.

This decision rule is exactly argmax over logits [0.05, A, H, −A]. Because tanh is monotone, putting A and H each through one tanh unit with the same gain (δ=0.5) preserves every comparison. The threshold then becomes tanh(0.025)≈0.025, stored in b3[0].

**Layer 1** (all other units have zero weights and bias, so they output 0):

| Unit | Computes | Purpose |
|---|---|---|
| u0 | tanh(1.25x + 2.5vx) | Soft version of the ±0.4 clip on angle_targ |
| u1 | tanh(2x+1) | Paired with u2 to build an even function of x |
| u2 | tanh(2x−1) | Paired with u1; 1.523 − (u1 − u2) ≈ \|x\| |
| u3 | ≈ 0.05·(−0.5·angle − angvel) | Rest of A, kept in tanh's linear range |
| u4 | ≈ 0.05·(−0.5y − 0.5vy) | Rest of H, kept in tanh's linear range |
| u5 | ≈ 0.05·(legL + legR) | Leg contact |

**Layer 2:**

- h2[0] = tanh(0.5·A), computed as 0.1·u0 + 10·u3.
- h2[1] = tanh(0.5·H), computed as 0.2094 − 0.1375·u1 + 0.1375·u2 + 10·u4.
- h2[2] = tanh(0.5·legs).

**Output:**

- Left: h2[0] − 5·h2[2].
- Main: h2[1] − 0.08·h2[2].
- Right: −h2[0] − 5·h2[2].
- Do nothing: constant 0.025 from b3[0].

On ground contact, the large leg penalty switches off the side engines, as the heuristic does. The main engine then fires only if the lander is still falling noticeably. Otherwise the policy chooses "do nothing", so the body can go to sleep on the pad.

I could not run this, so it is reasoned rather than tested. The two approximations are the soft angle clip and the bump-shaped stand-in for |x|.

EDITS:
W1 row 0  1.25 2 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0 -0.025 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 -0.025 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0 0 -0.025 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 1 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  0 -0.1375 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 0.1375 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0.2094 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 1 0 -1
W3 row 1  0 0 1 0
W3 row 2  0 -5 -0.08 -5
b3  0.025 0 0 0
END_EDITS