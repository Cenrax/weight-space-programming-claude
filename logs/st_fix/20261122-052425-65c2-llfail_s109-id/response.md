DIAGNOSIS: The policy hovers instead of landing. Its main-engine logit wins about 58% of steps even when the lander is high and nearly still, so net thrust slightly exceeds gravity. vy stays at +0.01–0.06 and y climbs from 1.10 to 1.72 until the 1000-step cutoff.

## Why it fails

**What the trace shows:**
- The initial descent is braked by about t=40 (vy from −0.53 to −0.09). After that vy is **positive** almost all the time (+0.01 to +0.06).
- y never goes below about 1.10. It rises steadily to 1.72 by t=999.
- The lander never gets near the ground, so legs are never in contact. The episode ends by truncation with a return of −151.8.
- Action counts are 579 main, 214 left, 207 right, and 0 "do nothing".
- The network never coasts. Its fallback whenever attitude is roughly fine is the main engine. Firing it about 58% of the time gives a small net upward acceleration, and this repeats for 900+ steps.
- Lateral control is roughly sensible: angle and ang_vel stay small. But x drifts to 0.6 and stays outside the pad, because nothing pulls the lander down or toward the center.

**Where it comes from in the weights:**
- b3[2] = +0.112 is the largest output bias, while b3[0] = −0.060 means "do nothing" is never chosen.
- The altitude input (W1 row 1) has small, mixed-sign weights, so a large y barely pushes the main-engine logit down.
- The vy input (W1 row 3) has the largest first-layer weights. In practice the net mostly regulates vy around a slightly positive value rather than tracking a descent profile. It is a "hover" policy, not a "land" policy.

## The fix

I replace the policy with an exact network implementation of the standard Gymnasium heuristic lander. That controller reliably lands on the pad.

The heuristic is:
- angle_targ = clip(0.5·x + vx, ±0.4)
- A = 0.5·(angle_targ − angle) − ang_vel
- H = 0.5·(0.55·|x| − y) − 0.5·vy
- Fire main if H > max(|A|, 0.05). Otherwise fire right (action 3) if A < −0.05, or left (action 1) if A > 0.05. Otherwise do nothing.
- My one change from the heuristic: once a leg touches, do nothing, so the lander can come to rest and fall asleep.

**Layer 1** (all other units get zero weights and zero bias, so they output 0):
- Unit 0: r = tanh(1.25x + 2.5vx). This gives angle_targ ≈ 0.4·r, i.e. the clip done with tanh.
- Units 1 and 2: p = tanh(3x − 0.9) and q = tanh(3x + 0.9). Together they give |x| ≈ 0.75·(1.433 + p − q). This is exact at 0 and close for |x| < 1.
- Unit 3: about 0.1·(−0.5·angle − ang_vel). This runs in tanh's near-linear range.
- Unit 4: about 0.1·(−0.5y − 0.5vy).
- Unit 5: tanh(0.5·(legL + legR)), a leg-contact signal.

**Layer 2** (kept small so it stays nearly linear):
- Unit 0 ≈ 0.1·A, computed as 0.02·r + h1[3].
- Unit 1 ≈ 0.1·H, computed as 0.0296 + 0.0206·(p − q) + h1[4].
- Unit 2 carries the leg signal.
- All other units get zero input and zero bias, so they output 0.

**Output logits:**
- Logit 1 = 10·(0.1A) ≈ A, and logit 3 ≈ −A.
- Logit 2 ≈ H.
- Logit 0 = 0.05 + 10·legs.
- The argmax then reproduces the heuristic's decision rule.
- With leg contact, logit 0 gets a bonus of at least about 4, so the lander stays idle and settles.

EDITS:
W1 row 0  1.25 3.0 3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 -0.9 0.9 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.02 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  0 0.02063 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 -0.02063 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0 1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0.02956 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 10.0 0 -10.0
W3 row 1  0 0 10.0 0
W3 row 2  10.0 0 0 0
b3  0.05 0 0 0
END_EDITS