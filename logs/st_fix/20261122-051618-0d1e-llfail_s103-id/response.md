DIAGNOSIS: The policy never commits to descending. It settles into a hover at y≈0.75–1.1, firing the main engine ~58% of the time so that vy≈0, and drifts slowly in x (out to 0.62, then back to 0.28). It never touches the ground and times out off the pad.

**Why it fails**

The trace shows a stable hover. From step ~60 to step 999, vy stays within about ±0.05 while y decays only from 1.13 to 0.735. The main engine fires 579 of 1000 steps, which is just enough to cancel gravity. The policy has learned "stay alive and don't move fast" but has no drive that turns altitude into descent. The two possible sources of such a drive are:
- the y input (W1 row 1 is small and scattered, e.g. 0.068, 0.139, -0.151),
- the bias (b3[2]=+0.107 favours main).

Neither produces one. The strong vy weights (W1 row 3: -0.917, +0.725, -0.720, +0.671, …) act as a velocity damper, so the engine fires whenever vy dips.

The horizontal correction is also weak. The x weights (W1 row 0, magnitudes ≈0.1–0.3) barely tilt the lander back toward the center. As a result:
- x overshoots to 0.62 by step ~230,
- x then creeps back only to 0.28 by step 999, still outside the pad (|x|≤0.2).

The side engines fire constantly (213+208 steps) in a near-random dither (rows 1/3 of W3 are large and mixed). Every reward-shaping gain is eaten by fuel cost and jitter, giving a return of -47 with no landing.

**The fix: overwrite the network with the Gymnasium heuristic lander**

The heuristic is:
- angle_targ = clip(0.5x + vx, ±0.4)
- A = 0.5(angle_targ − angle) − ang_vel
- H = 0.275|x| − 0.5y − 0.5vy

The heuristic acts as follows:
- **Main engine (2):** if H > |A| and H > 0.05.
- **Side engines:** otherwise, fire 3 if A < −0.05, or fire 1 if A > 0.05.
- **Do nothing (0):** in all remaining cases.
- **After touchdown:** once a leg touches, A is ignored and only the vertical rule applies.

**Layer 1** (units 6–63 are zeroed so they output 0):
- u0 = tanh(1.25x + 2.5vx), so 0.4·u0 is a soft clip of the angle target.
- u1 = tanh(−0.1·angle − 0.2·angvel). This is linear in practice, ≈ 0.2(−0.5·angle − angvel).
- u2 = tanh(−0.05y − 0.05vy), also linear.
- u3 = tanh(3x − 1.5) and u4 = tanh(−3x − 1.5). Then 0.16(u3 + u4) + 0.2896 gives a soft |x| term ≈ 0.275|x|.
- u5 = tanh(3·legL + 3·legR) is a leg-contact flag.

This gives A = 0.2u0 + 5u1 and H = 10u2 + 0.16u3 + 0.16u4 + 0.2896.

**Layer 2** uses sharp sign units with gain K=50:
- v0 = sign(H − A + 2·legs)
- v1 = sign(H + A + 2·legs)
- v2 = sign(H − 0.05)
- v3 = sign(A − 0.05 − 2·legs)
- v4 = sign(−A − 0.05 − 2·legs)

The leg terms disable the side engines and drop the |A| condition on touchdown.

**Output logits:**
- main = v0 + v1 + v2 (equals 3 only when all conditions hold)
- left = 1 + v3
- right = 1 + v4
- noop = 1.5

These logits reproduce the heuristic's decision table. That heuristic reliably lands on the pad and comes to rest well within 1000 steps.

EDITS:
W1 row 0 1.25 0 0 3 -3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5 0 -0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6 0 0 0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7 0 0 0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1 0 0 0 -1.5 -1.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0 -10 10 0 10 -10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1 -250 250 0 250 -250 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2 500 500 500 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3 8 8 8 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4 8 8 8 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5 100 100 0 -100 -100 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2 14.4825 14.4825 11.9825 -2.5 -2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0 0 0 1 0
W3 row 1 0 0 1 0
W3 row 2 0 0 1 0
W3 row 3 0 1 0 0
W3 row 4 0 0 0 1
W3 row 5 0 0 0 0
W3 row 6 0 0 0 0
W3 row 7 0 0 0 0
W3 row 8 0 0 0 0
W3 row 9 0 0 0 0
W3 row 10 0 0 0 0
W3 row 11 0 0 0 0
W3 row 12 0 0 0 0
W3 row 13 0 0 0 0
W3 row 14 0 0 0 0
W3 row 15 0 0 0 0
W3 row 16 0 0 0 0
W3 row 17 0 0 0 0
W3 row 18 0 0 0 0
W3 row 19 0 0 0 0
W3 row 20 0 0 0 0
W3 row 21 0 0 0 0
W3 row 22 0 0 0 0
W3 row 23 0 0 0 0
W3 row 24 0 0 0 0
W3 row 25 0 0 0 0
W3 row 26 0 0 0 0
W3 row 27 0 0 0 0
W3 row 28 0 0 0 0
W3 row 29 0 0 0 0
W3 row 30 0 0 0 0
W3 row 31 0 0 0 0
W3 row 32 0 0 0 0
W3 row 33 0 0 0 0
W3 row 34 0 0 0 0
W3 row 35 0 0 0 0
W3 row 36 0 0 0 0
W3 row 37 0 0 0 0
W3 row 38 0 0 0 0
W3 row 39 0 0 0 0
W3 row 40 0 0 0 0
W3 row 41 0 0 0 0
W3 row 42 0 0 0 0
W3 row 43 0 0 0 0
W3 row 44 0 0 0 0
W3 row 45 0 0 0 0
W3 row 46 0 0 0 0
W3 row 47 0 0 0 0
W3 row 48 0 0 0 0
W3 row 49 0 0 0 0
W3 row 50 0 0 0 0
W3 row 51 0 0 0 0
W3 row 52 0 0 0 0
W3 row 53 0 0 0 0
W3 row 54 0 0 0 0
W3 row 55 0 0 0 0
W3 row 56 0 0 0 0
W3 row 57 0 0 0 0
W3 row 58 0 0 0 0
W3 row 59 0 0 0 0
W3 row 60 0 0 0 0
W3 row 61 0 0 0 0
W3 row 62 0 0 0 0
W3 row 63 0 0 0 0
b3 1.5 1 0 1
END_EDITS