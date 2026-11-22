DIAGNOSIS: The net never commits to descending. It treats vy≈0 as its goal and ignores altitude, so it hovers at y≈1.1–1.4 firing main 58% of steps until the 1000-step limit. I replace it with a hand-wired copy of the reference heuristic controller.

## Why the policy fails

The trace shows the lander hovering instead of landing:
- **The descent stops almost immediately.** vy starts at −0.53 and is near zero by about step 50. It then stays around −0.02 to +0.07 for the remaining ~950 steps.
- **It climbs instead of descending.** Altitude rises from 1.13 to 1.44, so the reward is a slow bleed from main-engine cost.
- **It never touches down.** The legs never make contact, and the episode ends by truncation with a return of −118.8.

The weights show the same thing:
- **vy dominates the first layer.** W1 row 3 has many large entries (0.831, 0.803, −0.826, 0.732, 0.611, …). These dominate the first-layer response to small vy.
- **Altitude is barely read.** W1 row 1 (y) is weak, mostly |w| < 0.2.
- **The output is biased toward main thrust.** b3[2] = +0.12 favours the main engine, and many second-layer units push logit 2 against logits 1 and 3.

The learned behaviour is effectively "fire main whenever vy dips below ~0". There is no term that says "you are high, let yourself fall". The side engines are used only to null small angle and angular-velocity errors. As a result the policy sits in a stable hover and never lands.

## The fix: a hand-wired copy of the Gymnasium heuristic lander

The reference heuristic is:

- A = 0.5·(clip(0.5x + vx, ±0.4) − angle) − angvel
- H = 0.5·(0.55|x| − y) − 0.5·vy
- Fire main if H > |A| and H > 0.05. Otherwise fire right if A < −0.05, fire left if A > 0.05, else do nothing.

The key observation is that this rule is exactly an argmax over linear logits. With logits L1 = A, L2 = H, L3 = −A and L0 = 0.05, the argmax reproduces the rule. Passing A and H through the same monotone tanh(0.3·) keeps every comparison intact, and the 0.05 threshold becomes the bias 10·tanh(0.015) = 0.15.

**Layer 1** (all other units are zeroed, so they output 0):
- **u0** = tanh(1.25x + 2.5vx). This gives the soft-clipped angle target: 0.4·u0 ≈ clip(0.5x + vx, ±0.4).
- **u1, u2** = tanh(3x ∓ 0.9). The combination 0.3·(1.432 + u1 − u2) is an even, increasing approximation of 0.55|x|.
- **u3** = tanh(−0.1·angle − 0.2·angvel). This is the linear part of A, scaled by 0.2 so it stays in tanh's linear regime.
- **u4** = tanh(−0.1·y − 0.1·vy). This is the linear part of H, with the same scaling.
- **u5** = tanh(legL + legR). This is a leg-contact indicator.

**Layer 2:**
- **v0** = tanh(0.3·A), built as 0.06·u0 + 1.5·u3.
- **v1** = tanh(0.3·H), built as 0.0644 + 0.045·u1 − 0.045·u2 + 1.5·u4.
- **v2** = tanh(2·u5).

**Output:**
- L1 = 10·v0, L3 = −10·v0 and L2 = 10·v1.
- L0 = 0.15 + 0.5·v2. On ground contact this raises the firing threshold to about 0.2. The lander then stops fidgeting and can fall asleep, but main still fires if it is falling fast.
- All other W3 rows are zeroed.

EDITS:
W1 row 0 1.25 3 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1 0 0 0 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3 0 0 0 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4 0 0 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5 0 0 0 -0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1 0 -0.9 0.9 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0 0.06 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1 0 0.045 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2 0 -0.045 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3 1.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4 0 1.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2[0] = 0
b2[1] = 0.0644
b2[2] = 0
W3 row 0 0 10 0 -10
W3 row 1 0 0 10 0
W3 row 2 0.5 0 0 0
W3 row 3 0 0 0 0
W3 row 4 0 0 0 0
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
W3 row 64 0 0 0 0
W3 row 65 0 0 0 0
W3 row 66 0 0 0 0
W3 row 67 0 0 0 0
W3 row 68 0 0 0 0
W3 row 69 0 0 0 0
W3 row 70 0 0 0 0
W3 row 71 0 0 0 0
b3 0.15 0 0 0
END_EDITS