DIAGNOSIS: The policy never tries to land. It hovers with the main engine (579 of 1000 steps) and climbs slowly (y goes from 1.2 to 1.74). It drifts to x≈0.6–0.8 and the position input has almost no pull back toward the pad, so the episode hits the 1000-step limit.

**Why it fails**

- **It holds altitude instead of descending.** From about t=40 to the end, vy stays at roughly 0 to +0.08 while y rises from 1.19 to 1.74. The main-engine logit (output 2) wins whenever vy is even slightly negative. Several things push it that way:
  - b3[2]=+0.145 is the largest output bias.
  - Many W3 column-2 weights are around +0.2 to +0.4.
  - The vy input row W1 row 3 is the largest input row (|w| up to 0.7).
- **There is no pull back to the pad.** The x weights (W1 row 0, all |w|<0.42) are small compared with the velocity and angle rows. Once the lander drifts to x≈0.8, it only damps its velocity (vx→0, angle→0). It never steers back toward x=0 or comes down.
- **The weaker engine makes hovering more expensive.** With MAIN_ENGINE_POWER=10.4, the net upward acceleration at full thrust is only about 4 m/s² instead of about 7.5. Hovering therefore costs more firing, which matches the very high main-engine count.
- **Result:** the lander is never on the ground, there is no +100 landing bonus, and the return is -155 at truncation.

**The fix: a hand-wired version of the Gymnasium heuristic lander**

I repurpose the network to implement the heuristic controller directly, with tanh units kept in their near-linear range. All other units are zeroed so they output exactly 0.

Layer 1 (scaled signals, all other units 0):
- u0 = tanh(1.25x + 2.5vx). This gives a soft clip, so 0.4·u0 ≈ angle_targ = clip(0.5x + vx, ±0.4).
- u1 = tanh(0.5·angle), so angle ≈ 2·u1.
- u2 = tanh(0.5·ang_vel), so ang_vel ≈ 2·u2.
- u3 = tanh(0.2y), so y ≈ 5·u3.
- u4 = tanh(0.3vy), so vy ≈ 3.33·u4.
- u5 = tanh(2x−1) and u6 = tanh(−2x−1). Their sum is an even "valley" function, which approximates 0.55|x| as 0.229(u5+u6)+0.349 inside H below.
- u7 = tanh(2(legL+legR)), the leg-contact detector.

Layer 2:
- h0 = tanh(A), where A = 0.2u0 − u1 − 2u2. This equals the heuristic's angle_todo = 0.5(angle_targ − angle) − ang_vel.
- h1 = tanh(H), where H = 0.5(hover_targ − y) − 1.0·vy. I doubled the vy gain relative to the heuristic. That halves the target descent rate (target vy ≈ −0.5y − 0.05), so the decelerations it demands stay below the roughly 4 m/s² the weakened engine can supply. Touchdown is at about 0.5 m/s.
- h2 = tanh(3·u7), the legs flag.

Output layer:
- logits = [tanh(0.05), h0 − 2·h2, h1 − 0.1·h2, −h0 − 2·h2].
- Because tanh is monotone and applied to both A and H, the argmax reproduces the heuristic's rule exactly:
  - main engine if H > |A| and H > 0.05;
  - otherwise the right engine if A < −0.05, or the left engine if A > 0.05;
  - otherwise do nothing.
- Once a leg touches, both side engines are suppressed. The main engine fires only if the lander is still sinking (vy < about −0.1). This lets the body come to rest and fall asleep, which counts as a successful landing.

EDITS:
W1 row 0  1.25 0 0 0 0 2.0 -2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 0 2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 0 2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 -1.0 -1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  -1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  -2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 -2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 -3.333 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0.229 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6  0 0.229 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 7  0 0 3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0.349 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 1.0 0 -1.0
W3 row 1  0 0 1.0 0
W3 row 2  0 -2.0 -0.1 -2.0
b3  0.05 0 0 0
END_EDITS