DIAGNOSIS: The net never descends. Its main-engine logit wins about 73% of steps, even when vy≥0, so it hovers and slowly climbs at y≈1.0–1.3. It drifts to x≈0.73 and only creeps back to 0.45, then times out at 1000 steps. With no landing bonus, it collects shaping and fuel penalties instead.

**Why it fails (evidence from the trace)**
- **It fires the main engine almost all the time.** Action 2 is chosen 726 of 1000 times.
- **It goes up, not down.** After about t=90, vy is mostly 0 to +0.05 and y rises steadily from 0.95 to 1.30. The main logit wins whenever the lander is roughly level and not climbing fast. b3[2]=+0.12 is the largest output bias, and many h2 units have large positive W3 weights to action 2 (for example rows 28, 46, 52, 59).
- **There is nothing in the network that drives the lander downward.** The hidden code acts as a "hold altitude" attractor, not a descent law.
- **Horizontal correction is weak.** The initial vx≈+0.58 carries the lander to x=0.73. It then creeps back only to 0.45 over 800 steps, using alternating small side-engine bursts (actions 1 and 3).
- **Result:** the legs never touch, there is no +100 landing bonus, and the 1000-step time limit truncates the episode at a return of -151.
- **Weaker engine.** With the 20% weaker main engine (net upward acceleration about 4.4 instead of 8 units/s²), any policy that does descend must also brake earlier.

**The fix: replace the policy with a hand-built controller in the same architecture**

I rebuild the classic Gymnasium heuristic lander inside the network, using hidden units 0–5 at each layer. Every other layer-1 unit is silenced (zero weights and bias, so tanh(0)=0), which makes all unused layer-2 units exactly 0 as well.

Layer 1 (each unit is a tanh of the given expression):
- u0 = tanh(1.25x + 2.5vx). Then 0.4·u0 approximates the target angle, clip(0.5x + vx, ±0.4).
- u1 = tanh(2x+1) and u2 = tanh(2x−1). Then 0.43·(1.523 − u1 + u2) approximates the target hover height, 0.55|x|.
- u3 = tanh(−0.25·angle − 0.5·angvel). Then 2·u3 approximates −0.5·angle − angvel.
- u4 = tanh(−0.25y − 0.5vy). Then 2·u4 approximates −0.5y − vy.
  - The heuristic uses 0.5vy here. I doubled it to 1.0vy so the lander follows a gentler descent profile that the weaker engine can brake.
- u5 = tanh(3·legL + 3·legR), which reads leg contact.

From these, the two control quantities are:
- Angle error: A = 0.2·u0 + 2·u3.
- Hover error: H = 0.3275 − 0.215·u1 + 0.215·u2 + 2·u4.

Layer 2 uses gain 20, so each unit is close to a ±1 switch:
- v0 = tanh(20(H − A)), true when H > A.
- v1 = tanh(20(H + A)), true when H > −A.
- v2 = tanh(20(H − 0.05)), true when H > 0.05.
- v3 = tanh(20(−A − 0.05)), true when A < −0.05.
- v4 = tanh(20(A − 0.05)), true when A > 0.05.
- v5 = tanh(4·u5), the leg-contact flag.

Output logits:
- Main engine: 2(v0 + v1 + v2) − 4. This fires only when H > |A| and H > 0.05.
- Right engine: v3. Left engine: v4. Do nothing: 0.
- On leg contact, "do nothing" gets +10, so the lander settles and goes to sleep.

**Expected behaviour (reasoned, not tested)**
- Altitude is held while |x| is large, and the lander tilts so the main engine pushes it back toward the pad.
- It then descends along vy ≈ −0.5y − 0.05. That requires at most about 2.9 units/s² of braking, within the weaker engine's 4.4.
- It should touch down at roughly 0.4 units/s and come to rest in about 350–500 steps.

EDITS:
W1 row 0  1.25 2.0 2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0 -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 -0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0 0 -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0 -0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 1.0 -1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  -4.0 4.0 0 -4.0 4.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  -4.3 -4.3 -4.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  4.3 4.3 4.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  -40.0 40.0 0 -40.0 40.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  40.0 40.0 40.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0 0 0 0 4.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  6.550 6.550 5.550 -1.0 -1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 0 2.0 0
W3 row 1  0 0 2.0 0
W3 row 2  0 0 2.0 0
W3 row 3  0 0 0 1.0
W3 row 4  0 1.0 0 0
W3 row 5  10.0 0 0 0
b3  0 0 -4.0 0
END_EDITS