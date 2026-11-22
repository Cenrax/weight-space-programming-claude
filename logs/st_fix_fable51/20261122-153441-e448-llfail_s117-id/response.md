DIAGNOSIS: Net is a vertical-speed regulator with a main-engine bias (b3[2]=0.134 is the largest output bias; vy weights in W1 row 3 up to ±0.69 dominate layer 1). It holds vy≈0 and hovers (trace t=50–999: y climbs 1.17→1.80, x≈0.4–0.67), has no altitude/position target, so never lands.

## Why it fails

- The output bias favours the main engine (`b3 = [-0.067, -0.053, 0.134, -0.039]`), and many layer‑2 units feed logit 2 strongly positive while pushing logit 0 negative (W3 rows 0, 2, 18, 31, 53, 38, 48, 51). The strongest first‑layer weights are on vy (W1 row 3: 0.639, 0.691, 0.681, −0.691, −0.628 …), so the network is essentially "fire main engine whenever vy is a little negative".
- Consequence in the trace: after the first ~50 steps vy is pinned between about 0 and +0.09 for the remaining 950 steps, so y never decreases — it actually rises from 1.17 (t=50) to 1.80 (t=999). Main engine is on 577/1000 steps. Side engines (211+212 steps) only jitter the angle around 0; there is no term that tilts the lander toward x=0, so x only drifts slowly (0.67 → 0.36). There is no notion of "descend to y=0" or "move to x=0", hence truncation at 1000 steps with −154.8.

## The fix: re-implement the standard LunarLander heuristic controller inside the MLP

I repurpose the network entirely (unused units get zero weights/biases so they output 0 and are inert). The greedy policy becomes `argmax(0.05, a, h, −a)` where

- `angle_targ = 0.4·tanh(2.5·(0.5x + vx))` (soft clip of 0.5x+vx to ±0.4),
- `a = 0.5·angle_targ − 0.5·angle − ang_vel` (angle_todo),
- `hover_targ ≈ 0.55|x|` built from two tanh steps: `0.3·[tanh(3x−1)+tanh(−3x−1)+2tanh(1)]`,
- `h = 0.5·(hover_targ − y) − 0.5·vy` (hover_todo),
- on leg contact: a large bonus is added to logit 0 (slightly larger than to logit 2), so side engines are suppressed and the main engine only fires if h > 0.1 (hard touchdown); otherwise do nothing so the body comes to rest and sleeps.

Argmax of (0.05, a, h, −a) is exactly the heuristic's rule: main if h>|a| and h>0.05; else right engine if a<−0.05; else left if a>0.05; else nothing.

Layer 1 (units 0–5): u0=tanh(1.25x+2.5vx), u1=tanh(−0.25·angle−0.5·ang_vel), u2=tanh(3x−1), u3=tanh(−3x−1), u4=tanh(−0.25y−0.25vy), u5=tanh(5legL+5legR). Small gains keep u1, u4 in the linear range.
Layer 2 (units 0–3, all with the same gain 2 so comparisons through the monotonic tanh are exact): v0=tanh(2a), v1=tanh(−2a), v2=tanh(2h) (bias 0.457 = 2·0.2285 constant of the |x| approximation), v3=tanh(5u5) (contact flag).
Layer 3: logit1=v0, logit3=v1, logit2=v2+9.9v3, logit0=tanh(0.1)+10v3 (tanh(0.1)=0.0997 is the 0.05 threshold passed through the same gain‑2 tanh).

All other hidden units receive zero input weight and zero bias, so they output exactly 0 and their outgoing weights are irrelevant.

EDITS:
W1 row 0  1.25 0 3 -3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0 -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 -1 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.4 -0.4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  4 -4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 0 0.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 0 0.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 0 4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0 0.457 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 1 0 0
W3 row 1  0 0 0 1
W3 row 2  0 0 1 0
W3 row 3  10 0 9.9 0
b3  0.0997 0 0 0
END_EDITS