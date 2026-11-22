DIAGNOSIS: Policy converged to a hover local optimum: vy‑row W1 weights (|w| up to 0.7) dominate and drive the main‑engine logit whenever vy<0, holding vy≈0 (58% main‑engine duty = thrust/weight), never descending, never correcting x (drifts to 0.57); times out.

## Why the network fails

The trace shows the signature of a "hover" policy: from step ~100 onward vy stays in [-0.07, +0.03], altitude creeps from 1.10 to 0.66 in 900 steps, and the main engine fires 584/1000 steps. That duty cycle (≈58%) is exactly the thrust/weight ratio of the lander (gravity impulse per step ≈ 0.96–1.0 vs main‑engine impulse ≈ 1.73), i.e. the policy fires just enough to cancel gravity. The reason is visible in W1: row 3 (vy) has by far the largest weights of any input (0.459, −0.577, 0.574, −0.550, 0.637, 0.690, −0.624, 0.693, −0.611, −0.650, …), while row 1 (y) weights are small (mostly |w|<0.2), so the hidden representation is essentially "is vy negative?" with almost no altitude dependence – the descent set‑point is vy≈0 rather than "descend faster when high". Row 0 (x) weights are also small, so x is never corrected: the lander drifts to x≈0.57 (well outside the pad, |x|≤0.2) and only wanders back slowly through side‑engine noise (210 left / 206 right firings that roughly cancel). Even if it eventually descended it would land off‑pad; in fact it just gets truncated at 1000 steps with −43.6.

## The fix: re‑wire the network into the reference heuristic controller

I overwrite the net to compute the well‑known `heuristic()` controller from lunar_lander.py exactly (up to a soft clip):

- angle_targ = 0.4·tanh(2.5·(0.5x+vx)) (soft clip of 0.5x+vx to ±0.4)
- angle_todo = 0.5·(angle_targ − angle) − ang_vel
- hover_targ = 0.55·|x|, hover_todo = 0.5·(hover_targ − y) − 0.5·vy
- if a leg touches: angle_todo = 0, hover_todo = −0.5·vy
- action 2 if hover_todo > max(|angle_todo|, 0.05); else 1 if angle_todo > 0.05; else 3 if angle_todo < −0.05; else 0.

Layer 1 (only units 0–14 used; all other columns/biases are zero so those units output exactly 0):
- h1[0] = tanh(1.25x + 2.5vx) → angle_targ = 0.4·h1[0]
- h1[1] = tanh(−0.2·angle − 0.4·ang_vel) ≈ 0.2(−angle − 2ang_vel) (near‑linear regime)
- h1[2] = tanh(−0.2y − 0.2vy) ≈ 0.2(−y − vy)
- h1[3] = tanh(0.2vy)
- h1[4] = tanh(10·(legL+legR)) ∈ {0, 1} (leg gate)
- h1[5–9] = tanh(10(x−c)), h1[10–14] = tanh(10(x+c)) for c = 0.1,0.3,0.5,0.7,0.9; the staircase Σ0.1·(h1[5+i] − h1[10+i]) + 1 ≈ |x|.

Layer 2 (units 0–3; the rest get zero input and bias so they output exactly 0):
- h2[0] = tanh(0.2·h1[0] + 2.5·h1[1] − 20·gate) = tanh(angle_todo) when airborne, −1 when a leg touches
- h2[1] = tanh(20·gate) = 0 airborne, 1 when a leg touches
- h2[2] = tanh(0.275·|x| + 2.5·h1[2] − 20·gate) = tanh(hover_todo) airborne, −1 on contact
- h2[3] = tanh(−2.5·h1[3] + 20·gate − 20) = −1 airborne, tanh(−0.5vy) on contact

Output: L1 = 10(h2[0]+h2[1]), L3 = −10(h2[0]+h2[1]), L2 = 10(h2[2]+h2[3]) + 10, L0 = 10·tanh(0.05) = 0.4996. Airborne this gives L1 = 10·tanh(angle_todo), L3 = 10·tanh(−angle_todo), L2 = 10·tanh(hover_todo), L0 = 10·tanh(0.05); since tanh is monotone, argmax reproduces the heuristic's priority rule exactly (main engine only when hover_todo beats both |angle_todo| and 0.05, otherwise the side engine with the sign of angle_todo if |angle_todo|>0.05, otherwise nothing). On leg contact L1 = L3 = 0 and L2 = 10·tanh(−0.5vy), so the lander only fires the main engine to brake a hard touchdown (vy < −0.1), then idles so Box2D puts it to sleep (+100). The angle loop drives the lander toward the pad (angle_targ ∝ 0.5x+vx), the altitude loop descends at vy ≈ −(y+0.1−0.55|x|), staying higher while off‑centre, which is the tested behaviour of the reference heuristic. Unused W2 rows (15–63) and W3 rows (4–63) are inert because their source units output exactly 0.

EDITS:
W1 row 0  1.25 0 0 0 0 10 10 10 10 10 10 10 10 10 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.2 0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 -1 -3 -5 -7 -9 1 3 5 7 9 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 0 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 0 0 -2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  -20 20 -20 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0 0.0275 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6  0 0 0.0275 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 7  0 0 0.0275 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 8  0 0 0.0275 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 9  0 0 0.0275 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 10  0 0 -0.0275 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 11  0 0 -0.0275 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 12  0 0 -0.0275 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 13  0 0 -0.0275 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 14  0 0 -0.0275 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0 0.275 -20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 10 0 -10
W3 row 1  0 10 0 -10
W3 row 2  0 0 10 0
W3 row 3  0 0 10 0
b3  0.4996 0 10 0
END_EDITS