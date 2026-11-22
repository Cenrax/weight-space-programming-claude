DIAGNOSIS: Main-engine logit is driven mostly by vy and barely by height. The net acts as a velocity-hold hover controller (vy≈0) with no descent schedule. On the weaker engine it hovers at y≈0.9, firing main ~72% of steps, and never lands before the time limit.

## Why it fails

The trace shows the problem directly:

- **Hover instead of descent.** From about t=60 to t=999 the lander sits at y ≈ 0.95→0.87 with vy ≈ 0±0.03. It drifts out to x ≈ 0.78 and creeps back, never touching down.
- **Duty cycle matches the weak engine.** Main fires on 720 of 1000 steps. With MAIN_ENGINE_POWER = 10.4, one main pulse gives about 0.28 m/s of Δv per step against gravity's 0.2 m/s per step. A duty cycle of about 72% is exactly what holding vy≈0 requires.
- **Return comes from fuel.** The −103 return is essentially the −0.3 per frame main-engine cost accumulated over a 1000-step hover.

The weights explain why:

- **Height barely reaches the units.** W1 row 1 (y) is small everywhere, |w| ≤ 0.33.
- **Vertical speed dominates.** W1 row 3 (vy) holds the largest first-layer weights, for example units 12 (+0.80), 13 (+0.70), 18 (−0.75), 6 (+0.60) and 39 (−0.62).
- **So the main logit acts as "vy below ≈0 → fire".** The decision does not depend on altitude, so there is no altitude-dependent target sink rate.
- **The weak engine removes any accidental descent.** With a stronger engine, the same rule would make the lander overshoot and oscillate. With the 20% weaker engine it settles into a clean hover.

The standard heuristic would not work here either. It targets a sink rate of about vy ≈ −(y+0.1) in observation units. That needs roughly 6 m/s² of braking, and only about 4 m/s² of net braking is available.

## The fix: a hand-built controller inside the network

I replace the policy with a retuned heuristic lander built from hidden units. All other hidden units are zeroed.

**Layer 1 (near-linear or shaped features):**

| Unit | Formula | Role |
|---|---|---|
| u0 | tanh((0.5x+vx)/0.3) | Soft-clipped angle target (×0.3 rad, clip lowered to protect vertical thrust) |
| u1 | tanh(2x−1) | Builds a V-shape ≈ 0.11·\|x\| (with u2) |
| u2 | tanh(2x+1) | Builds a V-shape ≈ 0.11·\|x\| (with u1) |
| u3 | tanh(0.1·(−0.2y − 0.5vy − 0.05·legL − 0.05·legR)) | Linear part of hover_todo |
| u4 | tanh(0.1·(−0.5·angle − ang_vel)) | Linear part of angle_todo |
| u5 | tanh(5·(legL+legR)) | Leg-contact flag |

**Layer 2:**

- **H = tanh(5·hover_todo).** Here hover_todo = 0.2·(0.55|x| − y) − 0.5vy − 0.05 per touching leg. Height gain 0.2 instead of 0.5 gives a slower sink schedule, vy ≈ −0.4y − 0.1. That needs at most about 2.2 m/s² of braking, within the weak engine's roughly 4 m/s².
- **T = tanh(5·angle_todo).** Here angle_todo = 0.15·u0 − 0.5·angle − ang_vel.
- **Lg = ±1.** Lg is +1 when either leg touches the ground and −1 otherwise.

**Logits:**

- Logit 0 (do nothing) = tanh(0.25), the 0.05 threshold.
- Logit 1 (left engine) = T − 2(Lg+1).
- Logit 2 (main engine) = H.
- Logit 3 (right engine) = −T − 2(Lg+1).

Because every logit is the same monotone tanh of the heuristic quantity, the argmax reproduces the heuristic's rules exactly:

- Fire main if hover > max(|angle|, 0.05).
- Otherwise fire right if angle < −0.05, or left if angle > 0.05.
- Otherwise do nothing.

**After touchdown:** the side engines are disabled. Main fires only if the lander is still falling fast. The lander then sits still, goes to sleep, and the episode ends with +100.

**Steering to the pad:** the hover target 0.55|x| keeps the lander aloft until it has centred over the pad, so it lands with |x| small.

I could not run or test this edit, so the reasoning above is the only check on it.

EDITS:
W1 row 0  1.6667 2 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 -0.02 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  3.3333 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 -0.005 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 -0.005 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 -1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0 0.75 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  0.426 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  -0.426 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  50 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 50 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0.65 0 -8 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 0 1 0
W3 row 1  0 1 0 -1
W3 row 2  0 -2 0 -2
W3 row 3  0 0 0 0
W3 row 4  0 0 0 0
W3 row 5  0 0 0 0
W3 row 6  0 0 0 0
W3 row 7  0 0 0 0
W3 row 8  0 0 0 0
W3 row 9  0 0 0 0
W3 row 10  0 0 0 0
W3 row 11  0 0 0 0
W3 row 12  0 0 0 0
W3 row 13  0 0 0 0
W3 row 14  0 0 0 0
W3 row 15  0 0 0 0
W3 row 16  0 0 0 0
W3 row 17  0 0 0 0
W3 row 18  0 0 0 0
W3 row 19  0 0 0 0
W3 row 20  0 0 0 0
W3 row 21  0 0 0 0
W3 row 22  0 0 0 0
W3 row 23  0 0 0 0
W3 row 24  0 0 0 0
W3 row 25  0 0 0 0
W3 row 26  0 0 0 0
W3 row 27  0 0 0 0
W3 row 28  0 0 0 0
W3 row 29  0 0 0 0
W3 row 30  0 0 0 0
W3 row 31  0 0 0 0
W3 row 32  0 0 0 0
W3 row 33  0 0 0 0
W3 row 34  0 0 0 0
W3 row 35  0 0 0 0
W3 row 36  0 0 0 0
W3 row 37  0 0 0 0
W3 row 38  0 0 0 0
W3 row 39  0 0 0 0
W3 row 40  0 0 0 0
W3 row 41  0 0 0 0
W3 row 42  0 0 0 0
W3 row 43  0 0 0 0
W3 row 44  0 0 0 0
W3 row 45  0 0 0 0
W3 row 46  0 0 0 0
W3 row 47  0 0 0 0
W3 row 48  0 0 0 0
W3 row 49  0 0 0 0
W3 row 50  0 0 0 0
W3 row 51  0 0 0 0
W3 row 52  0 0 0 0
W3 row 53  0 0 0 0
W3 row 54  0 0 0 0
W3 row 55  0 0 0 0
W3 row 56  0 0 0 0
W3 row 57  0 0 0 0
W3 row 58  0 0 0 0
W3 row 59  0 0 0 0
W3 row 60  0 0 0 0
W3 row 61  0 0 0 0
W3 row 62  0 0 0 0
W3 row 63  0 0 0 0
b3  0.2449 -2 0 -2
END_EDITS