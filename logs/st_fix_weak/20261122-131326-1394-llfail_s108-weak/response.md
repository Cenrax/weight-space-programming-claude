DIAGNOSIS: The net never commits to a descent. It fires main about 72% of the time, which with the 20%-weaker engine is the duty cycle that just cancels gravity. It hovers at y≈0.65–0.85 off-pad, drifts to x≈0.73, creeps back slowly, and times out at x=0.28 without touching down.

**Why it fails (from the trace and weights)**

- **No descent.**
  - From about t=150 to t=999, y only falls from 0.83 to 0.65, with vy oscillating around 0.
  - Main is chosen 723 times out of 1000.
  - With MAIN_ENGINE_POWER=10.4, the main impulse is about 1.39 per step against a gravity impulse of about 0.99 per step (mass ≈ 4.96). Thrust/weight is therefore about 1.4, so firing main about 71% of the time holds altitude.
  - The net's main/no-main switching acts like a "keep vy ≈ 0" regulator rather than a descent schedule. Its height dependence (W1 row 1 is small: |w| ≲ 0.3, versus the vy weights in W1 row 3 up to 0.75) is far too weak to make it go down.
  - The output layer also favours main: b3[2]=+0.103 is the largest output bias, and many h2 units (7, 15, 38, 41, 47, 60) push logit 2 up.
- **Poor lateral control.**
  - At t=0–30 the lander has vx≈+0.6 but keeps firing main (action 2) instead of tilting to brake. It drifts to x≈0.73, far outside the pad (|x|≤0.2).
  - Afterwards it corrects x only at about 0.001 per step. It never receives leg contact, so it never gets the landing bonus or comes to rest.

**The fix: replace the policy with a hand-built heuristic lander, implemented exactly in the 8-64-64-4 tanh net**

Layer 1 (only units 0–5 are used; every other unit has zero weights and bias, so its output is exactly 0):

| Unit | Formula | Meaning |
|---|---|---|
| h0 | tanh(1.25x + 2.5vx) | angle_targ ≈ 0.4·h0, a soft clip of 0.5x + vx to ±0.4 |
| h1 | tanh(0.1·(−0.5·angle − angvel)) | linear (small-gain) angle term |
| h2 | tanh(0.1·(−0.25y − 0.5vy)) | linear hover term |
| h3, h4 | tanh(3x ± 1.2) | their difference forms an even bump, giving ≈0.2|x| (stay higher while far off-centre) |
| h5 | tanh(5·legL + 5·legR − 2.5) | leg-contact flag |

These give:
- angle_todo = 0.2·h0 + 10·h1
- hover_todo = 10·h2 + 0.1834 − 0.11·h3 + 0.11·h4

**Gentler descent for the weak engine.** The y gain is halved compared with the stock heuristic. Main fires when vy < 0.5·(0.8|x| − y) − 0.1. The required braking stays below the roughly 4 m/s² net deceleration available, and touchdown speed is about 0.75 m/s.

Layer 2 (units 0–4) are sharp comparators with gain 100. Leg contact adds −200·(h5 + 0.9866), which forces all of them to −1 on contact.
- A = sign(hover − angle)
- B = sign(hover + angle)
- C = sign(hover − 0.05)
- D = sign(−angle − 0.05)
- E = sign(angle − 0.05)

Other h2 units get zero input and zero bias, so they output 0.

Output layer:
- logit0 = 2
- logit2 = A + B + C, which is 3 only if all three conditions hold, otherwise ≤ 1
- logit3 = 2 + 0.5·D
- logit1 = 2 + 0.5·E

This reproduces the rule: fire main if hover > |angle| and hover > 0.05; else right engine if angle < −0.05; else left engine if angle > 0.05; else do nothing. On leg contact it does nothing, so the lander settles and goes to sleep.

I have not run this; the descent-profile numbers above come from hand calculations of thrust and mass.

EDITS:
W1 row 0  1.25 0 0 3 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.025 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 1.2 -1.2 -2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  -20 20 0 -20 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  -1000 1000 0 -1000 1000 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  1000 1000 1000 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  -11 -11 -11 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  11 11 11 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  -200 -200 -200 -200 -200 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  -178.98 -178.98 -183.98 -202.32 -202.32 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 0 1 0
W3 row 1  0 0 1 0
W3 row 2  0 0 1 0
W3 row 3  0 0 0 0.5
W3 row 4  0 0.5 0 0
b3  2 2 0 2
END_EDITS