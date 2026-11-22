DIAGNOSIS: The policy never descends. Its main-engine logit acts as a vertical-speed regulator that drives vy to 0 at any altitude, since altitude y barely enters the network. So it hovers near y≈1.05–1.17 for 1000 steps, drifting off the pad, and is truncated.

## Why it fails

The trace shows the problem directly. After about step 40 the lander stops descending: vy stays near 0, roughly ±0.03, and y sits between 1.02 and 1.18 for the remaining ~950 steps. It never touches the ground (legs are always 0 0). Action 2 (main engine) is chosen 578 times, which is about the duty cycle needed to cancel gravity exactly.

The weights show why:

- **Main engine tracks vy, not altitude.** The vy input (W1 row 3) has the largest first-layer weights, around ±0.4 to 0.65 over many units. The altitude input y (W1 row 1) has small weights, mostly |w| < 0.2. The main-engine logit therefore behaves like "fire whenever vy < ~0", a hover regulator with no term that requires descent when high.
- **Bias toward firing.** b3[2] = +0.12 favours the main engine, which reinforces the hover.
- **Off-pad drift.** Horizontal control is weak. The craft drifts to x≈0.57 (outside the pad, which is |x| ≤ 0.2) and only slowly creeps back. It ends at x≈0.08 but is still at y≈1.18 when time runs out.

The result is a perpetual hover, shaping penalties of about -94, and no landing.

## The fix

I rebuilt the network so it implements Gymnasium's reference heuristic lander, which reliably lands on the pad.

**Reference controller:**
- angle_targ = clip(0.5x + vx, ±0.4)
- angle_todo = 0.5(angle_targ − angle) − ang_vel
- hover_todo = 0.275|x| − 0.5y − 0.5vy
- With leg contact, side engines are off and hover_todo ≈ −0.5vy.
- Action rule:
  - Main engine (2) if hover_todo > |angle_todo| and hover_todo > 0.05.
  - Otherwise action 3 if angle_todo < −0.05, or action 1 if angle_todo > 0.05.
  - Otherwise do nothing.

**Layer 1.** All 8 rows of W1 and b1 are replaced, so units 12–71 output exactly 0.
- **h1[0]** = tanh(1.25x + 2.5vx). This makes 0.4·h1[0] a soft-clipped angle_targ.
- **h1[1]** = tanh(0.1(−0.5·angle − ang_vel)). This is in the near-linear range.
- **h1[2]** = tanh(0.1(−0.5y − 0.5vy)). Also near-linear.
- **h1[3]** = tanh(2(legL + legR)), a leg-contact flag.
- **h1[4..11]** are ± step pairs tanh(±8x − 8c) with c ∈ {.125, .375, .625, .875}. With bias 0.97, |x| ≈ 0.125·Σu + 0.97 (about 0.03 / 0.22 / 0.47 / 0.94 at x = 0 / .25 / .5 / 1).

**Layer 2.** Rows 0–11 of W2 and b2 are replaced; all other h2 units are 0.
- **h2[0] = tanh(angle_todo)**, built as 0.2·h1[0] + 10·h1[1].
- **h2[1] = tanh(hover_todo − 0.05·legs)**, built as 10·h1[2] + 0.034375·Σ|x|-units + 0.26675. The leg term keeps the engine from firing on the ground unless the lander is still descending.
- **h2[2] = tanh(2·h1[3])**, the leg flag.

**Output layer.** The logits are:
- logit0 = 0.05
- logit1 = A − 3L
- logit2 = H
- logit3 = −A − 3L

Here A = h2[0], H = h2[1] and L = h2[2]. tanh is odd and monotone, so H > |A| exactly when hover_todo > |angle_todo|. The argmax therefore reproduces the heuristic's decision rule exactly; tanh(0.05) ≈ 0.05 serves as the threshold. With leg contact, the side engines are suppressed and the craft does nothing until the body sleeps, which counts as a successful landing.

I have not been able to run this network, so the expected success rate comes from the reference heuristic's known behaviour, not from testing this edit.

EDITS:
W1 row 0 1.25 0 0 0 8 8 8 8 -8 -8 -8 -8 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1 0 0 0 0 -1 -3 -5 -7 -1 -3 -5 -7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0 0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3 0 -0.05 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4 0 0.034375 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5 0 0.034375 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6 0 0.034375 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 7 0 0.034375 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 8 0 0.034375 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 9 0 0.034375 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 10 0 0.034375 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 11 0 0.034375 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2 0 0.26675 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0 0 1 0 -1
W3 row 1 0 0 1 0
W3 row 2 0 -3 0 -3
b3 0.05 0 0 0
END_EDITS