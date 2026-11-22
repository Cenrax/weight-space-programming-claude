**DIAGNOSIS:** The net is a hover controller: the main-engine logit (b3[2]=+0.12, largest bias) is driven by vy through big W1 row-3 weights while altitude y (W1 row 1, |w|≤0.36) barely matters, so it fires whenever vy<0 and holds y≈1.0–1.2 for 1000 steps (578 burns), never descending; times out at −93.6.

## Why it fails

Look at the trace: from step 40 to step 999 the lander sits at y ≈ 1.02–1.18 with vy ≈ 0 ± 0.04, legs never touch, and the episode ends by truncation. The action counts (578 main burns, 218/204 side burns, never idle) say the same thing: the policy regulates vertical *velocity* to zero, not altitude. In the weights this shows as a strong vy pathway (W1 row 3 has many entries of magnitude 0.5–0.65 — units 1, 3, 4, 5, 8, 9, 13, 14, 28, 34, 42, 43, 53) feeding W3 column 2, plus the largest output bias b3[2] = +0.120, while the y input (W1 row 1) only reaches the hidden layer with weights ≤ 0.36. Consequently the "fire main" decision has essentially no altitude term: as soon as vy goes slightly negative the main engine fires, and the lander is stuck in a hovering local optimum (it learned to avoid the −100 crash but never the +100 landing). The horizontal control is also weak: with the initial vx = +0.58 it tilts only to ~0.28 rad and drifts out to x = 0.57 before slowly coming back, still hovering.

## The fix: rebuild the network as the classic LunarLander heuristic controller

I repurpose 9 first-layer units and 4 second-layer units and make every other unit output exactly 0 (zero incoming weights and zero bias ⇒ tanh(0)=0, so untouched W2/W3 entries from those units are inert).

Layer 1 (u = tanh(·)):
- u1 = tanh(1.25x + 2.5vx) → 0.4·u1 is a soft clip of the heuristic's angle target `clip(0.5x + vx, ±0.4)`
- u2 = tanh(angle), u3 = tanh(ang_vel), u4 = tanh(0.4y), u5 = tanh(0.5vy) (linear-regime copies)
- u6 = tanh(6.667x − 2), u7 = tanh(6.667x + 2) → hover target 0.25(u6−u7)+0.482 is a smooth V-well ≈ 0.55|x| (0 at the pad centre, ≈0.09 at the pad edge, saturating ≈0.48 far out)
- u8 = tanh(20·legL + 20·legR − 10) = −1 in the air, +1 once any leg touches (exactly ±1 in float32)

Layer 2 (k = 4 gain, G = 10 gate):
- unit 0 = tanh(4·hover_todo − 10(u8+1)), hover_todo = 0.5(hover_targ − y) − 0.5vy → equals tanh(4·hover_todo) in the air, exactly −1 on the ground
- unit 1 = tanh(−2vy + 10(u8−1)) → −1 in the air, tanh(−2vy) after leg contact (the heuristic's "only cushion the fall" override)
- unit 2 = tanh(4·angle_todo − 10(u8+1)), angle_todo = 0.5(angle_targ − angle) − ang_vel; unit 3 is the same with the opposite sign. Both are exactly −1 on the ground (no side burns after touchdown, so the lander settles and goes to sleep).

Output: logit0 = 1 + tanh(0.2), logit1 = 1 + unit2, logit2 = 2 + unit0 + unit1, logit3 = 1 + unit3. Because tanh is monotone, the argmax reproduces the heuristic's rule exactly: fire main iff hover_todo > |angle_todo| and hover_todo > 0.05; else fire left (1) if angle_todo > 0.05, right (3) if angle_todo < −0.05, else idle. On the ground logits 1 and 3 become exactly 0 and main fires only while vy < −0.1, so once the lander rests nothing fires and the episode terminates with +100. Signs were checked against the source: action 1 applies the side impulse at (+0.4, +0.47) pushing −x, giving positive torque (angle increases), and a positive angle makes the main engine push −x, so angle_targ = 0.5x + vx steers back to x = 0 and cancels vx.

EDITS:
W1 row 0  0 1.25 0 0 0 0 6.667 6.667 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0 0.4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  0 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 0 0 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 0 0 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 0 -2 2 -10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  0 0 0.8 -0.8 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 0 -2 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 0 -4 4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  -5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  -4 -4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6  0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 7  -0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 8  -10 10 -10 -10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  -9.036 -10 -10 -10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 0 1 0
W3 row 1  0 0 1 0
W3 row 2  0 1 0 0
W3 row 3  0 0 0 1
b3  1.1974 1 2 1
END_EDITS