**DIAGNOSIS:** Policy only regulates vertical speed: hidden layer is dominated by vy (W1 row 3) and main-engine bias b3[2] is largest, so it hovers (vy≈−0.03, y drops 1.4→0.69 in 1000 steps); x/vx barely influence side engines (212 vs 208 near-random), so it drifts to x≈0.66 and never lands.

## Why the current network fails

- **It hovers instead of descending.** In the trace vy stays in [−0.07, +0.02] for all 1000 steps while y creeps from 1.40 to 0.69. Action 2 (main engine, 580/1000 steps) is chosen essentially whenever vy < ≈ −0.03 (t=220 vy=−0.073→2, t=290 vy=+0.006→1). This is a vy-thermostat: the largest first-layer weights are all in W1 row 3 (vy: −0.675, 0.597, 0.579, 0.567, −0.590 …), the y row (row 1) is small, and b3[2]=0.105 is the largest output bias, so altitude never changes the decision and the descent rate is pinned near zero.
- **No horizontal control.** The x row (row 0) and vx row (row 2) are small and incoherent, and the side-engine outputs (W3 columns 1 and 3) are driven by angle/ang-vel units with mixed signs; actions 1 and 3 are picked nearly equally (212/208) and cancel. With initial vx=+0.58 the lander should tilt to ≈+0.4 rad and brake with the main engine; instead vx stays ≈+0.6 for 50 steps and x drifts to 0.66 (pad is |x|≤0.2).
- Result: time-limit truncation at y≈0.69, off the pad, return −46.

## The fix: implement the known PD landing heuristic in the network

I repurpose 8 hidden units of layer 1 as features (all other layer-1 units get zero weights and zero bias so they output exactly 0, which makes their W2 rows irrelevant), 3 units of layer 2 as the controller quantities, and set W3/b3 so the argmax reproduces the heuristic decision rule.

Layer 1 (tanh, near-linear where a small gain is used):
- u0 = tanh(1.25x + 2.5vx) → soft clip of the target angle: angle_targ ≈ 0.4·u0 ≈ clip(0.5x+vx, ±0.4)
- u1 = tanh(angle), u2 = tanh(ang_vel)
- u3 = tanh(2x+1), u4 = tanh(1−2x) → 0.3808 − 0.25(u3+u4) ≈ 0.5·0.55·|x| (hover-altitude target)
- u5 = tanh(0.5y), u6 = tanh(0.5vy)
- u7 = tanh(3·legL + 3·legR) ≈ 1 when any leg touches

Layer 2:
- A = tanh(0.2u0 − 0.5u1 − u2) ≈ angle_todo = 0.5(angle_targ − angle) − ang_vel
- H = tanh(0.3808 − 0.25u3 − 0.25u4 − u5 − u6) ≈ hover_todo = 0.5(hover_targ − y) − 0.5vy
- L = tanh(3u7) ≈ leg contact

Output: logit0 = 0; logit1 = 10A − 0.5 − 5L; logit2 = 10H − 0.5 − 0.5L; logit3 = −10A − 0.5 − 5L.
Argmax then gives: main engine iff H > |A| and H > 0.05; else left/right engine iff angle_todo > +0.05 / < −0.05; else nothing — exactly the heuristic rule (tanh is monotone so comparisons are preserved). Sign check: action 1 applies a leftward impulse above the centre → positive (CCW) torque → increases angle, so A>0 → action 1 is right; a positive angle makes the main engine push left, so x>0 → positive angle target is right. Once a leg touches, L≈1 removes the side engines (−5) and raises the main-engine threshold (−0.5) so the lander settles with action 0 and Box2D puts it to sleep (+100), while still allowing a braking burst if it is still falling fast (vy ≲ −0.15).

EDITS:
W1 row 0  1.25 0 0 2 -2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  -0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6  0 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 7  0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0.3808 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 10 0 -10
W3 row 1  0 0 10 0
W3 row 2  0 -5 -0.5 -5
b3  0 -0.5 -0.5 -0.5
END_EDITS