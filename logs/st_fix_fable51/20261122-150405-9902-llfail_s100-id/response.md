DIAGNOSIS: Net learned to hover, not land: b3[2]=+0.083 is the largest bias, b3[0]=-0.078 the smallest, and W3 col 2 dominates, so action 0 is never chosen (0/1000 steps) while main fires 58% keeping vy≈-0.03; y only falls 1.4→0.64 in 1000 steps and x drifts to 0.48. No x steering.

## Why the current network fails

- **Output layer is biased toward "main engine" and against "do nothing".** `b3 = [-0.078, -0.007, 0.083, -0.014]`: action 0 has the lowest bias, action 2 the highest. Many h2 units push the same way (e.g. W3 rows 2, 3, 6, 11, 21, 27, 28, 32, 52: positive on column 2, negative on column 0). The result is visible in the action counts: action 0 was chosen **0 times** in 1000 steps; the main engine fired 578 times. The lander therefore never lets gravity take it down.
- **The vertical controller is a hover controller.** From t≈40 onward vy sits at about −0.03 (the trace shows vy between +0.02 and −0.07 for 950 steps) and y creeps from 1.1 to 0.64. At that rate the pad is ~30 000 steps away; the episode is truncated at 1000 with the legs never touching.
- **No useful lateral steering.** The initial push (vx=+0.58) is never cancelled with a deliberate tilt: side-engine actions 1 and 3 are fired almost equally often (212 vs 210), alternating step to step as jitter around angle≈0, so x drifts to +0.48 (outside the pad, obs |x|≤0.2) and only slowly wanders back.
- Net effect: −42.6 return, never a terminal state, zero successes.

## The fix: re-wire the MLP as the classic LunarLander heuristic controller

I repurpose 8 units of layer 1, 3 units of layer 2, and the output layer; every other hidden unit is made exactly silent (all incoming weights and bias 0 ⇒ tanh(0)=0, so its outgoing weights no longer matter).

Layer 1 (tanh of):
- u0 = (0.5·x + vx)/0.45 → 0.45·tanh(u0) is the target angle (0.5x+vx, softly clipped to ≈±0.45): tilt toward the pad and against the lateral velocity.
- u1 = 2x−0.6, u2 = −2x−0.6 → tanh(u1)+tanh(u2) is a bump at x=0; 0.55+0.512·(bump) ≈ 0.55·|x| = hover height target (stay higher when far from the pad).
- u3 = 0.5·y, u4 = 0.5·vy, u5 = 0.5·angle, u6 = ang_vel (kept in the near-linear range of tanh).
- u7 = 3·(legL+legR) → ≈1 when any leg touches.

Layer 2 (tanh of):
- z0 = 0.275 + 0.256·(t1+t2) − t3 − t4 ≈ 0.5·(hover_target − y) − 0.5·vy = **hover_todo**
- z1 = 0.225·t0 − t5 − t6 ≈ 0.5·(angle_target − angle) − ang_vel = **angle_todo**
- z2 = 2·t7 ≈ 0.96 when a leg is in contact.

Output logits (×10): `[0.5 + 10·z2, 10·z1, 10·z0, −10·z1]`. The argmax then reproduces the heuristic's decision rule exactly: fire main iff hover_todo > 0.05 and hover_todo > |angle_todo|; otherwise fire the left engine (action 1, which produces positive/CCW torque, checked against the source) iff angle_todo > 0.05, the right engine iff angle_todo < −0.05, else do nothing. Once a leg touches, logit 0 ≈ 10.1 exceeds any other logit (|10·tanh| < 10), so all engines stop, the legs absorb the touchdown and the body comes to rest and falls asleep → successful termination. The hover-height term keeps it aloft until x is near 0, so touchdown happens inside the pad; the vy target ≈ −(y+0.1) gives a soft (~0.5–0.75 m/s) landing.

EDITS:
W1 row 0  1.111 2.0 -2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.222 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0 0 0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0 0 0 0 1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 0 3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 0 3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 -0.6 -0.6 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0 0.225 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  0.256 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0.256 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  -1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  -1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 -1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6  0 -1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 7  0 0 2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0.275 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 0 10.0 0
W3 row 1  0 10.0 0 -10.0
W3 row 2  10.0 0 0 0
W3 row 3  0 0 0 0
b3  0.5 0 0 0
END_EDITS