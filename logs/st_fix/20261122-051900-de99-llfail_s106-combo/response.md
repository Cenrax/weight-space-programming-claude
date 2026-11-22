DIAGNOSIS: Action 0 (no engine) never wins the argmax: b3[0]=-0.098 and W3's column 0 is weak. The lander must fire an engine every step, and main fires 58% of the time, which roughly cancels gravity. It hovers at y≈0.85–1.1 off-pad (x≈0.4–0.6) until timeout.

## Why it fails

**The trace shows a hover, not a landing.**
- Action counts are 1: 209, 2: 582, 3: 209. Action 0 is never chosen.
- The output layer favours the engines. b3 = (-0.098, 0.004, 0.101, -0.031), so "do nothing" starts about 0.2 below "main". W3's column 0 is small (|w| ≤ 0.18) and is not organised to beat the other three columns.
- So every step some engine fires. Firing main about 58% of the time gives an average thrust close to gravity.
- From t≈40 onward, vy stays at about 0 while y creeps down only from 1.12 to 0.85 over 950 steps.

**There is no working pull toward x=0.**
- The initial push sends the lander to x≈0.64.
- The angle stays tiny (|angle| < 0.05 after t≈150). The side engines only damp rotation; they never tilt the craft to push it back toward the pad.
- Shaping rewards for velocity and angle keep cancelling out, the time limit hits, and the return is -65.7.

## Fix

I replace the policy with an exact network encoding of Gymnasium's own `heuristic()` lander:

- A = 0.5·(clip(0.5x + vx, ±0.4) − angle) − ang_vel
- H = 0.5·(0.55|x| − y) − 0.5·vy
- Fire main if H > |A| and H > 0.05. Otherwise fire right (3) if A < −0.05, or left (1) if A > 0.05. Otherwise do nothing.
- On leg contact, side engines are disabled.

This decision rule is exactly the argmax of four logits: logit0 = 0.05, logit1 = A, logit2 = H, logit3 = −A.

**Layer 1** (all other units are zeroed, so they output exactly 0):
- u0 = tanh(1.25x + 2.5vx). This is the soft clip: 0.4·u0 ≈ clip(0.5x + vx, ±0.4).
- u1 = tanh(0.2·(−0.5·angle − ang_vel)). This is near-linear.
- u2 = tanh(0.2·(−0.5y − 0.5vy)). This is near-linear.
- u3 = tanh(5·legL + 5·legR − 2.5). This is a contact flag.
- u4–u13 are tanh steps at ±0.1, ±0.3, …, ±0.9 with slope 8. They build |x| ≈ 1 + 0.1·Σ tanh(...).

**Layer 2:**
- v0 = tanh(A), from 0.2·u0 + 5·u1.
- v1 = tanh(H), from 5·u2 + 0.275 + 0.0275·Σ steps.
- v2 = tanh(5·u3), the saturated leg gate.
- Squashing both A and H with the same odd, monotone tanh keeps every comparison intact, including H > |A|.

**Output:**
- logit1 = v0 − 2.5(v2 + 1)
- logit3 = −v0 − 2.5(v2 + 1)
- logit2 = v1 − 0.025(v2 + 1)
- logit0 = 0.05
- With no leg contact the gate terms are about 0. With a leg down, the side engines get −5 and main gets −0.05, so once settled the lander stays quiet and can fall asleep.
- All other W3 rows are zeroed.

EDITS:
W1 row 0 1.25 0 0 0 8 8 8 8 8 -8 -8 -8 -8 -8 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1 0 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3 0 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5 0 -0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1 0 0 0 -2.5 -0.8 -2.4 -4.0 -5.6 -7.2 -0.8 -2.4 -4.0 -5.6 -7.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0.2
W2[1,0] = 5
W2[2,0] = 0
W2[3,0] = 0
W2[4,0] = 0
W2[5,0] = 0
W2[6,0] = 0
W2[7,0] = 0
W2[8,0] = 0
W2[9,0] = 0
W2[10,0] = 0
W2[11,0] = 0
W2[12,0] = 0
W2[13,0] = 0
W2[0,1] = 0
W2[1,1] = 0
W2[2,1] = 5
W2[3,1] = 0
W2[4,1] = 0.0275
W2[5,1] = 0.0275
W2[6,1] = 0.0275
W2[7,1] = 0.0275
W2[8,1] = 0.0275
W2[9,1] = 0.0275
W2[10,1] = 0.0275
W2[11,1] = 0.0275
W2[12,1] = 0.0275
W2[13,1] = 0.0275
W2[0,2] = 0
W2[1,2] = 0
W2[2,2] = 0
W2[3,2] = 5
W2[4,2] = 0
W2[5,2] = 0
W2[6,2] = 0
W2[7,2] = 0
W2[8,2] = 0
W2[9,2] = 0
W2[10,2] = 0
W2[11,2] = 0
W2[12,2] = 0
W2[13,2] = 0
b2[0] = 0
b2[1] = 0.275
b2[2] = 0
W3 row 0 0 1 0 -1
W3 row 1 0 0 1 0
W3 row 2 0 -2.5 -0.025 -2.5
W3 row 3 0 0 0 0
W3 row 4 0 0 0 0
W3 row 5 0 0 0 0
W3 row 6 0 0 0 0
W3 row 7 0 0 0 0
W3 row 8 0 0 0 0
W3 row 9 0 0 0 0
W3 row 10 0 0 0 0
W3 row 11 0 0 0 0
W3 row 12 0 0 0 0
W3 row 13 0 0 0 0
W3 row 14 0 0 0 0
W3 row 15 0 0 0 0
W3 row 16 0 0 0 0
W3 row 17 0 0 0 0
W3 row 18 0 0 0 0
W3 row 19 0 0 0 0
W3 row 20 0 0 0 0
W3 row 21 0 0 0 0
W3 row 22 0 0 0 0
W3 row 23 0 0 0 0
W3 row 24 0 0 0 0
W3 row 25 0 0 0 0
W3 row 26 0 0 0 0
W3 row 27 0 0 0 0
W3 row 28 0 0 0 0
W3 row 29 0 0 0 0
W3 row 30 0 0 0 0
W3 row 31 0 0 0 0
W3 row 32 0 0 0 0
W3 row 33 0 0 0 0
W3 row 34 0 0 0 0
W3 row 35 0 0 0 0
W3 row 36 0 0 0 0
W3 row 37 0 0 0 0
W3 row 38 0 0 0 0
W3 row 39 0 0 0 0
W3 row 40 0 0 0 0
W3 row 41 0 0 0 0
W3 row 42 0 0 0 0
W3 row 43 0 0 0 0
W3 row 44 0 0 0 0
W3 row 45 0 0 0 0
W3 row 46 0 0 0 0
W3 row 47 0 0 0 0
W3 row 48 0 0 0 0
W3 row 49 0 0 0 0
W3 row 50 0 0 0 0
W3 row 51 0 0 0 0
W3 row 52 0 0 0 0
W3 row 53 0 0 0 0
W3 row 54 0 0 0 0
W3 row 55 0 0 0 0
W3 row 56 0 0 0 0
W3 row 57 0 0 0 0
W3 row 58 0 0 0 0
W3 row 59 0 0 0 0
W3 row 60 0 0 0 0
W3 row 61 0 0 0 0
W3 row 62 0 0 0 0
W3 row 63 0 0 0 0
W3 row 64 0 0 0 0
W3 row 65 0 0 0 0
W3 row 66 0 0 0 0
W3 row 67 0 0 0 0
W3 row 68 0 0 0 0
W3 row 69 0 0 0 0
W3 row 70 0 0 0 0
W3 row 71 0 0 0 0
b3 0.05 -2.5 -0.025 -2.5
END_EDITS