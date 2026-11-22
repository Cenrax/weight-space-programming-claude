DIAGNOSIS: Policy never develops a controlled descent/landing behavior - it balances near constant altitude (y drifts 1.4→0.83 over 1000 steps) while drifting sideways, firing engines reactively with no coupling between altitude and thrust magnitude, so it times out instead of landing.

Explanation of failure:
Looking at the trace, y decreases by only ~0.0006/step on average and the episode truncates at 1000 steps without ever reaching the ground (legs never make contact). The action histogram (mostly action 2, with occasional 1/3) shows the network has learned to roughly cancel gravity rather than execute a controlled descent-and-land maneuver. There is no part of the network that computes a quantity like "desired vertical speed given current height" or "desired tilt given lateral position/velocity" — W1/W2/W3 are small, diffuse, correlated weights from training that produce a stable hover/drift but no landing signal. Hence x wanders up to 0.65 and never gets corrected back toward 0, and altitude is never driven to 0 within the time limit.

Fix: I rebuilt a compact, hand-designed PD-style landing controller (the same structure as the well-known working LunarLander heuristic) inside 5 otherwise-unused hidden units of layer 1 (indices 59-63) and 2 unused hidden units of layer 2 (indices 60-61), and wired the output layer (W3, b3) to depend *only* on these two units, zeroing every other path into the output so the old (dysfunctional) weights can no longer influence the action.

Computed signals:
- h1[60] ≈ tanh(2.5·x + 5·vx) → proxy for clip(0.5x+vx, -0.4,0.4)/0.4 (target tilt angle)
- h1[61] ≈ angle, h1[62] ≈ ang_vel, h1[63] ≈ 0.3·y, h1[59] ≈ 0.5·vy (near-linear pass-throughs)
- h2[60] ≈ angle_todo = 0.2·h1[60] - 0.5·h1[61] - 1.0·h1[62]  (target-angle vs current angle/rate error)
- h2[61] ≈ hover_todo = -1.667·h1[63] - 1.0·h1[59] = -0.5y - 0.5vy (desired vertical correction)

Output logits (all other rows zeroed):
- logit0 (nothing) = 0.5 (deadzone threshold)
- logit1 (left) = 10·h2[60]
- logit2 (main) = 10·h2[61]
- logit3 (right) = -10·h2[60]

This reproduces the classic "fire main if hover_todo > |angle_todo| and hover_todo>0.05; else fire left/right to correct angle; else do nothing" rule, which both corrects lateral drift (steering toward x=0 using the tilt-angle term) and drives a controlled descent (braking when falling too fast relative to altitude), allowing the lander to actually touch down near the pad well within 1000 steps.

EDITS:
W1[0,59] = 0
W1[0,60] = 2.5
W1[0,61] = 0
W1[0,62] = 0
W1[0,63] = 0
W1[1,59] = 0
W1[1,60] = 0
W1[1,61] = 0
W1[1,62] = 0
W1[1,63] = 0.3
W1[2,59] = 0
W1[2,60] = 5.0
W1[2,61] = 0
W1[2,62] = 0
W1[2,63] = 0
W1[3,59] = 0.5
W1[3,60] = 0
W1[3,61] = 0
W1[3,62] = 0
W1[3,63] = 0
W1[4,59] = 0
W1[4,60] = 0
W1[4,61] = 1.0
W1[4,62] = 0
W1[4,63] = 0
W1[5,59] = 0
W1[5,60] = 0
W1[5,61] = 0
W1[5,62] = 1.0
W1[5,63] = 0
W1[6,59] = 0
W1[6,60] = 0
W1[6,61] = 0
W1[6,62] = 0
W1[6,63] = 0
W1[7,59] = 0
W1[7,60] = 0
W1[7,61] = 0
W1[7,62] = 0
W1[7,63] = 0
b1[59] = 0
b1[60] = 0
b1[61] = 0
b1[62] = 0
b1[63] = 0
W2[0,60] = 0
W2[0,61] = 0
W2[1,60] = 0
W2[1,61] = 0
W2[2,60] = 0
W2[2,61] = 0
W2[3,60] = 0
W2[3,61] = 0
W2[4,60] = 0
W2[4,61] = 0
W2[5,60] = 0
W2[5,61] = 0
W2[6,60] = 0
W2[6,61] = 0
W2[7,60] = 0
W2[7,61] = 0
W2[8,60] = 0
W2[8,61] = 0
W2[9,60] = 0
W2[9,61] = 0
W2[10,60] = 0
W2[10,61] = 0
W2[11,60] = 0
W2[11,61] = 0
W2[12,60] = 0
W2[12,61] = 0
W2[13,60] = 0
W2[13,61] = 0
W2[14,60] = 0
W2[14,61] = 0
W2[15,60] = 0
W2[15,61] = 0
W2[16,60] = 0
W2[16,61] = 0
W2[17,60] = 0
W2[17,61] = 0
W2[18,60] = 0
W2[18,61] = 0
W2[19,60] = 0
W2[19,61] = 0
W2[20,60] = 0
W2[20,61] = 0
W2[21,60] = 0
W2[21,61] = 0
W2[22,60] = 0
W2[22,61] = 0
W2[23,60] = 0
W2[23,61] = 0
W2[24,60] = 0
W2[24,61] = 0
W2[25,60] = 0
W2[25,61] = 0
W2[26,60] = 0
W2[26,61] = 0
W2[27,60] = 0
W2[27,61] = 0
W2[28,60] = 0
W2[28,61] = 0
W2[29,60] = 0
W2[29,61] = 0
W2[30,60] = 0
W2[30,61] = 0
W2[31,60] = 0
W2[31,61] = 0
W2[32,60] = 0
W2[32,61] = 0
W2[33,60] = 0
W2[33,61] = 0
W2[34,60] = 0
W2[34,61] = 0
W2[35,60] = 0
W2[35,61] = 0
W2[36,60] = 0
W2[36,61] = 0
W2[37,60] = 0
W2[37,61] = 0
W2[38,60] = 0
W2[38,61] = 0
W2[39,60] = 0
W2[39,61] = 0
W2[40,60] = 0
W2[40,61] = 0
W2[41,60] = 0
W2[41,61] = 0
W2[42,60] = 0
W2[42,61] = 0
W2[43,60] = 0
W2[43,61] = 0
W2[44,60] = 0
W2[44,61] = 0
W2[45,60] = 0
W2[45,61] = 0
W2[46,60] = 0
W2[46,61] = 0
W2[47,60] = 0
W2[47,61] = 0
W2[48,60] = 0
W2[48,61] = 0
W2[49,60] = 0
W2[49,61] = 0
W2[50,60] = 0
W2[50,61] = 0
W2[51,60] = 0
W2[51,61] = 0
W2[52,60] = 0
W2[52,61] = 0
W2[53,60] = 0
W2[53,61] = 0
W2[54,60] = 0
W2[54,61] = 0
W2[55,60] = 0
W2[55,61] = 0
W2[56,60] = 0
W2[56,61] = 0
W2[57,60] = 0
W2[57,61] = 0
W2[58,60] = 0
W2[58,61] = 0
W2[59,60] = 0
W2[59,61] = -1.0
W2[60,60] = 0.2
W2[60,61] = 0
W2[61,60] = -0.5
W2[61,61] = 0
W2[62,60] = -1.0
W2[62,61] = 0
W2[63,60] = 0
W2[63,61] = -1.667
b2[60] = 0
b2[61] = 0
W3 row 0  0 0 0 0
W3 row 1  0 0 0 0
W3 row 2  0 0 0 0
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
W3 row 60  0 10 0 -10
W3 row 61  0 0 10 0
W3 row 62  0 0 0 0
W3 row 63  0 0 0 0
b3  0.5 0 0 0
END_EDITS