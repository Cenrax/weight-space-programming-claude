DIAGNOSIS: Logit 2 dominates almost everywhere, so the net fires the main engine nonstop (119/122 steps) and has no working lateral or descent control. With vx>0 it tilted the wrong way, sped up to the right and flew off the right edge (x≥1) under the weaker engine.

## Why it fails

**What the trace shows.** The policy chose action 2 on 119 of 122 steps.
- At the start, the lander drifts right with vx=+0.58.
- The angle goes *negative* (−0.16 by t=30). A negative angle points the main thrust toward +x, which is the wrong direction for a rightward drift.
- As a result vx grows from 0.58 to 0.97, and x runs out to 1.0, which terminates the episode with −100.

**Why the engine is always on.** The output bias b3[2]=+0.104 is the largest output bias. On top of that, many hidden-2 units feed logit 2 positively (rows 0, 2, 4, 8, 20, 21, 22, 44 of W3 have +0.18 to +0.26 in column 2). Together these keep the main engine on regardless of state.

**Why it still sinks and cannot steer.** With MAIN_ENGINE_POWER cut to 10.4, thrust-to-weight is only about 1.4. Even with constant burning, vy stays around −0.2 to −0.5. The policy apparently relied on bursts of the stronger engine, and it has no functioning angle-tracking loop to correct the drift.

## The fix

I overwrite a small sub-circuit so the network computes a re-tuned version of the classic LunarLander heuristic. Every tanh is kept in its near-linear range, except where saturation is useful as a clip.

**Layer 1 (units 0–5):**
- U0 = tanh((0.5x + vx)/0.4). The target angle is 0.4·U0, so the tanh acts as the ±0.4 clip.
- U1 = tanh(−0.05·angle − 0.1·angvel), which is about 0.1·(−0.5·angle − angvel).
- U2 = tanh(−0.02·y − 0.05·vy), which is about 0.1·(−0.2y − 0.5vy).
- U3 = tanh(5x − 1) and U4 = tanh(−5x − 1). These are soft "off-pad" detectors. They raise the hover target height when |x| ≳ 0.2, so the lander does not land outside the flags.
- U5 = tanh(2·(legL + legR)), a leg-contact flag.

**Layer 2 (units 0–2):**
- V0 = tanh(0.1·angle_todo), where angle_todo = 0.5·(angle_targ − angle) − angvel.
- V1 = tanh(0.1·hover_todo), where hover_todo = 0.2·(T − y) − 0.5·vy and T = 0.2·(U3 + U4 + 2).
- V2 is the leg flag passed through.

**Output logits:**
- L0 = 0.05
- L1 = angle_todo
- L3 = −angle_todo
- L2 = hover_todo
- L1, L2 and L3 each get −5·V2, so all engines cut off once a leg touches.

Taking the argmax reproduces the heuristic exactly:
- Fire the main engine if hover_todo > max(0.05, |angle_todo|).
- Otherwise fire the side engine that reduces the angle error, if that error exceeds 0.05.
- Otherwise do nothing.

**Descent tuning for the weaker engine.** The y-gain is reduced from 0.5 to 0.2. The resulting target descent speed is about 0.45·h + 0.6 m/s. Holding that profile needs about 2 m/s² of deceleration, which is within the roughly 4 m/s² net the weakened engine provides. Touchdown speed is about 0.5 m/s, and a descent takes about 5 s.

All other paths into the three used layer-2 units, and all other W3 rows, are zeroed, so the rest of the old network has no effect.

EDITS:
W1[0,0] = 1.25
W1[1,0] = 0
W1[2,0] = 2.5
W1[3,0] = 0
W1[4,0] = 0
W1[5,0] = 0
W1[6,0] = 0
W1[7,0] = 0
W1[0,1] = 0
W1[1,1] = 0
W1[2,1] = 0
W1[3,1] = 0
W1[4,1] = -0.05
W1[5,1] = -0.1
W1[6,1] = 0
W1[7,1] = 0
W1[0,2] = 0
W1[1,2] = -0.02
W1[2,2] = 0
W1[3,2] = -0.05
W1[4,2] = 0
W1[5,2] = 0
W1[6,2] = 0
W1[7,2] = 0
W1[0,3] = 5
W1[1,3] = 0
W1[2,3] = 0
W1[3,3] = 0
W1[4,3] = 0
W1[5,3] = 0
W1[6,3] = 0
W1[7,3] = 0
W1[0,4] = -5
W1[1,4] = 0
W1[2,4] = 0
W1[3,4] = 0
W1[4,4] = 0
W1[5,4] = 0
W1[6,4] = 0
W1[7,4] = 0
W1[0,5] = 0
W1[1,5] = 0
W1[2,5] = 0
W1[3,5] = 0
W1[4,5] = 0
W1[5,5] = 0
W1[6,5] = 2
W1[7,5] = 2
b1[0] = 0
b1[1] = 0
b1[2] = 0
b1[3] = -1
b1[4] = -1
b1[5] = 0
W2[0,0] = 0.02
W2[0,1] = 0
W2[0,2] = 0
W2[1,0] = 1.0
W2[1,1] = 0
W2[1,2] = 0
W2[2,0] = 0
W2[2,1] = 1.0
W2[2,2] = 0
W2[3,0] = 0
W2[3,1] = 0.004
W2[3,2] = 0
W2[4,0] = 0
W2[4,1] = 0.004
W2[4,2] = 0
W2[5,0] = 0
W2[5,1] = 0
W2[5,2] = 2.0
W2[6,0] = 0
W2[6,1] = 0
W2[6,2] = 0
W2[7,0] = 0
W2[7,1] = 0
W2[7,2] = 0
W2[8,0] = 0
W2[8,1] = 0
W2[8,2] = 0
W2[9,0] = 0
W2[9,1] = 0
W2[9,2] = 0
W2[10,0] = 0
W2[10,1] = 0
W2[10,2] = 0
W2[11,0] = 0
W2[11,1] = 0
W2[11,2] = 0
W2[12,0] = 0
W2[12,1] = 0
W2[12,2] = 0
W2[13,0] = 0
W2[13,1] = 0
W2[13,2] = 0
W2[14,0] = 0
W2[14,1] = 0
W2[14,2] = 0
W2[15,0] = 0
W2[15,1] = 0
W2[15,2] = 0
W2[16,0] = 0
W2[16,1] = 0
W2[16,2] = 0
W2[17,0] = 0
W2[17,1] = 0
W2[17,2] = 0
W2[18,0] = 0
W2[18,1] = 0
W2[18,2] = 0
W2[19,0] = 0
W2[19,1] = 0
W2[19,2] = 0
W2[20,0] = 0
W2[20,1] = 0
W2[20,2] = 0
W2[21,0] = 0
W2[21,1] = 0
W2[21,2] = 0
W2[22,0] = 0
W2[22,1] = 0
W2[22,2] = 0
W2[23,0] = 0
W2[23,1] = 0
W2[23,2] = 0
W2[24,0] = 0
W2[24,1] = 0
W2[24,2] = 0
W2[25,0] = 0
W2[25,1] = 0
W2[25,2] = 0
W2[26,0] = 0
W2[26,1] = 0
W2[26,2] = 0
W2[27,0] = 0
W2[27,1] = 0
W2[27,2] = 0
W2[28,0] = 0
W2[28,1] = 0
W2[28,2] = 0
W2[29,0] = 0
W2[29,1] = 0
W2[29,2] = 0
W2[30,0] = 0
W2[30,1] = 0
W2[30,2] = 0
W2[31,0] = 0
W2[31,1] = 0
W2[31,2] = 0
W2[32,0] = 0
W2[32,1] = 0
W2[32,2] = 0
W2[33,0] = 0
W2[33,1] = 0
W2[33,2] = 0
W2[34,0] = 0
W2[34,1] = 0
W2[34,2] = 0
W2[35,0] = 0
W2[35,1] = 0
W2[35,2] = 0
W2[36,0] = 0
W2[36,1] = 0
W2[36,2] = 0
W2[37,0] = 0
W2[37,1] = 0
W2[37,2] = 0
W2[38,0] = 0
W2[38,1] = 0
W2[38,2] = 0
W2[39,0] = 0
W2[39,1] = 0
W2[39,2] = 0
W2[40,0] = 0
W2[40,1] = 0
W2[40,2] = 0
W2[41,0] = 0
W2[41,1] = 0
W2[41,2] = 0
W2[42,0] = 0
W2[42,1] = 0
W2[42,2] = 0
W2[43,0] = 0
W2[43,1] = 0
W2[43,2] = 0
W2[44,0] = 0
W2[44,1] = 0
W2[44,2] = 0
W2[45,0] = 0
W2[45,1] = 0
W2[45,2] = 0
W2[46,0] = 0
W2[46,1] = 0
W2[46,2] = 0
W2[47,0] = 0
W2[47,1] = 0
W2[47,2] = 0
W2[48,0] = 0
W2[48,1] = 0
W2[48,2] = 0
W2[49,0] = 0
W2[49,1] = 0
W2[49,2] = 0
W2[50,0] = 0
W2[50,1] = 0
W2[50,2] = 0
W2[51,0] = 0
W2[51,1] = 0
W2[51,2] = 0
W2[52,0] = 0
W2[52,1] = 0
W2[52,2] = 0
W2[53,0] = 0
W2[53,1] = 0
W2[53,2] = 0
W2[54,0] = 0
W2[54,1] = 0
W2[54,2] = 0
W2[55,0] = 0
W2[55,1] = 0
W2[55,2] = 0
W2[56,0] = 0
W2[56,1] = 0
W2[56,2] = 0
W2[57,0] = 0
W2[57,1] = 0
W2[57,2] = 0
W2[58,0] = 0
W2[58,1] = 0
W2[58,2] = 0
W2[59,0] = 0
W2[59,1] = 0
W2[59,2] = 0
W2[60,0] = 0
W2[60,1] = 0
W2[60,2] = 0
W2[61,0] = 0
W2[61,1] = 0
W2[61,2] = 0
W2[62,0] = 0
W2[62,1] = 0
W2[62,2] = 0
W2[63,0] = 0
W2[63,1] = 0
W2[63,2] = 0
b2[0] = 0
b2[1] = 0.008
b2[2] = 0
W3 row 0  0 10 0 -10
W3 row 1  0 0 10 0
W3 row 2  0 -5 -5 -5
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
b3  0.05 0 0 0
END_EDITS