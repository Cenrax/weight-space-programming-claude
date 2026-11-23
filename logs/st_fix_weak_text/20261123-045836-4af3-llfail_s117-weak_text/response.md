DIAGNOSIS: The policy never descends. It holds vy≈0 to slightly positive by mixing main-engine bursts (58% of steps) with alternating side thrusters. It climbs from y=1.4 to 1.8 and drifts to x≈0.4–0.67, off the pad, until the 1000-step timeout.

**Why it fails**

- **What the trace shows.** After about step 40, vy stays between roughly −0.01 and +0.09. y rises steadily from 1.17 to 1.80, and the legs never touch.
- **Horizontal drift.** The initial vx of +0.58 carries the lander to x≈0.67. The policy only bleeds that velocity off and never steers back toward the pad. x is still +0.36 at truncation.
- **Action pattern.** The actions alternate 2/1/3 in a dithering pattern (577/211/212). The rewards alternate between about +2.5 (when coasting) and −3 to −4 (when firing), but altitude keeps creeping up.
- **What drives it in the weights.** The main-engine logit gets a positive bias (b3[2]=+0.134, versus −0.04 to −0.07 for the others). It also has large positive W3 column-2 weights on many h2 units: rows 2, 38, 53, 51, 46 and others at about +0.3. W1 row 3 (vy) feeds strongly into those units through large weights of ±0.5–0.7.
  - The net effect is a hover attractor at vy≈0 rather than a descent schedule.
  - There is no usable dependence on y (W1 row 1 is weak, under 0.39) or on x.
- **The weaker engine adds a second problem.** With MAIN_ENGINE_POWER=10.4, a main pulse gives about 0.28 m/s against gravity's 0.2 m/s per step. That leaves only about 4 m/s² of net braking. A controller that dives first and brakes late, as the standard heuristic does, would crash.

**The fix: rebuild the net as an exact, re-tuned heuristic controller**

I zero every first-layer unit I don't use, so those units output exactly 0. The remaining units are arranged as follows.

*Layer 1 (inputs to h1)*
- h1[0] ≈ 0.2·(−0.5·angle − angvel). This is a small-signal, nearly linear tanh unit.
- h1[1] ≈ 0.2·(−0.5·y − vy).
- h1[2] = tanh((0.5x + vx)/0.4). This is a soft clip of the angle target to ±0.4.
- h1[3] is the leg-contact indicator (about ±0.96).
- h1[4..19] are 8 pairs of steep tanh steps at |x| = 0.05, 0.15, …, 0.75. Summed, they give |x|.

*Layer 2 (h1 to h2)*
- h2[0] = tanh(4·angle_todo), where angle_todo = 0.5·clip(0.5x+vx) − 0.5·angle − angvel.
- h2[1] = tanh(4·hover_todo), where hover_todo = 0.25·(0.55|x| − y) − 0.5·vy, minus 0.05 when a leg touches.
  - The y gain is halved relative to the stock heuristic. The resulting descent profile, vy ≈ −0.5·y − 0.1, needs at most about 0.0084 obs-units/step of braking.
  - The weak engine supplies about 0.011, and the stopping distance stays below the altitude throughout, so it can still brake in time.
- h2[2] ≈ ±1 marks leg contact.

*Output logits*
- L0 = tanh(0.2), which corresponds to the 0.05 dead-band.
- L1 = h2[0] and L3 = −h2[0].
- L2 = h2[1].
- On leg contact, L1 and L3 get −3, so the side engines are disabled after touchdown.

Because the same monotone tanh is applied to every quantity being compared, the argmax reproduces the heuristic's logic exactly: fire main if hover_todo > |angle_todo| and > 0.05; otherwise fire right or left on the sign of angle_todo; otherwise do nothing. After touchdown it only fires main if still falling fast, then idles so the body can fall asleep.

I couldn't run any of this, so these numbers come from hand calculation only.

EDITS:
W1 row 0  0 0 1.25 0 20 -20 20 -20 20 -20 20 -20 20 -20 20 -20 20 -20 20 -20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  0 0 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 -0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  -0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 -2 -1 -1 -3 -3 -5 -5 -7 -7 -9 -9 -11 -11 -13 -13 -15 -15 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 20
W2[0,1] = 0
W2[0,2] = 0
W2[1,0] = 0
W2[1,1] = 10
W2[1,2] = 0
W2[2,0] = 0.8
W2[2,1] = 0
W2[2,2] = 0
W2[3,0] = 0
W2[3,1] = -0.104
W2[3,2] = 6
W2[4,0] = 0
W2[4,1] = 0.0275
W2[4,2] = 0
W2[5,0] = 0
W2[5,1] = 0.0275
W2[5,2] = 0
W2[6,0] = 0
W2[6,1] = 0.0275
W2[6,2] = 0
W2[7,0] = 0
W2[7,1] = 0.0275
W2[7,2] = 0
W2[8,0] = 0
W2[8,1] = 0.0275
W2[8,2] = 0
W2[9,0] = 0
W2[9,1] = 0.0275
W2[9,2] = 0
W2[10,0] = 0
W2[10,1] = 0.0275
W2[10,2] = 0
W2[11,0] = 0
W2[11,1] = 0.0275
W2[11,2] = 0
W2[12,0] = 0
W2[12,1] = 0.0275
W2[12,2] = 0
W2[13,0] = 0
W2[13,1] = 0.0275
W2[13,2] = 0
W2[14,0] = 0
W2[14,1] = 0.0275
W2[14,2] = 0
W2[15,0] = 0
W2[15,1] = 0.0275
W2[15,2] = 0
W2[16,0] = 0
W2[16,1] = 0.0275
W2[16,2] = 0
W2[17,0] = 0
W2[17,1] = 0.0275
W2[17,2] = 0
W2[18,0] = 0
W2[18,1] = 0.0275
W2[18,2] = 0
W2[19,0] = 0
W2[19,1] = 0.0275
W2[19,2] = 0
b2[0] = 0
b2[1] = 0.34
b2[2] = 0
W3 row 0  0 1 0 -1
W3 row 1  0 0 1 0
W3 row 2  0 -1.5 0 -1.5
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
b3  0.1974 -1.5 0 -1.5
END_EDITS