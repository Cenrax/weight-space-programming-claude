DIAGNOSIS: The net never commands a controlled descent or centering: it drifts to x≈0.67 and hovers near y≈1.2‑1.8 for all 1000 steps (see trace), oscillating thrusters without ever reducing altitude, so it only truncates with large negative shaping reward and no landing.

**Why it fails**

Looking at the trajectory, `y` never trends toward 0 (it actually *increases* from 1.40 to ~1.80) while `x` drifts out to +0.67 and action 2 (main engine) is used constantly (577/1000 steps) together with side‑thrusters (423/1000) in a way that just balances gravity instead of descending and recentering. The hidden‑layer weights (e.g. `W1 row3`, `row4` – the vy/angle columns) were apparently tuned for some other objective; nowhere in the network is there a clean term that (a) drives horizontal position to 0 through a tilt‑based translation controller, or (b) reduces thrust as altitude/sink‑rate requirements are met. Consequently the greedy policy is a stable "hover forever" limit cycle, never satisfying the leg‑contact/sleep termination, and the episode always ends by time‑limit truncation with a large negative return.

**Fix**

I repurpose 3 hidden units (index 0,1,2 in each hidden layer) to implement a classical hand‑tuned Lunar‑Lander controller (the well‑known heuristic: tilt toward center, then control vertical speed, then freeze on leg contact), and I zero every other pathway so the original (faulty) weights cannot leak into the output:

* Hidden unit 0 computes `angle_todo = 0.25 x + 0.5 vx − 0.5 angle − angvel` (drives the craft to tilt toward the pad and damps angle/angular‑rate).
* Hidden unit 1 computes `hover_todo = −0.5 y − vy` (fires the main engine once sink‑rate is too high for the remaining altitude).
* Hidden unit 2 computes a leg‑contact indicator (`legL+legR−0.5`), which through a large output‑layer gain forces action 0 (do nothing) once any leg touches, letting the lander settle.
* Layer‑2 just re‑saturates these three signals (gain 6) and all cross‑connections between these channels and all other (now functionally irrelevant) hidden units are zeroed.
* Layer‑3 turns signal 0 into the left/right‑engine logits, signal 1 into the main‑engine logit, with bias offsets implementing the ~0.05 threshold used by the classic heuristic, and signal 2 overrides everything (±15) once contact is made.
* All other output rows (3‑63) are zeroed so the old, unhelpful hidden units cannot influence the action choice.

This reproduces a standard, well‑tested "tilt‑to‑center + brake‑to‑land + freeze‑on‑contact" controller inside the fixed architecture.

EDITS:
W1[0,0] = 0.25
W1[0,1] = 0.0
W1[0,2] = 0.0
W1[1,0] = 0.0
W1[1,1] = -0.5
W1[1,2] = 0.0
W1[2,0] = 0.5
W1[2,1] = 0.0
W1[2,2] = 0.0
W1[3,0] = 0.0
W1[3,1] = -1.0
W1[3,2] = 0.0
W1[4,0] = -0.5
W1[4,1] = 0.0
W1[4,2] = 0.0
W1[5,0] = -1.0
W1[5,1] = 0.0
W1[5,2] = 0.0
W1[6,0] = 0.0
W1[6,1] = 0.0
W1[6,2] = 1.0
W1[7,0] = 0.0
W1[7,1] = 0.0
W1[7,2] = 1.0
b1[0] = 0.0
b1[1] = 0.0
b1[2] = -0.5
W2[0,0] = 6.0
W2[0,1] = 0.0
W2[0,2] = 0.0
W2[1,0] = 0.0
W2[1,1] = 6.0
W2[1,2] = 0.0
W2[2,0] = 0.0
W2[2,1] = 0.0
W2[2,2] = 6.0
W2[3,0] = 0.0
W2[3,1] = 0.0
W2[3,2] = 0.0
W2[4,0] = 0.0
W2[4,1] = 0.0
W2[4,2] = 0.0
W2[5,0] = 0.0
W2[5,1] = 0.0
W2[5,2] = 0.0
W2[6,0] = 0.0
W2[6,1] = 0.0
W2[6,2] = 0.0
W2[7,0] = 0.0
W2[7,1] = 0.0
W2[7,2] = 0.0
W2[8,0] = 0.0
W2[8,1] = 0.0
W2[8,2] = 0.0
W2[9,0] = 0.0
W2[9,1] = 0.0
W2[9,2] = 0.0
W2[10,0] = 0.0
W2[10,1] = 0.0
W2[10,2] = 0.0
W2[11,0] = 0.0
W2[11,1] = 0.0
W2[11,2] = 0.0
W2[12,0] = 0.0
W2[12,1] = 0.0
W2[12,2] = 0.0
W2[13,0] = 0.0
W2[13,1] = 0.0
W2[13,2] = 0.0
W2[14,0] = 0.0
W2[14,1] = 0.0
W2[14,2] = 0.0
W2[15,0] = 0.0
W2[15,1] = 0.0
W2[15,2] = 0.0
W2[16,0] = 0.0
W2[16,1] = 0.0
W2[16,2] = 0.0
W2[17,0] = 0.0
W2[17,1] = 0.0
W2[17,2] = 0.0
W2[18,0] = 0.0
W2[18,1] = 0.0
W2[18,2] = 0.0
W2[19,0] = 0.0
W2[19,1] = 0.0
W2[19,2] = 0.0
W2[20,0] = 0.0
W2[20,1] = 0.0
W2[20,2] = 0.0
W2[21,0] = 0.0
W2[21,1] = 0.0
W2[21,2] = 0.0
W2[22,0] = 0.0
W2[22,1] = 0.0
W2[22,2] = 0.0
W2[23,0] = 0.0
W2[23,1] = 0.0
W2[23,2] = 0.0
W2[24,0] = 0.0
W2[24,1] = 0.0
W2[24,2] = 0.0
W2[25,0] = 0.0
W2[25,1] = 0.0
W2[25,2] = 0.0
W2[26,0] = 0.0
W2[26,1] = 0.0
W2[26,2] = 0.0
W2[27,0] = 0.0
W2[27,1] = 0.0
W2[27,2] = 0.0
W2[28,0] = 0.0
W2[28,1] = 0.0
W2[28,2] = 0.0
W2[29,0] = 0.0
W2[29,1] = 0.0
W2[29,2] = 0.0
W2[30,0] = 0.0
W2[30,1] = 0.0
W2[30,2] = 0.0
W2[31,0] = 0.0
W2[31,1] = 0.0
W2[31,2] = 0.0
W2[32,0] = 0.0
W2[32,1] = 0.0
W2[32,2] = 0.0
W2[33,0] = 0.0
W2[33,1] = 0.0
W2[33,2] = 0.0
W2[34,0] = 0.0
W2[34,1] = 0.0
W2[34,2] = 0.0
W2[35,0] = 0.0
W2[35,1] = 0.0
W2[35,2] = 0.0
W2[36,0] = 0.0
W2[36,1] = 0.0
W2[36,2] = 0.0
W2[37,0] = 0.0
W2[37,1] = 0.0
W2[37,2] = 0.0
W2[38,0] = 0.0
W2[38,1] = 0.0
W2[38,2] = 0.0
W2[39,0] = 0.0
W2[39,1] = 0.0
W2[39,2] = 0.0
W2[40,0] = 0.0
W2[40,1] = 0.0
W2[40,2] = 0.0
W2[41,0] = 0.0
W2[41,1] = 0.0
W2[41,2] = 0.0
W2[42,0] = 0.0
W2[42,1] = 0.0
W2[42,2] = 0.0
W2[43,0] = 0.0
W2[43,1] = 0.0
W2[43,2] = 0.0
W2[44,0] = 0.0
W2[44,1] = 0.0
W2[44,2] = 0.0
W2[45,0] = 0.0
W2[45,1] = 0.0
W2[45,2] = 0.0
W2[46,0] = 0.0
W2[46,1] = 0.0
W2[46,2] = 0.0
W2[47,0] = 0.0
W2[47,1] = 0.0
W2[47,2] = 0.0
W2[48,0] = 0.0
W2[48,1] = 0.0
W2[48,2] = 0.0
W2[49,0] = 0.0
W2[49,1] = 0.0
W2[49,2] = 0.0
W2[50,0] = 0.0
W2[50,1] = 0.0
W2[50,2] = 0.0
W2[51,0] = 0.0
W2[51,1] = 0.0
W2[51,2] = 0.0
W2[52,0] = 0.0
W2[52,1] = 0.0
W2[52,2] = 0.0
W2[53,0] = 0.0
W2[53,1] = 0.0
W2[53,2] = 0.0
W2[54,0] = 0.0
W2[54,1] = 0.0
W2[54,2] = 0.0
W2[55,0] = 0.0
W2[55,1] = 0.0
W2[55,2] = 0.0
W2[56,0] = 0.0
W2[56,1] = 0.0
W2[56,2] = 0.0
W2[57,0] = 0.0
W2[57,1] = 0.0
W2[57,2] = 0.0
W2[58,0] = 0.0
W2[58,1] = 0.0
W2[58,2] = 0.0
W2[59,0] = 0.0
W2[59,1] = 0.0
W2[59,2] = 0.0
W2[60,0] = 0.0
W2[60,1] = 0.0
W2[60,2] = 0.0
W2[61,0] = 0.0
W2[61,1] = 0.0
W2[61,2] = 0.0
W2[62,0] = 0.0
W2[62,1] = 0.0
W2[62,2] = 0.0
W2[63,0] = 0.0
W2[63,1] = 0.0
W2[63,2] = 0.0
b2[0] = 0.0
b2[1] = 0.0
b2[2] = 0.0
W3 row 0  0.0 5.0 0.0 -5.0
W3 row 1  0.0 0.0 5.0 0.0
W3 row 2  15.0 -15.0 -15.0 -15.0
W3 row 3  0.0 0.0 0.0 0.0
W3 row 4  0.0 0.0 0.0 0.0
W3 row 5  0.0 0.0 0.0 0.0
W3 row 6  0.0 0.0 0.0 0.0
W3 row 7  0.0 0.0 0.0 0.0
W3 row 8  0.0 0.0 0.0 0.0
W3 row 9  0.0 0.0 0.0 0.0
W3 row 10  0.0 0.0 0.0 0.0
W3 row 11  0.0 0.0 0.0 0.0
W3 row 12  0.0 0.0 0.0 0.0
W3 row 13  0.0 0.0 0.0 0.0
W3 row 14  0.0 0.0 0.0 0.0
W3 row 15  0.0 0.0 0.0 0.0
W3 row 16  0.0 0.0 0.0 0.0
W3 row 17  0.0 0.0 0.0 0.0
W3 row 18  0.0 0.0 0.0 0.0
W3 row 19  0.0 0.0 0.0 0.0
W3 row 20  0.0 0.0 0.0 0.0
W3 row 21  0.0 0.0 0.0 0.0
W3 row 22  0.0 0.0 0.0 0.0
W3 row 23  0.0 0.0 0.0 0.0
W3 row 24  0.0 0.0 0.0 0.0
W3 row 25  0.0 0.0 0.0 0.0
W3 row 26  0.0 0.0 0.0 0.0
W3 row 27  0.0 0.0 0.0 0.0
W3 row 28  0.0 0.0 0.0 0.0
W3 row 29  0.0 0.0 0.0 0.0
W3 row 30  0.0 0.0 0.0 0.0
W3 row 31  0.0 0.0 0.0 0.0
W3 row 32  0.0 0.0 0.0 0.0
W3 row 33  0.0 0.0 0.0 0.0
W3 row 34  0.0 0.0 0.0 0.0
W3 row 35  0.0 0.0 0.0 0.0
W3 row 36  0.0 0.0 0.0 0.0
W3 row 37  0.0 0.0 0.0 0.0
W3 row 38  0.0 0.0 0.0 0.0
W3 row 39  0.0 0.0 0.0 0.0
W3 row 40  0.0 0.0 0.0 0.0
W3 row 41  0.0 0.0 0.0 0.0
W3 row 42  0.0 0.0 0.0 0.0
W3 row 43  0.0 0.0 0.0 0.0
W3 row 44  0.0 0.0 0.0 0.0
W3 row 45  0.0 0.0 0.0 0.0
W3 row 46  0.0 0.0 0.0 0.0
W3 row 47  0.0 0.0 0.0 0.0
W3 row 48  0.0 0.0 0.0 0.0
W3 row 49  0.0 0.0 0.0 0.0
W3 row 50  0.0 0.0 0.0 0.0
W3 row 51  0.0 0.0 0.0 0.0
W3 row 52  0.0 0.0 0.0 0.0
W3 row 53  0.0 0.0 0.0 0.0
W3 row 54  0.0 0.0 0.0 0.0
W3 row 55  0.0 0.0 0.0 0.0
W3 row 56  0.0 0.0 0.0 0.0
W3 row 57  0.0 0.0 0.0 0.0
W3 row 58  0.0 0.0 0.0 0.0
W3 row 59  0.0 0.0 0.0 0.0
W3 row 60  0.0 0.0 0.0 0.0
W3 row 61  0.0 0.0 0.0 0.0
W3 row 62  0.0 0.0 0.0 0.0
W3 row 63  0.0 0.0 0.0 0.0
b3  15.0 -16.455 -16.455 -16.455
END_EDITS