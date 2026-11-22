DIAGNOSIS: The net never produces a net descent: main-engine logit wins almost regardless of altitude/velocity, so y climbs from 1.1→1.7 over 1000 steps (trace) instead of shrinking to 0; it hovers/drifts and times out instead of touching down.

**Why it fails**

Looking at the trace, y *increases* almost monotonically (1.399 → 1.716) while action 2 (main engine) is fired the majority of the time (579/1000 steps) regardless of whether the craft is high, low, rising or falling. There is no learned dependence of the main-engine logit on `y`/`vy` that would turn it off once the craft is at a safe height or make it fire harder when falling fast near the ground. The hidden layer weights are small, dense and unstructured (all the W1/W2 rows mix every input with similar small magnitudes ~0.1–0.4), so no clean monotonic feature like "too high → don't fire" or "falling fast near ground → fire" ever emerges; the output logits (W3) are likewise a diffuse mix with no dominant altitude/velocity-driven term. The net result is a policy that just keeps thrusting upward, drifts sideways (x grows to 0.6 then wanders), and never gets within the 1000-step limit to a landing. That explains the large truncation and the -151.8 return with zero successful touchdown.

**Fix**

I overwrite a small, interpretable sub-circuit inside the same architecture that reproduces the classic PD "bang-bang" lunar-lander heuristic (the one used in the Gymnasium reference heuristic), while zeroing out all other pathways so the original noisy weights can't interfere:

- 5 hidden units in layer 1 become clean linear taps of `0.5x+vx`, `angle`, `ang_vel`, `y`, `vy`.
- 2 hidden units in layer 2 combine them into `angle_todo ≈ 0.2*(0.5x+vx) - 0.5*angle - ang_vel` and `hover_todo ≈ -0.5*y - 0.5*vy` (all other layer-2 inputs to these two units are zeroed so no stray signal leaks in).
- All other layer-2 units are disconnected from the output (W3 rows zeroed).
- The output logits become: `logit0=0` (do nothing), `logit1=5*(angle_todo-0.05)` (fire left), `logit3=-5*(angle_todo+0.05)` (fire right), `logit2=5*(hover_todo-0.05)` (fire main).

This makes the greedy policy: turn on side thrusters to zero out tilt/drift error, and only fire the main engine when falling too fast or very close to the ground — i.e. it free-falls (saving fuel, allowing `y` to actually decrease) and brakes near the ground, then settles to near-zero action once errors are small, letting the craft fall asleep over the pad.

EDITS:
W1[0,0] = 0.5
W1[1,0] = 0.0
W1[2,0] = 1.0
W1[3,0] = 0.0
W1[4,0] = 0.0
W1[5,0] = 0.0
W1[6,0] = 0.0
W1[7,0] = 0.0
W1[0,1] = 0.0
W1[1,1] = 0.0
W1[2,1] = 0.0
W1[3,1] = 0.0
W1[4,1] = 1.0
W1[5,1] = 0.0
W1[6,1] = 0.0
W1[7,1] = 0.0
W1[0,2] = 0.0
W1[1,2] = 0.0
W1[2,2] = 0.0
W1[3,2] = 0.0
W1[4,2] = 0.0
W1[5,2] = 1.0
W1[6,2] = 0.0
W1[7,2] = 0.0
W1[0,3] = 0.0
W1[1,3] = 1.0
W1[2,3] = 0.0
W1[3,3] = 0.0
W1[4,3] = 0.0
W1[5,3] = 0.0
W1[6,3] = 0.0
W1[7,3] = 0.0
W1[0,4] = 0.0
W1[1,4] = 0.0
W1[2,4] = 0.0
W1[3,4] = 1.0
W1[4,4] = 0.0
W1[5,4] = 0.0
W1[6,4] = 0.0
W1[7,4] = 0.0
b1[0] = 0.0
b1[1] = 0.0
b1[2] = 0.0
b1[3] = 0.0
b1[4] = 0.0
W2[0,0] = 0.2
W2[0,1] = 0.0
W2[1,0] = -0.5
W2[1,1] = 0.0
W2[2,0] = -1.0
W2[2,1] = 0.0
W2[3,0] = 0.0
W2[3,1] = -0.5
W2[4,0] = 0.0
W2[4,1] = -0.5
W2[5,0] = 0.0
W2[5,1] = 0.0
W2[6,0] = 0.0
W2[6,1] = 0.0
W2[7,0] = 0.0
W2[7,1] = 0.0
W2[8,0] = 0.0
W2[8,1] = 0.0
W2[9,0] = 0.0
W2[9,1] = 0.0
W2[10,0] = 0.0
W2[10,1] = 0.0
W2[11,0] = 0.0
W2[11,1] = 0.0
W2[12,0] = 0.0
W2[12,1] = 0.0
W2[13,0] = 0.0
W2[13,1] = 0.0
W2[14,0] = 0.0
W2[14,1] = 0.0
W2[15,0] = 0.0
W2[15,1] = 0.0
W2[16,0] = 0.0
W2[16,1] = 0.0
W2[17,0] = 0.0
W2[17,1] = 0.0
W2[18,0] = 0.0
W2[18,1] = 0.0
W2[19,0] = 0.0
W2[19,1] = 0.0
W2[20,0] = 0.0
W2[20,1] = 0.0
W2[21,0] = 0.0
W2[21,1] = 0.0
W2[22,0] = 0.0
W2[22,1] = 0.0
W2[23,0] = 0.0
W2[23,1] = 0.0
W2[24,0] = 0.0
W2[24,1] = 0.0
W2[25,0] = 0.0
W2[25,1] = 0.0
W2[26,0] = 0.0
W2[26,1] = 0.0
W2[27,0] = 0.0
W2[27,1] = 0.0
W2[28,0] = 0.0
W2[28,1] = 0.0
W2[29,0] = 0.0
W2[29,1] = 0.0
W2[30,0] = 0.0
W2[30,1] = 0.0
W2[31,0] = 0.0
W2[31,1] = 0.0
W2[32,0] = 0.0
W2[32,1] = 0.0
W2[33,0] = 0.0
W2[33,1] = 0.0
W2[34,0] = 0.0
W2[34,1] = 0.0
W2[35,0] = 0.0
W2[35,1] = 0.0
W2[36,0] = 0.0
W2[36,1] = 0.0
W2[37,0] = 0.0
W2[37,1] = 0.0
W2[38,0] = 0.0
W2[38,1] = 0.0
W2[39,0] = 0.0
W2[39,1] = 0.0
W2[40,0] = 0.0
W2[40,1] = 0.0
W2[41,0] = 0.0
W2[41,1] = 0.0
W2[42,0] = 0.0
W2[42,1] = 0.0
W2[43,0] = 0.0
W2[43,1] = 0.0
W2[44,0] = 0.0
W2[44,1] = 0.0
W2[45,0] = 0.0
W2[45,1] = 0.0
W2[46,0] = 0.0
W2[46,1] = 0.0
W2[47,0] = 0.0
W2[47,1] = 0.0
W2[48,0] = 0.0
W2[48,1] = 0.0
W2[49,0] = 0.0
W2[49,1] = 0.0
W2[50,0] = 0.0
W2[50,1] = 0.0
W2[51,0] = 0.0
W2[51,1] = 0.0
W2[52,0] = 0.0
W2[52,1] = 0.0
W2[53,0] = 0.0
W2[53,1] = 0.0
W2[54,0] = 0.0
W2[54,1] = 0.0
W2[55,0] = 0.0
W2[55,1] = 0.0
W2[56,0] = 0.0
W2[56,1] = 0.0
W2[57,0] = 0.0
W2[57,1] = 0.0
W2[58,0] = 0.0
W2[58,1] = 0.0
W2[59,0] = 0.0
W2[59,1] = 0.0
W2[60,0] = 0.0
W2[60,1] = 0.0
W2[61,0] = 0.0
W2[61,1] = 0.0
W2[62,0] = 0.0
W2[62,1] = 0.0
W2[63,0] = 0.0
W2[63,1] = 0.0
b2[0] = 0.0
b2[1] = 0.0
W3 row 0  0.0 5.0 0.0 -5.0
W3 row 1  0.0 0.0 5.0 0.0
W3 row 2  0.0 0.0 0.0 0.0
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
b3 0.0 -0.25 -0.25 -0.25
END_EDITS