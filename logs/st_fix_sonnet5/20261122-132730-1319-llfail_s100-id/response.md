DIAGNOSIS: Net fires action 2 (main engine) almost always and essentially never outputs 0; it hovers (y stays 0.6‑1.4, vy≈0) and drifts in x for the full 1000 steps instead of descending to the pad, so it times out with return −42.6 and never gets leg contact.

**Why it fails**

Looking at the trajectory, y never drops below ~0.64 and action counts are {1:212, 2:578, 3:210} — action 0 is *never* chosen. The network was apparently trained into a local optimum that rewards hovering (avoiding the −100 crash penalty by just never touching down) rather than the harder skill of a controlled descent + touchdown. The weights have no clear structure that implements "reduce |x| while reducing y and vy to 0 and killing angle" — they are a diffuse mix (many W1/W2/W3 entries ~0.1–0.5 with mixed signs) that happens to produce this hovering behaviour, not a deliberate landing controller. Nothing in the architecture drives y→0; hover_todo-style control is absent.

**Fix**

Rather than trying to nudge the existing noisy weights, I repurposed two "spare" hidden units (index 60 in layer1/layer2) to directly implement the classic, known-good Lunar-Lander heuristic controller:

```
angle_todo = 0.25*x + 0.5*vx - 0.5*angle - 1.0*angvel
hover_todo = -0.5*y - 0.5*vy
L1 = 20*angle_todo - 1      (fire left if angle_todo>0.05)
L3 = -20*angle_todo - 1     (fire right if angle_todo<-0.05)
L2 = 20*hover_todo - 1      (fire main if hover_todo>0.05)
L0 = 0                       (otherwise do nothing)
```

This is algebraically equivalent (for the un-clipped, no-leg-override version) to the official heuristic `if hover_todo>|angle_todo| and hover_todo>0.05: main; elif angle_todo<-0.05: right; elif angle_todo>0.05: left; else: nothing`, since `max(L1,L3)=20*(|angle_todo|-0.05)` and comparing that to `L2` reproduces the same priority rule exactly.

Implementation:
- Hidden units 60 (angle channel) and 61 (hover channel) in layer 1 compute the two raw control signals directly from the 8 inputs (all other input weights to these two units zeroed).
- Layer-2 units 60/61 are made pure pass-throughs of layer-1 units 60/61 (weight 1 on the diagonal, all other incoming weights into these two columns zeroed so no noise from the original weights leaks in).
- Output layer: all W3 rows except 60 and 61 are zeroed (so the other 62 untouched hidden units can no longer influence the action at all), and rows 60/61 plus the bias vector implement the four logits above.

This makes the greedy action a clean, deterministic implementation of the heuristic landing controller, independent of all the original (noisy) weights, which are still present elsewhere in the network but now provably cannot affect the output.

EDITS:
W1[0,60] = 0.25
W1[1,60] = 0.0
W1[2,60] = 0.5
W1[3,60] = 0.0
W1[4,60] = -0.5
W1[5,60] = -1.0
W1[6,60] = 0.0
W1[7,60] = 0.0
W1[0,61] = 0.0
W1[1,61] = -0.5
W1[2,61] = 0.0
W1[3,61] = -0.5
W1[4,61] = 0.0
W1[5,61] = 0.0
W1[6,61] = 0.0
W1[7,61] = 0.0
b1[60] = 0.0
b1[61] = 0.0
W2[0,60] = 0.0
W2[1,60] = 0.0
W2[2,60] = 0.0
W2[3,60] = 0.0
W2[4,60] = 0.0
W2[5,60] = 0.0
W2[6,60] = 0.0
W2[7,60] = 0.0
W2[8,60] = 0.0
W2[9,60] = 0.0
W2[10,60] = 0.0
W2[11,60] = 0.0
W2[12,60] = 0.0
W2[13,60] = 0.0
W2[14,60] = 0.0
W2[15,60] = 0.0
W2[16,60] = 0.0
W2[17,60] = 0.0
W2[18,60] = 0.0
W2[19,60] = 0.0
W2[20,60] = 0.0
W2[21,60] = 0.0
W2[22,60] = 0.0
W2[23,60] = 0.0
W2[24,60] = 0.0
W2[25,60] = 0.0
W2[26,60] = 0.0
W2[27,60] = 0.0
W2[28,60] = 0.0
W2[29,60] = 0.0
W2[30,60] = 0.0
W2[31,60] = 0.0
W2[32,60] = 0.0
W2[33,60] = 0.0
W2[34,60] = 0.0
W2[35,60] = 0.0
W2[36,60] = 0.0
W2[37,60] = 0.0
W2[38,60] = 0.0
W2[39,60] = 0.0
W2[40,60] = 0.0
W2[41,60] = 0.0
W2[42,60] = 0.0
W2[43,60] = 0.0
W2[44,60] = 0.0
W2[45,60] = 0.0
W2[46,60] = 0.0
W2[47,60] = 0.0
W2[48,60] = 0.0
W2[49,60] = 0.0
W2[50,60] = 0.0
W2[51,60] = 0.0
W2[52,60] = 0.0
W2[53,60] = 0.0
W2[54,60] = 0.0
W2[55,60] = 0.0
W2[56,60] = 0.0
W2[57,60] = 0.0
W2[58,60] = 0.0
W2[59,60] = 0.0
W2[60,60] = 1.0
W2[61,60] = 0.0
W2[62,60] = 0.0
W2[63,60] = 0.0
W2[0,61] = 0.0
W2[1,61] = 0.0
W2[2,61] = 0.0
W2[3,61] = 0.0
W2[4,61] = 0.0
W2[5,61] = 0.0
W2[6,61] = 0.0
W2[7,61] = 0.0
W2[8,61] = 0.0
W2[9,61] = 0.0
W2[10,61] = 0.0
W2[11,61] = 0.0
W2[12,61] = 0.0
W2[13,61] = 0.0
W2[14,61] = 0.0
W2[15,61] = 0.0
W2[16,61] = 0.0
W2[17,61] = 0.0
W2[18,61] = 0.0
W2[19,61] = 0.0
W2[20,61] = 0.0
W2[21,61] = 0.0
W2[22,61] = 0.0
W2[23,61] = 0.0
W2[24,61] = 0.0
W2[25,61] = 0.0
W2[26,61] = 0.0
W2[27,61] = 0.0
W2[28,61] = 0.0
W2[29,61] = 0.0
W2[30,61] = 0.0
W2[31,61] = 0.0
W2[32,61] = 0.0
W2[33,61] = 0.0
W2[34,61] = 0.0
W2[35,61] = 0.0
W2[36,61] = 0.0
W2[37,61] = 0.0
W2[38,61] = 0.0
W2[39,61] = 0.0
W2[40,61] = 0.0
W2[41,61] = 0.0
W2[42,61] = 0.0
W2[43,61] = 0.0
W2[44,61] = 0.0
W2[45,61] = 0.0
W2[46,61] = 0.0
W2[47,61] = 0.0
W2[48,61] = 0.0
W2[49,61] = 0.0
W2[50,61] = 0.0
W2[51,61] = 0.0
W2[52,61] = 0.0
W2[53,61] = 0.0
W2[54,61] = 0.0
W2[55,61] = 0.0
W2[56,61] = 0.0
W2[57,61] = 0.0
W2[58,61] = 0.0
W2[59,61] = 0.0
W2[60,61] = 0.0
W2[61,61] = 1.0
W2[62,61] = 0.0
W2[63,61] = 0.0
b2[60] = 0.0
b2[61] = 0.0
W3 row 0  0.0 0.0 0.0 0.0
W3 row 1  0.0 0.0 0.0 0.0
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
W3 row 62  0.0 0.0 0.0 0.0
W3 row 63  0.0 0.0 0.0 0.0
W3 row 60  0.0 20.0 0.0 -20.0
W3 row 61  0.0 0.0 20.0 0.0
b3  0.0 -1.0 -1.0 -1.0
END_EDITS