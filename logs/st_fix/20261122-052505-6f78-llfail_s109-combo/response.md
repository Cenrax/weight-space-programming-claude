DIAGNOSIS: The "do nothing" logit (action 0) never wins: W3 col 0 is tiny and b3[0]=-0.06 while b3[2]=+0.112. The policy always thrusts (58% main engine), so it climbs (vy>0, y 1.10→1.72), drifts, never descends, and times out.

## Why it fails

- **Action 0 is never chosen** (counts: 0 / 214 / 579 / 207).
  - Column 0 of W3 has only small weights (|w| ≤ 0.18) and a negative bias, b3[0] = −0.060.
  - Column 2 (main engine) has a positive bias, b3[2] = +0.112, and many large weights (e.g. rows 2, 12, 16, 27, 31, 67).
  - So whenever the side-engine logits lose, the main engine wins. The policy can never coast.
- **The lander climbs instead of descending.** Firing the main engine on 58% of steps gives more than 1 g of average thrust.
  - From about t = 80 onward, vy is positive almost every step (+0.01 to +0.06).
  - y rises from 1.10 to 1.72.
  - The network has no working term that says "lose altitude when high". It hovers and wanders around x ≈ 0.3–0.6 until the 1000-step truncation, earning a return of −151.8.
- **Lateral control is weak.** Early on it lets the initial push carry it to x ≈ 0.63 before stopping.

## The fix

I rebuild the network to implement Gymnasium's own heuristic lander controller:

- `angle_targ = clip(0.5x + vx, ±0.4)`
- `hover_targ = 0.55|x|`
- `angle_todo = 0.5(angle_targ − angle) − angvel`
- `hover_todo = 0.5(hover_targ − y) − 0.5vy`
- If a leg touches: `angle_todo = 0` and `hover_todo = −0.5vy`.
- Action rule: main engine if `hover_todo > max(|angle_todo|, 0.05)`; otherwise right engine if `angle_todo < −0.05`; left engine if `angle_todo > 0.05`; else do nothing.

**Mapping the rule to the logits**

The rule is exactly the argmax of:
- L0 = 0.05
- L1 = angle_todo
- L2 = hover_todo
- L3 = −angle_todo

**Layer 1** (all unused units have zero weights and bias, so they output 0):
- u0 = tanh(−0.1·angle − 0.2·angvel), which is about 0.2 × the linear part of angle_todo.
- u1 = tanh(1.25x + 2.5vx). This is a soft clip: 0.4·u1 ≈ clip(angle_targ).
- u2 = tanh(−0.05y − 0.05vy) ≈ 0.1(−0.5y − 0.5vy).
- u3 = tanh(−0.05vy).
- u4..u23 are 10 pairs tanh(±10x − 10t), with t = 0.05, 0.15, …, 0.95. Their sum gives a smooth |x|: |x| ≈ 0.05·Σu + 1.
- u24 = tanh(3·(legL + legR)) is the leg-contact flag.

**Layer 2** (near-linear units, with gating done by saturation):
- v0 and v1 both compute 0.2·angle_todo, with ±5·u24 added. Without contact their sum is 0.4·angle_todo; with contact they saturate to +1 and −1, so the sum is about 0.
- v2 and v3 do the same with 0.1·hover_todo, so the in-air hover term switches off on contact.
- v4 and v5 compute u3 with ±5(1 − u24), so −0.5vy is active only on contact.

**Layer 3**:
- L1 = 2.5(v0 + v1) and L3 = −2.5(v0 + v1).
- L2 = 5(v2 + v3 + v4 + v5).
- L0 = 0.05, from the bias.

After touchdown, the policy does nothing unless it is falling fast, so the lander can come to rest and fall asleep, ending the episode. I could not run this, so its success rate is unverified.

EDITS:
W1 row 0  0 1.25 0 0 10 -10 10 -10 10 -10 10 -10 10 -10 10 -10 10 -10 10 -10 10 -10 10 -10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  0 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.05 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  -0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 -0.5 -0.5 -1.5 -1.5 -2.5 -2.5 -3.5 -3.5 -4.5 -4.5 -5.5 -5.5 -6.5 -6.5 -7.5 -7.5 -8.5 -8.5 -9.5 -9.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 1
W2[0,1] = 1
W2[0,2] = 0
W2[0,3] = 0
W2[0,4] = 0
W2[0,5] = 0
W2[1,0] = 0.04
W2[1,1] = 0.04
W2[1,2] = 0
W2[1,3] = 0
W2[1,4] = 0
W2[1,5] = 0
W2[2,0] = 0
W2[2,1] = 0
W2[2,2] = 1
W2[2,3] = 1
W2[2,4] = 0
W2[2,5] = 0
W2[3,0] = 0
W2[3,1] = 0
W2[3,2] = 0
W2[3,3] = 0
W2[3,4] = 1
W2[3,5] = 1
W2[4,0] = 0
W2[4,1] = 0
W2[4,2] = 0.001375
W2[4,3] = 0.001375
W2[4,4] = 0
W2[4,5] = 0
W2[5,0] = 0
W2[5,1] = 0
W2[5,2] = 0.001375
W2[5,3] = 0.001375
W2[5,4] = 0
W2[5,5] = 0
W2[6,0] = 0
W2[6,1] = 0
W2[6,2] = 0.001375
W2[6,3] = 0.001375
W2[6,4] = 0
W2[6,5] = 0
W2[7,0] = 0
W2[7,1] = 0
W2[7,2] = 0.001375
W2[7,3] = 0.001375
W2[7,4] = 0
W2[7,5] = 0
W2[8,0] = 0
W2[8,1] = 0
W2[8,2] = 0.001375
W2[8,3] = 0.001375
W2[8,4] = 0
W2[8,5] = 0
W2[9,0] = 0
W2[9,1] = 0
W2[9,2] = 0.001375
W2[9,3] = 0.001375
W2[9,4] = 0
W2[9,5] = 0
W2[10,0] = 0
W2[10,1] = 0
W2[10,2] = 0.001375
W2[10,3] = 0.001375
W2[10,4] = 0
W2[10,5] = 0
W2[11,0] = 0
W2[11,1] = 0
W2[11,2] = 0.001375
W2[11,3] = 0.001375
W2[11,4] = 0
W2[11,5] = 0
W2[12,0] = 0
W2[12,1] = 0
W2[12,2] = 0.001375
W2[12,3] = 0.001375
W2[12,4] = 0
W2[12,5] = 0
W2[13,0] = 0
W2[13,1] = 0
W2[13,2] = 0.001375
W2[13,3] = 0.001375
W2[13,4] = 0
W2[13,5] = 0
W2[14,0] = 0
W2[14,1] = 0
W2[14,2] = 0.001375
W2[14,3] = 0.001375
W2[14,4] = 0
W2[14,5] = 0
W2[15,0] = 0
W2[15,1] = 0
W2[15,2] = 0.001375
W2[15,3] = 0.001375
W2[15,4] = 0
W2[15,5] = 0
W2[16,0] = 0
W2[16,1] = 0
W2[16,2] = 0.001375
W2[16,3] = 0.001375
W2[16,4] = 0
W2[16,5] = 0
W2[17,0] = 0
W2[17,1] = 0
W2[17,2] = 0.001375
W2[17,3] = 0.001375
W2[17,4] = 0
W2[17,5] = 0
W2[18,0] = 0
W2[18,1] = 0
W2[18,2] = 0.001375
W2[18,3] = 0.001375
W2[18,4] = 0
W2[18,5] = 0
W2[19,0] = 0
W2[19,1] = 0
W2[19,2] = 0.001375
W2[19,3] = 0.001375
W2[19,4] = 0
W2[19,5] = 0
W2[20,0] = 0
W2[20,1] = 0
W2[20,2] = 0.001375
W2[20,3] = 0.001375
W2[20,4] = 0
W2[20,5] = 0
W2[21,0] = 0
W2[21,1] = 0
W2[21,2] = 0.001375
W2[21,3] = 0.001375
W2[21,4] = 0
W2[21,5] = 0
W2[22,0] = 0
W2[22,1] = 0
W2[22,2] = 0.001375
W2[22,3] = 0.001375
W2[22,4] = 0
W2[22,5] = 0
W2[23,0] = 0
W2[23,1] = 0
W2[23,2] = 0.001375
W2[23,3] = 0.001375
W2[23,4] = 0
W2[23,5] = 0
W2[24,0] = 5
W2[24,1] = -5
W2[24,2] = 5
W2[24,3] = -5
W2[24,4] = -5
W2[24,5] = 5
b2[0] = 0
b2[1] = 0
b2[2] = 0.0275
b2[3] = 0.0275
b2[4] = 5
b2[5] = -5
W3 row 0  0 2.5 0 -2.5
W3 row 1  0 2.5 0 -2.5
W3 row 2  0 0 5 0
W3 row 3  0 0 5 0
W3 row 4  0 0 5 0
W3 row 5  0 0 5 0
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
W3 row 64  0 0 0 0
W3 row 65  0 0 0 0
W3 row 66  0 0 0 0
W3 row 67  0 0 0 0
W3 row 68  0 0 0 0
W3 row 69  0 0 0 0
W3 row 70  0 0 0 0
W3 row 71  0 0 0 0
b3  0.05 0 0 0
END_EDITS