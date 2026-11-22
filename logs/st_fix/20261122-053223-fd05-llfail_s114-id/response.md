DIAGNOSIS: The policy hovers. Its main-engine logit wins whenever the lander sinks even slightly, so it holds vy≈0 at any altitude. Altitude (y) and x feed in only weakly, so it never commits to descending or centring. It drifts to x≈0.55 and hovers until the 1000-step timeout.

## Why it fails

The trace shows a lander that never tries to land:
- It fires the main engine on 584 of 1000 steps.
- y falls only from 1.40 to 0.66 over the whole episode.
- vy stays pinned near −0.02 from about step 100 onward.
- The episode ends by truncation, without the legs ever touching the ground.

Horizontal control is also missing. The initial push (vx = +0.58) carries the lander to x ≈ 0.57. After that it only creeps back to x ≈ 0.30, still well outside the pad (|x| ≤ 0.2).

The weights explain this:
- **W1 row 3 (vy) is large.** Entries are ±0.4 to 0.69 on most units, and they feed main-engine-heavy columns of W3, so any downward speed pushes logit 2 above the others. b3[2] = +0.092 is also the largest output bias.
- **W1 row 1 (y) and W1 row 0 (x) are small.** Most entries are about 0.2 or less. Altitude therefore barely changes the main-engine decision, so the descent-rate target is about 0 at every height. Distance from the pad likewise produces almost no tilt-toward-centre command.
- **The side engines just jitter.** About 210 firings each of actions 1 and 3 mostly cancel out.

The result is a stable hover, which costs fuel and earns no landing bonus.

## The fix

I rewrite the network to implement the well-known Gymnasium heuristic lander:
- angle_targ = clip(0.5x + vx, ±0.4)
- A = 0.5·(angle_targ − angle) − angvel
- H = 0.5·(0.55|x| − y) − 0.5·vy

**Layer 1.** All of W1 and b1 are rewritten, so unused hidden units output exactly 0 and the old W2 rows for them stop mattering.
- **u0** = tanh(1.25x + 2.5vx). This is a soft-clipped angle_targ/0.4.
- **u1..u4** = tanh(0.1·angle), tanh(0.1·angvel), tanh(0.1·y), tanh(0.1·vy). The small scale keeps them in tanh's near-linear range.
- **u5** = tanh(legL + legR), the contact signal.
- **u6..u21** are 16 smooth step units, tanh(±10x − 10t) for t = 0.05, 0.15, …, 0.75. Their sum approximates |x|, with the offset at x = 0 removed through the bias.

**Layer 2.**
- **h2_0** = tanh(A).
- **h2_1** = tanh(H).
- **h2_2** = tanh(3·u5), the contact unit.

**Output.** logits = [0.04996 + 5·h2_2, tanh A, tanh H, −tanh A]. Since tanh is monotone and tanh(0.05) ≈ 0.04996, the argmax reproduces the heuristic's decision rule exactly:
- main engine (2) if H > |A| and H > 0.05;
- otherwise right engine (3) if A < −0.05;
- otherwise left engine (1) if A > 0.05;
- otherwise do nothing (0).

**After touchdown.** Once a leg touches, the contact unit adds about +4.9 to logit 0, so the lander does nothing, settles and goes to sleep.

All other W3 rows are zeroed, so the old layer-2 units have no effect.

EDITS:
W1 row 0  1.25 0 0 0 0 0 10 10 10 10 10 10 10 10 -10 -10 -10 -10 -10 -10 -10 -10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 0 -0.5 -1.5 -2.5 -3.5 -4.5 -5.5 -6.5 -7.5 -0.5 -1.5 -2.5 -3.5 -4.5 -5.5 -6.5 -7.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0.2
W2[1,0] = -5
W2[2,0] = -10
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
W2[14,0] = 0
W2[15,0] = 0
W2[16,0] = 0
W2[17,0] = 0
W2[18,0] = 0
W2[19,0] = 0
W2[20,0] = 0
W2[21,0] = 0
W2[0,1] = 0
W2[1,1] = 0
W2[2,1] = 0
W2[3,1] = -5
W2[4,1] = -5
W2[5,1] = 0
W2[6,1] = 0.01375
W2[7,1] = 0.01375
W2[8,1] = 0.01375
W2[9,1] = 0.01375
W2[10,1] = 0.01375
W2[11,1] = 0.01375
W2[12,1] = 0.01375
W2[13,1] = 0.01375
W2[14,1] = 0.01375
W2[15,1] = 0.01375
W2[16,1] = 0.01375
W2[17,1] = 0.01375
W2[18,1] = 0.01375
W2[19,1] = 0.01375
W2[20,1] = 0.01375
W2[21,1] = 0.01375
W2[0,2] = 0
W2[1,2] = 0
W2[2,2] = 0
W2[3,2] = 0
W2[4,2] = 0
W2[5,2] = 3
W2[6,2] = 0
W2[7,2] = 0
W2[8,2] = 0
W2[9,2] = 0
W2[10,2] = 0
W2[11,2] = 0
W2[12,2] = 0
W2[13,2] = 0
W2[14,2] = 0
W2[15,2] = 0
W2[16,2] = 0
W2[17,2] = 0
W2[18,2] = 0
W2[19,2] = 0
W2[20,2] = 0
W2[21,2] = 0
b2[0] = 0
b2[1] = 0.20217
b2[2] = 0
W3 row 0  0 1 0 -1
W3 row 1  0 0 1 0
W3 row 2  5 0 0 0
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
b3  0.04996 0 0 0
END_EDITS