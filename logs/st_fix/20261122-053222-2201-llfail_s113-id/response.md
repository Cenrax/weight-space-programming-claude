DIAGNOSIS: The policy never descends. It treats vy≈0 as its goal and ignores altitude, firing the main engine 58% of the time, which slightly exceeds hover thrust. So it floats at y≈1.1–1.44 off the pad (x≈0.2–0.56) and stalls until the 1000-step limit.

## Why it fails

**What the trace shows.**
- Within about 50 steps, vy is driven to about 0. After that, y never decreases: it creeps from 1.14 up to 1.44, and vy stays slightly positive for most of the episode.
- The main engine fires 581 of 1000 steps. That is more than the share needed to cancel gravity, so the craft slowly climbs.
- Legs are never in contact. The episode ends by truncation with a return of −118.8.
- Laterally, the lander drifts to x≈0.56 and only slowly comes back to about 0.22. It is still well above the ground when time runs out.

**Where it shows in the weights.**
- The altitude input (W1 row 1) has only small weights, |w| up to about 0.4. The vy input (W1 row 3) has much larger ones, up to ±0.83. The network therefore behaves like a "hold vy≈0" regulator with almost no dependence on y. Nothing in it says "being high is bad, go down".
- The output biases favour the main engine (b3[2]=+0.12, the largest). Many hidden units push column 2 of W3 up. Together these produce the hover-forever behaviour.
- The side engines dither between actions 1 and 3 around angle≈0. They never commit to a tilt that would bring x back to 0.

## The fix

I rewired the network so that it computes the official Gymnasium heuristic lander exactly in structure, with tanh units used as near-linear elements and as gates.

**Layer 1.** All 64 units are zeroed except seven.
- u0 = tanh(1.25x + 2.5vx). Then 0.4·u0 is a soft-clipped version of angle_targ = clip(0.5x + vx, ±0.4).
- u1 = tanh(0.25·(−0.5·angle − ang_vel)). This is a linear term.
- u2 = tanh(0.25·(−0.5y − 0.5vy)). This is a linear term.
- u3 = tanh(1.5x + 1) and u4 = tanh(−1.5x + 1). Their combination 1.5232 − u3 − u4 is even in x and increases with |x|, so it acts as a stand-in for |x| in the hover target.
- u5 = tanh(5·legL + 5·legR). This is a leg-contact flag, 0 or 1.
- u6 = tanh(−0.25·vy). This is used in leg mode.

**Layer 2.** Let c = 2, M = 12. Define:
- A = 0.2·u0 + 4·u1 (the angle error to correct, called angle_todo in the heuristic).
- H = 4·u2 + 0.275·(1.5232 − u3 − u4) (the altitude error to correct, called hover_todo).

The five active units are:
- h0 = tanh(cA − M·u5)
- h1 = tanh(−cA − M·u5)
- h2 = tanh(cH − M·u5)
- h3 = tanh(4c·u6 + M·u5 − M)
- h4 = tanh(−M·u5)

**Output logits.**
- L0 = 0.0997, which equals tanh(c·0.05), the heuristic's 0.05 dead zone.
- L1 = h0 − h4
- L2 = h2 + h3 + 1
- L3 = h1 − h4

Without leg contact these reduce to:
- L1 = tanh(cA)
- L3 = −tanh(cA)
- L2 = tanh(cH)

The argmax then reproduces the heuristic's decision rule exactly:
- fire the main engine if H > |A| and H > 0.05;
- otherwise fire the left engine if A > 0.05, or the right engine if A < −0.05;
- otherwise do nothing.

With leg contact:
- L1 and L3 go to 0, so the side engines are off.
- L2 becomes tanh(−c·0.5·vy). The main engine fires only if the lander is falling faster than vy < −0.1.

So once it has landed and stopped moving, it stops all engines and the body falls asleep, which ends the episode as a successful landing. The remaining hidden units are neutralised: unused layer-1 units have zero input weights, so they output 0, and unused layer-2 units have zero output weights.

EDITS:
W1 row 0  1.25 0 0 1.5 -1.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.25 0 0 0 -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.125 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0.4
W2[1,0] = 8.0
W2[2,0] = 0
W2[3,0] = 0
W2[4,0] = 0
W2[5,0] = -12.0
W2[6,0] = 0
W2[0,1] = -0.4
W2[1,1] = -8.0
W2[2,1] = 0
W2[3,1] = 0
W2[4,1] = 0
W2[5,1] = -12.0
W2[6,1] = 0
W2[0,2] = 0
W2[1,2] = 0
W2[2,2] = 8.0
W2[3,2] = -0.55
W2[4,2] = -0.55
W2[5,2] = -12.0
W2[6,2] = 0
W2[0,3] = 0
W2[1,3] = 0
W2[2,3] = 0
W2[3,3] = 0
W2[4,3] = 0
W2[5,3] = 12.0
W2[6,3] = 8.0
W2[0,4] = 0
W2[1,4] = 0
W2[2,4] = 0
W2[3,4] = 0
W2[4,4] = 0
W2[5,4] = -12.0
W2[6,4] = 0
b2[0] = 0
b2[1] = 0
b2[2] = 0.8378
b2[3] = -12.0
b2[4] = 0
W3 row 0  0 1 0 0
W3 row 1  0 0 0 1
W3 row 2  0 0 1 0
W3 row 3  0 0 1 0
W3 row 4  0 -1 0 -1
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
b3  0.0997 0 1 0
END_EDITS