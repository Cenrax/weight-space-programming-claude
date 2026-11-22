DIAGNOSIS: The policy has learned to hover. It holds vy near 0 at y≈0.75–1.1 and fires the main engine 58% of the time, with no altitude-dependent descent and no landing logic. It drifts to x≈0.6, creeps back, and never touches down before the 1000-step limit.

## Why it fails

**What the trace shows.** The lander leaves y=1.40 and is at y=1.12 by step 90. It then stays between y=1.13 and y=0.735 for the remaining 900 steps.

- Its vertical speed is held around vy ≈ −0.02 ± 0.03 the whole time. That is a descent of about 0.0005 per step.
- Both leg-contact inputs are 0 for the entire episode, so it never lands.
- It also drifts out to x≈+0.63 because vx starts at +0.58. That is far outside the pad, and it only slowly creeps back to x=0.28.
- The action counts are 579 main-engine steps plus 421 side-engine steps, and zero "do nothing" steps. It pays fuel cost every step and only "earns" shaping by dithering, ending at −47.

**What the weights suggest.** I could not run the network, so this attribution is my reading of the weights rather than a measured result.

- The vy input feeds many first-layer units with large weights, for example W1[3,71]=0.917, W1[3,62]=0.725, W1[3,11]=0.720 and W1[3,9]=−0.671.
- The y input (W1 row 1) mostly has small weights.
- So the main-engine logit acts like "fire whenever vy is a little negative", whatever the altitude. In effect it is a hover set-point at vy≈0.
- Nothing pushes vy toward a negative target that grows with height, so the policy never commits to descending.
- No unit makes "legs touching → engines off" dominant, so there is also no logic for settling to rest.

## The fix

I replace the policy with the classic LunarLander heuristic controller, built exactly from tanh units. All unused units are silenced: their first-layer rows and biases are set to 0, and their output weights (W3 rows) are set to 0.

**Layer 1** (small gains keep units 1, 2, 5, 6 almost linear):

| Unit | Formula | Role |
|---|---|---|
| h1[0] | tanh(1.25x + 2.5vx) | angle_targ ≈ 0.4·h1[0], a soft clip of 0.5x + vx to ±0.4 |
| h1[1] | tanh(0.1·angle) | angle |
| h1[2] | tanh(0.1·ang_vel) | angular velocity |
| h1[3], h1[4] | tanh(1 ± 2x) | an even pair; 0.38 − 0.25(h1[3]+h1[4]) ≈ 0.5 · 0.55|x| (an approximation of the hover target) |
| h1[5] | tanh(0.1y) | height |
| h1[6] | tanh(0.1vy) | vertical speed |
| h1[7] | tanh(2(legL + legR)) | leg contact |

**Layer 2:**
- **h2[0] = tanh(angle_todo)**, where angle_todo = (angle_targ − angle)·0.5 − ang_vel = 0.2·h1[0] − 5·h1[1] − 10·h1[2].
- **h2[1] = tanh(hover_todo)**, where hover_todo = 0.5(hover_targ − y) − 0.5vy = 0.3808 − 0.25(h1[3] + h1[4]) − 5·h1[5] − 5·h1[6].
- **h2[2] = tanh(3·h1[7])**, the contact flag (about 1 when a leg touches).

**Output logits:**
- L0 = tanh(0.05)
- L1 = A − 2C
- L2 = H − 2C
- L3 = −A − 2C

Here A = h2[0], H = h2[1] and C = h2[2].

**Why the argmax reproduces the heuristic.** Each composite tanh is an odd, increasing function, so comparisons survive it. The argmax therefore gives:
- main engine if hover_todo > max(|angle_todo|, 0.05);
- otherwise the left or right side engine if |angle_todo| > 0.05, by its sign;
- otherwise do nothing.

**Contact handling.** When a leg touches, the −2C term forces "do nothing". The lander can then come to rest and fall asleep, which ends the episode as a landing.

**What this changes in behaviour.** The controller now drives vy toward roughly −y, so it actually descends. It also tilts toward the pad, using a target built from x and vx.

EDITS:
W1 row 0  1.25 0 0 2 -2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1 0 0 0 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0.2
W2[1,0] = -5
W2[2,0] = -10
W2[3,0] = 0
W2[4,0] = 0
W2[5,0] = 0
W2[6,0] = 0
W2[7,0] = 0
W2[0,1] = 0
W2[1,1] = 0
W2[2,1] = 0
W2[3,1] = -0.25
W2[4,1] = -0.25
W2[5,1] = -5
W2[6,1] = -5
W2[7,1] = 0
W2[0,2] = 0
W2[1,2] = 0
W2[2,2] = 0
W2[3,2] = 0
W2[4,2] = 0
W2[5,2] = 0
W2[6,2] = 0
W2[7,2] = 3
b2[0] = 0
b2[1] = 0.380797
b2[2] = 0
W3 row 0  0 1 0 -1
W3 row 1  0 0 1 0
W3 row 2  0 -2 -2 -2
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
W3 row 64  0 0 0 0
W3 row 65  0 0 0 0
W3 row 66  0 0 0 0
W3 row 67  0 0 0 0
W3 row 68  0 0 0 0
W3 row 69  0 0 0 0
W3 row 70  0 0 0 0
W3 row 71  0 0 0 0
b3 0.04996 0 0 0
END_EDITS