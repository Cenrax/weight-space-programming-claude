DIAGNOSIS: The policy hovers. It fires main (580/1000 steps) whenever vy goes slightly negative, so vy stays near 0. y barely matters to it and x barely steers it, so it drifts to x≈0.66, sinks only from 1.15 to 0.69, and never touches down before the 1000-step limit.

## Why it fails

**What the trace shows**
- By about step 40 the policy has driven vy to roughly 0. It then holds it in −0.05…+0.02 for the remaining 950 steps.
- Over those 950 steps y falls only from 1.15 to 0.69. The legs never touch the ground.
- Early on the lander picks up vx≈+0.6 and drifts to x≈0.66, far outside the pad (|x|≤0.2).
- It never builds up a deliberate tilt to fly back toward the pad. The angle stays within ±0.07 after step 100, and the side engines (actions 1 and 3) fire in an almost alternating jitter.
- The episode ends by truncation with return −46.

**What the weights suggest** (I can't run the network, so this is my best reading of the printed weights, not a verified attribution)
- The vy column (`W1 row 3`) has the largest first-layer weights (|w| up to 0.68). The main-engine logit has the largest output bias (`b3[2]=+0.105`). Together these make "main engine whenever falling at all" the dominant reflex.
- The y weights (`W1 row 1`, mostly |w|<0.4) and x weights (`W1 row 0`, mostly |w|<0.3) are small. That fits the trace:
  - the descent rate doesn't depend on altitude, so the lander never commits to landing;
  - position has almost no effect, so there is no x correction.
- The result is a policy that maximises the short-term velocity shaping reward by hovering, and runs out of time.

## The fix

I replace the policy with a network implementation of the Gymnasium heuristic lander. I zero all unused first-layer units (zero weights and zero bias give tanh(0)=0), so the old W2 weights coming from them become irrelevant.

**Layer 1** (all units nearly linear):

| Unit | Formula | Meaning |
|---|---|---|
| h0 | tanh(1.25x + 2.5vx) | angle_targ = 0.4·h0, a soft clip of 0.5x + vx to ±0.4 |
| h1 | tanh(0.5·angle) | ≈ angle/2 |
| h2 | tanh(0.5·ang_vel) | ≈ ang_vel/2 |
| h3 | tanh(0.2y) | ≈ y/5 |
| h4 | tanh(0.2vy) | ≈ vy/5 |
| h5, h6 | tanh(2x−1), tanh(2x+1) | 0.5(h5−h6) + 0.762 ≈ 0.55\|x\| (even function, hover target) |
| h7 | tanh(2(legL+legR)) | leg contact |

**Layer 2** (scale S=5):

| Unit | Formula | Heuristic quantity |
|---|---|---|
| g0 | tanh(5·H) | H = 0.25h5 − 0.25h6 + 0.381 − 2.5h3 − 2.5h4 = hover_todo |
| g1 | tanh(5·A) | A = 0.2h0 − h1 − 2h2 = angle_todo |
| g2 | tanh(3·h7) | leg contact |

**Output logits:**
- L0 = 10·tanh(0.25) + 20·g2. The first term equals the 0.05 threshold passed through the same tanh.
- L1 = 10·g1
- L2 = 10·g0
- L3 = −10·g1

**Why the argmax matches the heuristic exactly.** tanh is monotone, so taking the argmax over these logits reproduces the heuristic's rules:
- main if H > |A| and H > 0.05;
- otherwise right engine if A < −0.05, left engine if A > 0.05;
- otherwise do nothing.

**After touchdown.** Once a leg touches, the large bonus on L0 forces "do nothing". The heuristic has already slowed the descent by then, so the lander settles and goes to sleep. The hover target keeps the lander high while |x| is large, and the angle target steers it back over the pad before it descends.

EDITS:
W1 row 0 1.25 0 0 0 0 2.0 2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1 0 0 0 0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3 0 0 0 0 0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5 0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6 0 0 0 0 0 0 0 2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7 0 0 0 0 0 0 0 2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1 0 0 0 0 0 -1.0 1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0
W2[1,0] = 0
W2[2,0] = 0
W2[3,0] = -12.5
W2[4,0] = -12.5
W2[5,0] = 1.25
W2[6,0] = -1.25
W2[7,0] = 0
b2[0] = 1.904
W2[0,1] = 1.0
W2[1,1] = -5.0
W2[2,1] = -10.0
W2[3,1] = 0
W2[4,1] = 0
W2[5,1] = 0
W2[6,1] = 0
W2[7,1] = 0
b2[1] = 0
W2[0,2] = 0
W2[1,2] = 0
W2[2,2] = 0
W2[3,2] = 0
W2[4,2] = 0
W2[5,2] = 0
W2[6,2] = 0
W2[7,2] = 3.0
b2[2] = 0
W3 row 0 0 0 10 0
W3 row 1 0 10 0 -10
W3 row 2 20 0 0 0
W3 row 3 0 0 0 0
W3 row 4 0 0 0 0
W3 row 5 0 0 0 0
W3 row 6 0 0 0 0
W3 row 7 0 0 0 0
W3 row 8 0 0 0 0
W3 row 9 0 0 0 0
W3 row 10 0 0 0 0
W3 row 11 0 0 0 0
W3 row 12 0 0 0 0
W3 row 13 0 0 0 0
W3 row 14 0 0 0 0
W3 row 15 0 0 0 0
W3 row 16 0 0 0 0
W3 row 17 0 0 0 0
W3 row 18 0 0 0 0
W3 row 19 0 0 0 0
W3 row 20 0 0 0 0
W3 row 21 0 0 0 0
W3 row 22 0 0 0 0
W3 row 23 0 0 0 0
W3 row 24 0 0 0 0
W3 row 25 0 0 0 0
W3 row 26 0 0 0 0
W3 row 27 0 0 0 0
W3 row 28 0 0 0 0
W3 row 29 0 0 0 0
W3 row 30 0 0 0 0
W3 row 31 0 0 0 0
W3 row 32 0 0 0 0
W3 row 33 0 0 0 0
W3 row 34 0 0 0 0
W3 row 35 0 0 0 0
W3 row 36 0 0 0 0
W3 row 37 0 0 0 0
W3 row 38 0 0 0 0
W3 row 39 0 0 0 0
W3 row 40 0 0 0 0
W3 row 41 0 0 0 0
W3 row 42 0 0 0 0
W3 row 43 0 0 0 0
W3 row 44 0 0 0 0
W3 row 45 0 0 0 0
W3 row 46 0 0 0 0
W3 row 47 0 0 0 0
W3 row 48 0 0 0 0
W3 row 49 0 0 0 0
W3 row 50 0 0 0 0
W3 row 51 0 0 0 0
W3 row 52 0 0 0 0
W3 row 53 0 0 0 0
W3 row 54 0 0 0 0
W3 row 55 0 0 0 0
W3 row 56 0 0 0 0
W3 row 57 0 0 0 0
W3 row 58 0 0 0 0
W3 row 59 0 0 0 0
W3 row 60 0 0 0 0
W3 row 61 0 0 0 0
W3 row 62 0 0 0 0
W3 row 63 0 0 0 0
b3 2.449 0 0 0
END_EDITS