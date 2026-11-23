DIAGNOSIS: The policy has no altitude-dependent descent target. It drives vy to about 0 wherever it is, so it hovers at y≈1.0 for all 1000 steps, firing main on 58% of them, never lands, and is truncated. I replace it with a hand-built heuristic lander.

**Why it fails.** In the trace the lander keeps vy near 0 from step ~40 to step 999. Its height y only drifts from 1.40 to 0.94, and x wanders between 0.1 and 0.68. Main-engine firing (action 2) is chosen whenever vy dips slightly negative. Most of the vy input is carried by large-magnitude W1 row 3 weights (for example units 6, 8, 12, 13, 18, 40, 58). These feed W3 column 2, whose positive entries include rows 5, 13, 29, 35, 47 and 52. That pathway reads as "vy<0 → fire", with nothing that grows the allowed sink rate with height y.

The intended behaviour is to descend fast high up, slower near the ground, and land. The learned policy never commits to a descent; it oscillates around hover. With the 20%-weaker engine, hovering needs about 71% duty cycle, and the policy sits in this hover loop. It never touches down and never gets the +100 landing reward, and the per-step fuel cost makes the return negative.

**The fix.** I rebuild the network as the classic LunarLander heuristic, adapted for the weak engine. All unused hidden units are zeroed: their W1 columns and biases are 0, so they output tanh(0)=0. Layer-2 biases are 0, so the old weights have no effect.

Layer 1 (all units kept mostly in their near-linear range):
- **Unit 0, horizontal target:** u0 = tanh(1.25x + 2.5vx). Then 0.4·u0 is the target angle 0.5x + vx, softly clipped to ±0.4.
- **Unit 1, attitude damping:** u1 = tanh(−0.25·angle − 0.5·ang_vel), approximately 0.5(−angle − ang_vel).
- **Unit 2, vertical error:** u2 = tanh(−0.5vy − 0.225y). Main fires when vy < −0.45y − 0.1, which works out to:
  - about 0.5 s⁻¹ × height plus 0.75 m/s,
  - a descent gentle enough for the ~4 m/s² net braking available,
  - roughly 4 s total.
- **Unit 3, leg contact:** u3 = tanh(0.5(legL + legR)).
- **Units 4 and 5, distance from pad:** tanh(±3x − 1.5). Their sum gives an even, soft |x|-shaped term. This raises the hover target when the lander is off-pad, so it holds altitude until it has moved back over the pad.

Layer 2 combines these:
- **v0 ≈ 0.5·A**, where A = 0.5·(target angle − angle) − ang_vel is the heuristic's angle error.
- **v1 ≈ 0.5·H**, where H is the hover error including the off-pad term. A bias of 0.226 cancels the constant from units 4 and 5.
- **v2** is the leg indicator.

Output logits:

| Logit | Action | Value |
|---|---|---|
| L0 | do nothing | 0.05 + 0.5·v2 |
| L1 | left engine | 2·v0 |
| L2 | main engine | 2·v1 |
| L3 | right engine | −2·v0 |

Taking the argmax reproduces the heuristic exactly:
- main if H > |A| and H > 0.05;
- otherwise left if A > 0.05, right if A < −0.05;
- otherwise do nothing.

After touchdown the leg term makes "do nothing" win, so the lander can come to rest and go to sleep.

These edits have been reasoned through but not run in the environment.

EDITS:
W1 row 0  1.25 0 0 0 3 -3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.225 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 -1.5 -1.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 0 1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 0.125 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0.125 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0.226 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 2 0 -2
W3 row 1  0 0 2 0
W3 row 2  0.5 0 0 0
b3  0.05 0 0 0
END_EDITS