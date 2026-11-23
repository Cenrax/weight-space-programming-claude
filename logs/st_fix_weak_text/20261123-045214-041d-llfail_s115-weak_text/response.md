DIAGNOSIS: The policy hovers instead of landing. Its main-engine logit cancels any downward velocity and has no altitude term pulling it toward the pad. It sits at y≈1.1→0.75 with vy≈0 for 1000 steps and is truncated without touching down.

## Why it fails

**What the trace shows.** The lander never comes close to the ground:
- vy stays within about ±0.05 for the whole episode, from step ~40 to step 999.
- y only creeps from 1.14 to 0.75.
- The main engine fires on 579 of 1000 steps, and side engines on 416. Most of that is wasted chatter: action 1 and action 3 alternate on near-zero angles.
- It also drifts out to x≈0.65 and slowly back, because lateral correction is weak.
- The episode ends by truncation with return −52.

**Which weights cause it.** The vy input (W1 row 3) has much larger weights than the y input (W1 row 1):
- vy: e.g. W1[3,53] = −0.778, W1[3,46] = 0.637, W1[3,10] = 0.632, W1[3,59] = 0.547.
- y: mostly below 0.3 in magnitude, peaking near 0.45.

The output bias b3[2] = +0.104 favours main thrust. As a result, any slightly negative vy is answered with main engine, and nothing in the network asks for a descent profile that depends on height. The weaker 10.4 engine needs about a 71% duty cycle to hold altitude (versus about 57% at 13.0). The learned vy-feedback just fires more often and keeps its hover equilibrium, so the lander never commits to landing.

## The fix: hand-built controller embedded in the network

I replace the network with an exact implementation of the Gymnasium heuristic lander. The descent line is re-tuned for the weaker engine, and the main and side engines are cut once a leg touches down.

**Control law** (s = observation):
- Angle target, soft-clipped: `targ = 0.4·tanh((0.5x+vx)/0.4)`.
- Angle error: `A = 0.5(targ − angle) − angvel`.
- Height error: `H = −0.6y − 0.9vy + 0.33|x|`.
- The vy gain is raised from the heuristic's 0.5 so the descent line is shallower. In true units it is v ≈ −(0.75h + 0.4 m/s), whose braking demand stays within the net ~4 m/s² that the weaker engine provides.
- The |x| term keeps the lander higher while it is off-pad.

**How the network computes it.** The logits are [0.05 + 10·leg, A, H, −A]. The argmax then gives:
- main engine if H > |A| and H > 0.05;
- action 1 if A > 0.05, or action 3 if A < −0.05;
- otherwise do nothing;
- always do nothing once a leg is in contact.

**Layer 1** (all other layer-1 units are zeroed, so they output 0):
- u0 = tanh(1.25x + 2.5vx) gives the angle target.
- u1 ≈ −0.05·angle − 0.1·angvel (linear regime).
- u2 ≈ −0.06y − 0.09vy (linear regime).
- u3 and u4 = tanh(3x ∓ 1.5). Together they form a bump that approximates |x|.
- u5 = tanh(2(legL + legR)).

**Layer 2** (scaled down by 0.2 so tanh stays nearly linear):
- V0 = 0.2A.
- V1 = 0.2H.
- V2 = the leg indicator.

**Output:** logit1 = 5V0, logit3 = −5V0, logit2 = 5V1, and logit0 = 0.05 + 10V2.

EDITS:
W1 row 0  1.25 0 0 3 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.06 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.09 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 -1.5 1.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.04 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 0.0383 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 -0.0383 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0.0693 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 5 0 -5
W3 row 1  0 0 5 0
W3 row 2  10 0 0 0
b3  0.05 0 0 0
END_EDITS