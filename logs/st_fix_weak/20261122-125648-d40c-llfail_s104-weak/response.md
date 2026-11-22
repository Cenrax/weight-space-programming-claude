DIAGNOSIS: Output bias and weights favour the main engine (127/158 steps). The lander hovers near y≈1, while side-engine corrections are too weak to cancel vx≈0.9. It never descends, drifts right and leaves the screen at x>1. It was tuned for the stronger 13.0 engine.

## Why the current network fails

**What the trace shows.** The lander never really descends:
- y goes from 1.40 to about 0.98 and then climbs back to 1.13.
- vy stays near 0, or even positive, from step 60 onward.

**Main engine dominates.** The network fires the main engine on 127 of 158 steps.
- The output bias `b3[2]=+0.145` and many large positive `W3[:,2]` weights (rows 0, 3, 5, 7, 18, 23, 45, 48, 51, 53) put the main-engine logit on top in almost every state.
- With the weaker engine (10.4), constant firing roughly hovers rather than climbs. So the policy sits around y≈1 at full throttle.

**Horizontal drift is never fixed.**
- The initial push gave vx=+0.58, which grew to about 0.9.
- The tilt correction comes far too late and too weakly. The angle only reaches +0.3 after step 80, and side-engine use is sporadic (15 and 16 firings).
- The lander keeps sliding right and exits at x=+1.0 (terminated with −100).

**Leg contact is ignored.** The network has no clean logic to stop firing once the legs touch, which is needed for the lander to fall asleep.

## The fix: hand-wire the classic LunarLander heuristic into the net, retuned for the weaker engine

**Clearing the old network.**
- I zero all of W1 and b1 except 6 hidden units, so all other hidden units output tanh(0)=0.
- I zero b2 and use only 3 second-layer units, so all other layer-2 units also output 0.

**Layer 1 (inputs → features):**

| Unit | Formula | Meaning |
|---|---|---|
| u0 | tanh((0.5x+vx)/0.35) | Soft-clipped target angle: angle_targ = 0.35·u0 (max tilt ≈0.35 rad, preserving vertical thrust margin) |
| u1 | tanh(−0.1·angle − 0.2·angvel) | ≈ 0.2·(−0.5·angle − angvel), kept in the linear range |
| u3 | tanh(5x−0.75) | Together with u4, a smooth \|x\| bump |
| u4 | tanh(−5x−0.75) | Hover target ≈0.25·(u3+u4+1.27): keeps altitude when off-pad, ≈0 near the centre |
| u5 | tanh(−0.05y − 0.095vy) | ≈ 0.1·(−0.5y − 0.95vy). The vy gain is raised from 0.5 to 0.95, so the target descent speed drops from ≈1.1·h to ≈0.6·h per second. The 4 m/s² net deceleration of the weak engine can always brake in time, and touchdown speed is ≈0.4 m/s. |
| u6 | tanh(10·(legL+legR) − 5) | ±1 leg-contact flag |

**Layer 2:**
- v0 = tanh(2A), where A = 0.5·angle_targ − 0.5·angle − angvel is the heuristic's "angle to do".
- v1 = tanh(2H), where H = 0.5·(hover_targ − y) − 0.95·vy is the "hover to do".
- v2 = tanh(2·u6).

**Logits:**
- logit1 = 10·v0 and logit3 = −10·v0.
- logit2 = 10·v1.
- logit0 = 10·tanh(0.1) + 10·(v2 + 0.964).

**Why this reproduces the heuristic exactly.** v0 and v1 pass through the same odd, monotone function, so the argmax gives:
- main engine iff H > |A| and H > 0.05;
- otherwise right engine if A < −0.05, left engine if A > 0.05;
- otherwise do nothing.

**After touchdown.** Once a leg touches, logit0 gains about +19, so the policy always does nothing. The lander can then settle and fall asleep, which counts as success.

**Sanity check on the step-0 state of the trace.**
- A = 0.30 and H = −0.20, so the policy fires the left engine.
- That tilts the lander to a positive angle, which pushes it left against vx>0, as intended.

EDITS:
W1 row 0  1.4286 0 0 5 -5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.857 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0 -0.095 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 -0.75 -0.75 0 -5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.35 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6  0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0.3176 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 10 0 -10
W3 row 1  0 0 10 0
W3 row 2  10 0 0 0
b3  10.6367 0 0 0
END_EDITS