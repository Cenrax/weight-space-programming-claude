DIAGNOSIS: Policy hovers: main-engine logit wins whenever vy is slightly negative (b3[2]=0.088 largest bias, strong vy weights in W1 row 3, almost no altitude weight in W1 row 1), so it burns at ~58% duty, descends 0.0016/step and never reaches the pad in 1000 steps; lateral/attitude loops are weak.

## Why the current network fails

- **It is a hover controller, not a landing controller.** In the trace, from t≈100 onward vy stays between −0.03 and −0.09 and y falls only ~0.0016 per step (1.0 → 0.30 over 900 steps). Action 2 is chosen 580/1000 times — almost exactly the ~57% duty cycle needed to cancel gravity (thrust/weight ≈ 1.75). The lander therefore drifts down slowly and gets truncated at step 1000 at y = 0.30, still airborne.
- The weights show why: the main-engine output has the largest bias (`b3[2] = +0.088` vs ≈ −0.03 for the others), and the vy input (`W1 row 3`) has the biggest first-layer weights (±0.5…0.65), which via W2/W3 push logit 2 up as soon as vy is a little negative. The altitude input (`W1 row 1`) has only small weights (mostly |w| < 0.2), so being high above the pad creates no urge to descend; the policy reacts to velocity, not to height.
- Lateral/attitude control is poor: with vx = +0.58 at t=0 the net alternates 1/2/3 with tiny tilts, drifts out to x = 0.48 by t≈130, and takes ~800 steps to crawl back; the side-engine logits are driven by a noisy mixture of all inputs rather than by (angle target − angle − angular velocity).

## The fix: re-wire the net into an explicit landing controller

I repurpose 10 first-layer units and 3 second-layer units (all other hidden units get zero incoming weights and zero bias, so they output exactly 0 and are inert). The logits implement a PD "bang-bang" controller in the spirit of the environment's own heuristic, with argmax doing the arbitration:

First layer (inputs x,y,vx,vy,θ,ω,legL,legR):
- u0 = tanh(3.75x + 3.75vx) → clipped tilt target θ* = 0.4·u0 (tilt toward the pad / against lateral velocity, saturating at ±0.4 rad).
- u1 = tanh(−0.5θ − 0.5ω) ≈ ½(−θ − ω) (attitude error + damping).
- u2 = tanh(−0.25y − 0.5vy) ≈ ½(−0.5y − vy) (descent governor).
- u3..u8 = tanh(±10x − 1.5/−3.5/−5.5): a 6-step staircase S(x) = 0.6 + 0.1Σu ≈ |x| (saturating at 0.6), used as the hover-altitude target so the lander stays up while off-centre and only descends as it centres.
- u9 = tanh(2·legL + 2·legR): leg contact flag.

Second layer (all in tanh's linear range, logits are ½·true values):
- v0 = tanh(0.2u0 + u1) ≈ ½·angle_todo, angle_todo = θ* − θ − ω.
- v1 = tanh(0.15 + 0.025Σu3..8 + u2) ≈ ½·hover_todo, hover_todo = 0.5(S(x) − y) − vy.
- v2 = tanh(u9) ≈ 0.75 when any leg touches.

Output: L0 = 0.025 + 0.4·v2, L1 = v0, L2 = v1, L3 = −v0.
So: fire main if hover_todo > max(|angle_todo|, 0.05) (i.e. when vy < −0.5(y − S(x)) − 0.05: an exponential descent with ~90-step time constant, touchdown at ≈0.05 obs ≈ 0.4 m/s); otherwise fire left (action 1, +torque) if angle_todo > 0.05, right (action 3) if angle_todo < −0.05, else nothing. Signs verified against the source: action 1 applies +torque (angle increases), positive angle makes the main engine push toward −x, which is what θ* = +0.4·tanh(…) requests for x>0 or vx>0. Once a leg touches, L0 jumps to ≈0.32, above anything the other logits can produce at touchdown, so all engines stop and the lander settles and goes to sleep (+100). The |x|-dependent hover target keeps it hovering until |x| ≲ 0.15 before it is allowed to touch down, which keeps landings inside the pad.

EDITS:
W1 row 0  2.5 0 0 10 10 10 -10 -10 -10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  3.75 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 -1.5 -3.5 -5.5 -1.5 -3.5 -5.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 0.025 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 0.025 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0.025 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6  0 0.025 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 7  0 0.025 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 8  0 0.025 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 9  0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0.15 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 1 0 -1
W3 row 1  0 0 1 0
W3 row 2  0.4 0 0 0
b3  0.025 0 0 0
END_EDITS