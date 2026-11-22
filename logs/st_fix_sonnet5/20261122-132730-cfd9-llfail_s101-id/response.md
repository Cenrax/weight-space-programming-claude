DIAGNOSIS: Original weights are essentially untrained noise; logits barely depend on x/vx/angle in a coherent way, so the craft just hovers (mostly firing the main engine) and drifts horizontally forever, never descending or centering on the pad (seen in the trace: y stays 0.8‑1.4 for 1000 steps, x drifts to 0.3‑0.6, episode ends by truncation with return ‑62).

**Why it fails:** Looking at the trace, action 2 (main engine) is chosen 583/1000 steps regardless of whether the craft is centered, and side-engine actions (1/3) fire almost randomly with respect to the sign of the angle error (e.g. at t=50 angle=+0.228, angvel=+0.252 — it should fire to reduce positive angle/ang.vel, picking action 3, which happens to be right, but a few steps later with similar sign it picks 2). There is no clear, consistent relationship between (x, vx, angle, ang_vel) and the chosen action — the weights were never trained for this task, so the policy neither corrects horizontal drift nor executes a controlled descent, and 1000 steps simply run out.

**Fix:** Rather than trying to nudge the existing random weights, I repurposed 3 hidden units (one per layer) to compute a small, well-understood PD/bang-bang landing law (based on the classic "heuristic" controller for this exact environment), and zeroed out everything else so the rest of the (unused) random weights contribute ~0 to the output.

Hidden-layer-1 unit 0 computes a "turn" signal:
`turn = 0.25*x + 0.5*vx - 0.5*angle - 1.0*ang_vel`
(drives the craft to tilt toward center and cancel rotation — same structure as the standard LunarLander heuristic's `angle_todo`).

Hidden-layer-1 unit 1 computes a "hover" signal:
`hover = -0.3*y - 1.0*vy`
(a proportional glide-slope: desired vy ≈ -0.3*y, brake main engine only when falling faster than that profile, otherwise free-fall — this naturally produces a smooth descent all the way to the pad).

Hidden-layer-1 unit 2 computes a saturating OR of leg contacts (`10*legL+10*legR` → ≈1 if either leg touches), used to force "do nothing" once grounded so the lander settles and goes to sleep (triggering the +100 termination) instead of bouncing/re-firing.

Layer 2 just amplifies/passes these three signals through (units 0,1,2), and the output layer builds the 4 logits so that:
- action 1 (left) wins when `turn` is sufficiently positive,
- action 3 (right) wins when `turn` is sufficiently negative,
- action 2 (main) wins when `hover` is positive and exceeds the turn-correction need,
- action 0 (do nothing) is default, and is forced strongly once any leg contacts the ground.

All other weights are left as-is, but since every row/column feeding the 61 unused hidden units in each layer is zeroed (and their biases zeroed), those units output exactly 0 and don't leak noise into the final logits.

EDITS:
W1 row 0  0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 -0.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 -1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  -0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  -1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 10.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 10.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  0 3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 0 5.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 4.0 0 -4.0
W3 row 1  0 0 4.0 0
W3 row 2  6.0 -6.0 -6.0 -6.0
b3  0 -0.1 -0.2 -0.1
END_EDITS