DIAGNOSIS: Policy converged to a "hover forever" optimum: main engine wins by default (b3[2]=0.145 largest; most W3 rows favour col 2), so it fires 579/1000 steps, y climbs 1.40→1.74, never descends; lateral drift to x≈0.8 never corrected; no leg logic.

## Why the current network fails

The trace shows the classic hovering local optimum, not a crash:

- Action 2 (main engine) is chosen 579 of 1000 steps. The vertical speed is kept at ≈0 or slightly positive, so `y` *rises* from 1.399 (t=0) to 1.738 (t=999). The lander never comes down, the episode is truncated, and the return (−155) is mostly the −0.3/frame main-engine fuel penalty plus the distance shaping.
- The output layer is biased toward thrust: `b3 = [-0.075, -0.032, 0.145, -0.069]`, i.e. action 2 has by far the largest bias, and a large fraction of `W3` rows (0, 5, 12, 18, 44, 45, 48, 51, 53, 56, 60 …) have their largest positive entry in column 2. With tanh hidden units saturating near ±1 in the hover regime, the net logit for "fire main engine" stays positive almost regardless of the state.
- Lateral control is absent: the lander drifts from x=0.006 to x≈0.84 and then wanders between 0.6 and 0.84. Actions 1 and 3 (217 / 204 steps) are chosen in a nearly uncorrelated way with the sign of `vx`/`angle` (e.g. t=130–150: vx>0, angle>0, actions 1,3,1), so they just jitter the attitude rather than steer toward the pad.
- Nothing in the network uses the leg-contact inputs in a way that would lead to "do nothing and settle"; even if it touched down it would keep thrusting.

So the policy avoids the −100 crash penalty by never descending, and never gets the +100 landing or the x≤0.2 success condition.

## The fix: rewrite the network as an explicit landing controller

Because whole rows can be replaced, I repurpose 6 units of layer 1 and 3 units of layer 2 and silence everything else (all unused layer‑1 units get zero weights and zero bias, so they output exactly 0; W2 rows 0–5 only feed layer‑2 units 0–2 and b2 is zero elsewhere, so every unused layer‑2 unit outputs tanh(0)=0 and its W3 row is irrelevant). The result implements the well-known LunarLander heuristic controller (slightly tuned), using the argmax over logits to do the heuristic's comparisons exactly.

Layer 1 (tanh, small gains ⇒ near-linear where needed):
- u0 = tanh(2·x + 2.857·vx) → 0.35·u0 is the **target angle** (0.7x + vx) softly clipped to ±0.35 rad (tanh does the clipping).
- u1 = tanh(0.2·(−0.5·angle − ang_vel)) ≈ 0.2·(attitude error term).
- u2 = tanh(0.2·(−0.3·y − 0.5·vy)) ≈ 0.2·(descent-rate term): "fire if vy < −0.6y − 0.08".
- u3 = tanh(3x−1), u4 = tanh(−3x−1): u3+u4+2tanh(1) is a soft |x| bump, used to hold altitude when far from the pad.
- u5 = tanh(5·legL + 5·legR) ≈ 1 if any leg touches.

Layer 2:
- v0 = tanh(0.035·u0 + u1) ≈ 0.2·angle_todo, with angle_todo = 0.5·(target − angle) − ang_vel.
- v1 = tanh(u2 + 0.036·(u3+u4) + 0.0468) ≈ 0.2·(hover_todo − 0.04), hover_todo = 0.18·|x|bump − 0.3y − 0.5vy.
- v2 = tanh(5·u5) ≈ contact flag.

Output logits:
- L0 = 0 (do nothing)
- L1 = 50·v0 − 0.5 − 50·v2 ≈ 10·(angle_todo − 0.05) → fire left engine when angle_todo > 0.05 (this increases angle, as in the env's heuristic).
- L3 = −50·v0 − 0.5 − 50·v2 ≈ 10·(−angle_todo − 0.05) → fire right engine when angle_todo < −0.05.
- L2 = 50·v1 − 0.8·v2 ≈ 10·(hover_todo − 0.04) → main engine when hover_todo exceeds both the threshold and |angle_todo| (the argmax reproduces "hover_todo > |angle_todo| and hover_todo > thr" exactly).

With a leg in contact, the −50·v2 term kills the side engines and the −0.8 term stops the main engine unless the descent is hard (hover_todo > 0.12, i.e. vy < ≈ −0.24), so once on the pad the net outputs action 0, the lander stops, Box2D puts it to sleep, and the episode ends with +100 and |x| ≤ 0.2. Sanity checks: at the trace's t=0 state (vx=+0.58) the logits give action 1 (tilt to brake the rightward drift, target ≈ 0.32 rad); at rest on the pad (x=0.1, y≈0, legs 1 1) all of L1, L2, L3 are negative → action 0. The descent profile vy ≈ −(0.6y+0.08) gives ≈2.9 m/s at y=0.5 and ≈0.6–0.8 m/s at touchdown, with an 8→0 landing time of ~5 s, well inside the 1000-step limit, and leaves plenty of time for the angle/x loop (ẍ ≈ −0.7x − 2ẋ in obs units, well damped) to center on the pad.

EDITS:
W1 row 0  2.0 0 0 3.0 -3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.06 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.857 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 5.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 5.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 -1.0 -1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.035 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 0.036 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 0.036 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0 5.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0.0468 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 50.0 0 -50.0
W3 row 1  0 0 50.0 0
W3 row 2  0 -50.0 -0.8 -50.0
b3  0 -0.5 0 -0.5
END_EDITS