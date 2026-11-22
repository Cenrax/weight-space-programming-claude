**DIAGNOSIS:** Policy is a "hover" local optimum: noop never wins (b3[0]=-0.098 lowest, b3[2]=+0.101 highest; 0 noops in 1000 steps), it only reacts to vy (W1 row 3 has the largest weights, |w| up to 0.9) and is nearly blind to y/x, so it holds vy≈0 at y≈1, drifts to x≈0.6, and times out.

## Why it fails

- **Action statistics in the trace:** 582 main-engine, 209 left, 209 right, **0 "do nothing"**. The output biases make noop the hardest action to pick (`b3 = [-0.098, 0.004, 0.101, -0.031]`), and the main-engine logit wins as soon as vy is slightly negative. The result is a duty cycle of ~58 % main engine, which is exactly the thrust needed to cancel gravity: the lander holds vy ≈ 0 and sinks only from 1.12 to 0.85 in 950 steps (it would need ~5000 more steps to reach the ground).
- **No altitude or position feedback:** the strongest first-layer weights are on vy (`W1 row 3`: 0.872, -0.898, 0.600, 0.598 …), while y (`row 1`) and x (`row 0`) only have small weights. So the network behaves like a pure vertical-velocity damper with no descent set-point, and a weak angle damper (actions 1 and 3 alternate symmetrically to keep |angle| < 0.05). Nothing produces a tilt that would create a horizontal thrust component toward the pad, so x drifts from 0.0 to 0.64 and stays at 0.4–0.6.
- Net effect: no crash, no landing, –65.7 return from shaping and fuel, truncated at 1000 steps. Evaluated on "comes to rest on the pad", it succeeds 0 % of the time.

## The fix: re-implement the reference heuristic controller inside the same MLP

I overwrite the network with a hand-designed controller (the well-known `heuristic()` from `lunar_lander.py`, with slightly tuned gains). The key observation is that greedy argmax over logits reproduces the heuristic's priority rule exactly:

- `L0 = 0` (noop reference)
- `L2 = tanh(2·hover_todo) − tanh(0.06)` (main engine)
- `L1 = tanh(2·angle_todo) − tanh(0.10)`, `L3 = −tanh(2·angle_todo) − tanh(0.10)` (side engines)

Because tanh is monotonic and the same gain is used, `argmax` selects main iff `hover_todo > |angle_todo|` and `hover_todo > 0.03`; otherwise the side engine iff `|angle_todo| > 0.05`; otherwise noop — exactly the heuristic's if/elif chain, with saturation of the tanh units irrelevant to the decision.

**Layer 1 (units 0–7, all others zeroed so they output exactly 0):**
- u0 = tanh(x + 2.4·vx): soft-clipped angle target, `angle_targ = 0.5·u0` (≈ 0.5x + 1.2vx, clipped to ±0.5).
- u1 = tanh(0.3·y), u2 = tanh(0.3·vy): near-linear copies of y and vy (rescaled ×3.33 / ×2.5 in layer 2).
- u3 = tanh(angle), u4 = tanh(ang_vel).
- u5 = tanh(5x − 1), u6 = tanh(−5x − 1): their sum plus 2·tanh(1) is a smooth |x|; `hover_targ = 0.4(u5+u6)+0.609` ≈ 0 for |x|<0.08, 0.22 at |x|=0.2, 0.6 for |x|≥0.5, so the lander hovers above the surface until it is centred and only touches down for |x| ≲ 0.12.
- u7 = tanh(5·legL + 5·legR): "a leg touches the ground" flag.

**Layer 2 (units 0–2):**
- v0 = tanh(hover_targ − 0.75·y − vy) = tanh(2·hover_todo): descend at vy ≈ −(0.06 + 0.75·y), i.e. fast when high, ≈ −0.1 (≈0.75 m/s) at touchdown.
- v1 = tanh(0.5·u0 − angle − 2·ang_vel) = tanh(2·angle_todo): PD control of the tilt toward the target, which makes the main engine push the lander back toward x = 0 and cancel vx.
- v2 = tanh(3·u7) ≈ 1 when a leg is in contact.

**Layer 3:** W3 row 0 → main logit, row 1 → +left / −right, row 2 → −5 on both side engines (fully disabled on the ground so the body can go to sleep) and −0.1 on the main engine (it only fires on contact as a cushion if vy < ≈ −0.2, or to take off again if it has come to rest beyond the pad edge, |x| > 0.2, where hover_targ > 0.22). Biases give the dead-bands 0.03 (main) and 0.05 (side).

At rest on the pad (y≈0.03, vy=0, |x|<0.2) all three engine logits are negative, so the policy outputs noop, the body sleeps, and the episode terminates with +100.

EDITS:
W1 row 0  1.0 0 0 0 0 5 -5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0 0 1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0 0 1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 -1 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0
W2[1,0] = -3.333
W2[2,0] = -3.333
W2[3,0] = 0
W2[4,0] = 0
W2[5,0] = 0.4
W2[6,0] = 0.4
W2[7,0] = 0
b2[0] = 0.609
W2[0,1] = 0.5
W2[1,1] = 0
W2[2,1] = 0
W2[3,1] = -1.0
W2[4,1] = -2.0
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
W3 row 0  0 0 1.0 0
W3 row 1  0 1.0 0 -1.0
W3 row 2  0 -5 -0.1 -5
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
b3  0 -0.1 -0.06 -0.1
END_EDITS