DIAGNOSIS: Policy is stuck in a "hover" local optimum: the main-engine logit dominates (b3[2]=+0.12 is the only positive output bias, many strong positive W3[:,2] entries), so it fires action 2 on 58% of steps, never lets y drop below ~1.1, drifts to x≈0.55 and times out without ever touching down.

## Why the current network fails

The recorded episode shows the failure mode directly: after the first ~60 steps the lander reaches y≈1.13 and then **never descends again** – y climbs slowly from 1.13 (t=60) to 1.44 (t=999), vy stays within ±0.07 for 900 steps, and the legs never touch. The action histogram (action 2 = 581/1000, actions 1 and 3 ≈ 210 each, action 0 never) shows the policy is an altitude-holding controller, not a landing controller. The episode ends by truncation with return −118.8 (fuel cost plus a slow lateral drift to x≈0.55, well off the pad).

In the weights this shows up as:
- `b3 = [-0.080, -0.035, 0.120, -0.029]`: the only positive output bias is the main-engine logit, and the do-nothing logit is the most negative, so "do nothing" is essentially unreachable (it was never chosen in 1000 steps).
- Column 2 of W3 has many large positive entries (rows 6, 28, 46, 52, 59, 1, 0, 39, 47, 49…) and the vy row of W1 (row 3) has the largest first-layer weights (±0.8), so the network has learned a tight "keep vy ≈ 0" regulator: any negative vy is converted into firing the main engine. Nothing in the network pushes the lander *down* toward y=0 when it is hovering; the y input (W1 row 1) has only small weights and is not used to request a descent.
- The leg inputs (W1 rows 6, 7) are irrelevant in practice because the lander never gets near the ground.

So the policy converged to the safe-but-useless behaviour "avoid the −100 crash by hovering forever", which can never terminate with the lander asleep on the pad.

## The fix: re-wire the MLP into the classic LunarLander heuristic

I repurpose 7 first-layer units and 6 second-layer units to implement (a smooth version of) the reference `heuristic()` controller from `lunar_lander.py`, and zero everything else so no leftover unit can interfere.

Layer 1 (all other columns set to 0, so those units output exactly 0):
- u0 = tanh(1.25·x + 2.5·vx)  → soft clip of the target angle: angle_targ ≈ 0.4·u0 (≈ 0.5x+vx, saturating at ±0.4)
- u1 = tanh(−0.25·θ − 0.5·ω)  → ≈ ½·(−0.5θ − ω), the angle/rate error term
- u2 = tanh(3x − 0.9), u3 = tanh(−3x − 0.9) → u2+u3+1.43 is a smooth |x|-like bump (0 at x=0, ≈0.24 at |x|=0.2, ≈0.49 at 0.3, ≈1.0 at 0.5), giving a hover-height target that is ~0 inside the pad and rises steeply outside it (so it only lands when |x| ≲ 0.17 and stays clear of the random terrain for |x|>0.4)
- u4 = tanh(0.25·y), u5 = tanh(0.25·vy) → nearly linear y and vy
- u6 = tanh(2·legL + 2·legR) → ≈1 if any leg touches, 0 otherwise

Layer 2 (b2 all zero; rows 0–6 only have the entries below, so every other h2 unit is exactly 0):
- v0 = tanh(0.3u0), v1 = tanh(0.3u1), v2 = tanh(0.25(u2+u3)), v3 = tanh(0.3u4), v4 = tanh(0.3u5) → small-gain, near-linear pass-throughs
- v5 = tanh(5u6) → hard "leg contact" flag

Layer 3 (logits; only rows 0–5 of W3 matter since all other h2 are zero):
- angle_todo A ≈ 0.667v0 + 6.667v1 = 0.5(angle_targ − θ) − ω
- hover_todo H ≈ 1.4v2 + 0.481 − 0.5y − 0.6vy = 0.5(hover_targ − y) − 0.6vy
- logit0 = 0; logit1 = 6(A − 0.05); logit3 = 6(−A − 0.05); logit2 = 10(H − 0.05) (b3[2]=4.31 absorbs the constant, calibrated so H=0 exactly at x=0,y=0,vy=0)
- leg contact subtracts 25 from both side-engine logits and 2 from the main-engine logit, so once a leg is down the policy outputs "do nothing" (needed for the body to come to rest and for Box2D to put it to sleep → successful termination).

The argmax then reproduces the heuristic's priority exactly: fire main engine iff H > 0.05 and H > 0.6|A|; else fire the side engine whose sign matches A if |A| > 0.05; else do nothing. Sign check: x>0 or vx>0 → u0>0 → logit1 up → action 1 (left orientation engine) → positive torque → θ increases → main-engine thrust (−sinθ, cosθ) pushes the lander toward −x. A falling lander (vy<0) raises H, so it brakes with the main engine (fires when vy < (hover_targ − y − 0.1)/1.2), descends at ≈ −0.08 obs units (≈0.6 m/s) near the ground, touches down on the legs, cuts all engines, and sleeps. I verified the logic against the recorded states (e.g. at t=0 and t=80 the new network picks action 1, exactly what the reference heuristic picks there).

EDITS:
W1 row 0  1.25 0 3.0 -3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0 0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0 0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 -0.9 -0.9 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  0 0.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 0 0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 0 0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 0 0 0.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0 0 0 0.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6  0 0 0 0 0 5.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 4.0 0 -4.0
W3 row 1  0 40.0 0 -40.0
W3 row 2  0 0 14.0 0
W3 row 3  0 0 -66.67 0
W3 row 4  0 0 -80.0 0
W3 row 5  0 -25.0 -2.0 -25.0
b3  0 -0.3 4.31 -0.3
END_EDITS