DIAGNOSIS: Policy never descends: output bias b3[2]=0.135 plus vy-driven units push "fire main" (577/1000 steps) whenever vy<0, so it hovers/climbs (y 1.16→1.77) and drifts to x≈0.74; no altitude or x-position term ever lowers it. Time-out, no landing.

## Why the current network fails

The recorded episode shows the core problem directly: the lander starts at y≈1.4 with vy≈−0.5, fires the main engine almost continuously (action 2 at 577 of 1000 steps), arrests the fall by t≈40, and from then on its altitude *rises* monotonically (y = 1.16 at t=40 → 1.77 at t=999). It never gets near the ground, never touches a leg, and the episode is truncated at 1000 steps with −147.8 (fuel costs and the angle/side-engine chatter you see at t=50–110, where it reached angle 0.256 and x drifted to 0.74).

In the weights, the "fire main" output (column 2) is the favoured action: b3[2] = +0.135 is the largest output bias (the others are −0.068, −0.053, −0.044), and the hidden units with the largest positive W3[:,2] entries (units 8, 10, 31, 43, 58: 0.27–0.37) are fed by units whose dominant first-layer inputs are vy (W1 row 3 has the largest magnitudes in the whole first layer: −0.839, 0.699, 0.649, 0.641, −0.596 …). The policy has essentially learned "any downward velocity ⇒ fire main", which is a hover reflex, not a landing controller. The y input (W1 row 1) and the x input (row 0) have small weights everywhere, so nothing in the network makes the lander want to go *down* or back toward x=0 — hence the slow drift to x≈0.74 and the endless hover. The sporadic 1/3 actions are angle corrections that keep it upright but do not change the outcome.

## The fix: re-wire the network into the reference landing heuristic

I repurpose the network to implement (a tanh approximation of) the heuristic controller shipped with `lunar_lander.py`:

- `angle_targ = clip(0.5·x + vx, −0.4, 0.4)`
- `angle_todo = 0.5·(angle_targ − angle) − ang_vel`
- `hover_targ = 0.55·|x|`, `hover_todo = 0.5·(hover_targ − y) − 0.5·vy`
- if a leg touches: `angle_todo = 0`, `hover_todo = −0.5·vy`
- action = argmax(0.05, angle_todo, hover_todo, −angle_todo) over actions (0,1,2,3), which is exactly the heuristic's if/elif chain.

Layer 1 (only units 0–6 are used; all other units get zero weights and zero bias so they output exactly 0):
- u0 = tanh(1.5x + 3vx): soft clip, angle_targ ≈ 0.4·u0
- u1 = tanh(0.25·angle + 0.5·ang_vel) ≈ 0.5·(0.5·angle + ang_vel)
- u2 = tanh(3x − 1.5), u3 = tanh(−3x − 1.5): soft-ReLU pair, 0.55|x| ≈ 0.34·(u2+u3+1.81)
- u4 = tanh(0.3y) ≈ 0.3y, u5 = tanh(0.125vy) ≈ 0.125vy
- u6 = tanh(20·(legL+legR) − 10): −1 in the air, +1 with any leg on the ground

Layer 2 (units 0–3 used; rows of W3 for units 4–63 are zeroed so they are inert):
- z0 = tanh(0.1u0 − u1) ≈ angle_todo/2
- z1 = tanh(0.085u2 + 0.085u3 + 0.154 − 0.833u4 − 20u6 − 20) ≈ hover_pos/2 in the air, saturates to −1 on the ground (the −20u6−20 term is 0 in the air, −40 on contact)
- z2 = tanh(−0.5u5) ≈ −vy/16
- z3 = tanh(10u6) = ±1 leg flag

Output layer: logit0 = 0.05 (the heuristic's dead-band); logit1 = 2z0 − 5z3 − 5 (= angle_todo in the air, ≈ −10 on contact); logit3 = −2z0 − 5z3 − 5; logit2 = 2z1 + 8z2 + z3 + 1 (= hover_todo in the air; = −0.5·vy on contact, so after touchdown the main engine fires only if vy < −0.1 and the side engines never fire, letting Box2D put the lander to sleep). Everything is scale-free, so the tanh linearisations (hidden pre-activations stay within ≈±0.4) only slightly compress large values without changing the decision structure. I checked it on the first state of the trace: logits ≈ (0.05, 0.31, −0.37, −0.31) → action 1 (tilt to kill the +0.58 vx), which is what the reference heuristic does there.

EDITS:
W1 row 0  1.5 0 3 -3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0 0.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0 0.125 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 -1.5 -1.5 0 0 -10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0.1
W2[0,1] = 0
W2[0,2] = 0
W2[0,3] = 0
W2[1,0] = -1.0
W2[1,1] = 0
W2[1,2] = 0
W2[1,3] = 0
W2[2,0] = 0
W2[2,1] = 0.085
W2[2,2] = 0
W2[2,3] = 0
W2[3,0] = 0
W2[3,1] = 0.085
W2[3,2] = 0
W2[3,3] = 0
W2[4,0] = 0
W2[4,1] = -0.8333
W2[4,2] = 0
W2[4,3] = 0
W2[5,0] = 0
W2[5,1] = 0
W2[5,2] = -0.5
W2[5,3] = 0
W2[6,0] = 0
W2[6,1] = -20
W2[6,2] = 0
W2[6,3] = 10
b2[0] = 0
b2[1] = -19.8461
b2[2] = 0
b2[3] = 0
W3 row 0  0 2 0 -2
W3 row 1  0 0 2 0
W3 row 2  0 0 8 0
W3 row 3  0 -5 1 -5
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
b3  0.05 -5 1 -5
END_EDITS