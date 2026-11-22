DIAGNOSIS: The net never commits to landing. It drifts to x≈0.4–0.7 and hovers at y≈0.6–0.95, firing the main engine 72% of the time to hold vy≈0. It has no working "descend and centre" logic, so it ends by time-out at −83. I replace it with a hand-built PD lander.

## Why it fails

The trace shows the problem directly:
- **Early drift:** the initial push gives vx≈+0.6. The policy spends steps 0–80 drifting right to x≈0.54 while braking its fall.
- **Hover instead of descent:** from step ~60 on, vy stays at about 0 (±0.04). The lander sinks only ~0.0004 obs-units per step, from y=0.97 to y=0.59 over 900 steps.
- **No steering back to the pad:** x creeps from 0.73 to 0.35 but never comes near |x|≤0.2.
- **Engine use:** action 2 is chosen 725 times, which is exactly the duty cycle needed to cancel gravity with the 20%-weaker engine.

At the weight level, the output layer is biased toward thrust (b3[2]=+0.107 against b3[0]=−0.103). Many large-|W3| h2 units feed logit 2 with a sign opposite to logits 1 and 3. These units are driven by the vy weights in W1 row 3 (e.g. units 4, 19, 21, 23, 50, 62, with |w| up to 0.92).

The result is an altitude-holding loop, "fire whenever vy<≈0", with no altitude or x-error term pushing the lander down or toward x=0. Thrust and gravity reach a near-equilibrium, and the episode times out. Rewards hover around 0 per step plus fuel cost, giving a return of −83.

## The fix

I rewrite the network as the reference heuristic controller from lunar_lander.py, with extra vertical damping for the weaker engine. Thrust-to-weight is now about 1.4, so I use a vy gain of 0.8 instead of 0.5.

**Layer 1.** All other h1 units are zeroed (W1 rows and b1 rewritten), so they output exactly 0.
- h1[0] = tanh(1.25x + 2.5vx). This gives the target angle T = 0.4·h1[0], i.e. 0.5x + vx clipped to ±0.4.
- h1[2] = tanh(−0.1y − 0.16vy), so 5·h1[2] ≈ −0.5y − 0.8vy.
- h1[3] = tanh(−0.1·angle − 0.2·angvel), so 5·h1[3] ≈ −0.5·angle − angvel.
- h1[4] = tanh(5·legL + 5·legR). This is the contact flag.
- h1[5] = tanh(3x−1) and h1[6] = tanh(−3x−1). Their sum is an even bump. With a 0.5 scale it approximates a hover target ht ≈ 0.55|x|: about 0 at the pad, 0.11 at |x|=0.2, and 0.5 at |x|=0.5.

**Layer 2.**
- h2[0] = tanh(A), with A = angle_todo = 0.5T + (−0.5·angle − angvel).
- h2[1] = tanh(H), with H = hover_todo = 0.5ht − 0.5y − 0.8vy.
- h2[2] = leg-contact indicator.

**Outputs.** The logits are [0.05, A, H, −A], plus −10 on the side-engine logits and −0.08 on main thrust when a leg touches.

Argmax over these logits reproduces the heuristic exactly:
- Fire the main engine if H > |A| and H > 0.05.
- Otherwise fire left (action 1) if A > 0.05, or right (action 3) if A < −0.05.
- Otherwise do nothing.

tanh is monotonic, so these comparisons are not distorted.

**Expected behaviour.**
- **Descent:** the lander tilts to steer toward x=0 and holds a hover height of about ht−0.1 until it is near the pad. It then descends along vy ≈ −(0.5y+0.05)/0.8, touching down at about 0.3 m/s.
- **Braking margin:** the needed braking stays below the ~4 m/s² net thrust.
- **Touchdown:** once on the ground, the side engines are disabled and the main engine fires only if it is falling fast. The lander then settles and goes to sleep, which counts as success.

EDITS:
W1 row 0  1.25 0 0 0 0 3.0 -3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0 -0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 5.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 5.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 -1.0 -1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0.2
W2[1,0] = 0
W2[2,0] = 0
W2[3,0] = 5.0
W2[4,0] = 0
W2[5,0] = 0
W2[6,0] = 0
W2[0,1] = 0
W2[1,1] = 0
W2[2,1] = 5.0
W2[3,1] = 0
W2[4,1] = 0
W2[5,1] = 0.25
W2[6,1] = 0.25
W2[0,2] = 0
W2[1,2] = 0
W2[2,2] = 0
W2[3,2] = 0
W2[4,2] = 3.0
W2[5,2] = 0
W2[6,2] = 0
b2[0] = 0
b2[1] = 0.3808
b2[2] = 0
W3 row 0  0 1.0 0 -1.0
W3 row 1  0 0 1.0 0
W3 row 2  0 -10.0 -0.08 -10.0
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
b3  0.05 0 0 0
END_EDITS