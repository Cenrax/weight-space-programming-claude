DIAGNOSIS: Main-engine logit dominates (b3[2]=+0.107 is the largest bias, most W3[:,2] weights pair with vy-driven units), so it fires main whenever vy<≈-0.03 and hovers at y≈0.7–1.4 forever; there is no x/vx→tilt steering, so it drifts to x≈0.6 (off pad) and times out.

## Why the current network fails

The trace shows the signature of a "hover-and-drift" policy:

- Vertical: after step ~40 the lander is kept at vy ≈ -0.05…+0.02 for 950 steps, sinking from y=1.13 to only y=0.73. Main engine is chosen 579/1000 steps. The output layer is tilted toward action 2: `b3[2]=+0.107` is the largest output bias (vs -0.103 for "do nothing"), and the hidden units that carry vy information (e.g. W1 row 3 has the largest first-layer weights: -0.917 into unit 4, +0.725 into 19, -0.720 into 21, -0.652 into 50 …) feed W3 rows with strong positive weight on column 2 (rows 0, 3, 4, 10, 22, 32, 33, 34 …). The net effect is a vy-thermostat: as soon as vy drops a little below zero the main engine wins the argmax, so the lander can never build up a descent rate. It never gets a leg on the ground, never collects the +100 and never sleeps → truncation at 1000 steps, return -47.
- Horizontal: with vx=+0.58 at t=0 the policy should tilt the lander to a positive angle and thrust; instead it dithers between actions 1/3 (213 vs 208 uses, almost symmetric), angle wanders (+0.24 at t=70) and x drifts monotonically to 0.63 by step 230 – outside the pad (|x|≤0.2). No hidden unit computes a sign-consistent function of x and vx that is routed to the side-engine logits, so there is no position feedback.

So the failure is structural (wrong feedback gains / priorities), not a small glitch; the cleanest fix is to re-wire the network into a known-good controller.

## The fix: re-implement the LunarLander heuristic controller in the MLP

I rebuild the whole network so it computes (greedy argmax of) the classic heuristic:

```
angle_targ = 0.4·tanh(2.5x + 3.75vx)          # soft clip of (x + 1.5vx) to ±0.4
A = 0.6·(angle_targ − angle) − ang_vel         # angle_todo
hover_targ ≈ 0.65·[tanh(3x−1)+tanh(−3x−1)+1.523]   # even "|x|" bump ≈ 0.55…1.0·|x|
H = 0.5·(hover_targ − y) − 0.5·vy              # hover_todo
if a leg touches:  A := 0,  H := −0.5·vy
action = 2 if H > |A| and H > 0.05; else 3 if A < −0.05; else 1 if A > 0.05; else 0
```

Layer 1 (only units 0–7 used, all others get zero weights and bias so they output exactly 0):
u0=tanh(0.1y), u1=tanh(0.1vy), u2=tanh(0.1·angle), u3=tanh(0.1·ang_vel) (≈ linear), u4=tanh(2.5x+3.75vx) (angle-target clip), u5=tanh(5·legL+5·legR) (leg gate: 0 in flight, ≈1 on contact), u6=tanh(3x−1), u7=tanh(−3x−1) (together with the constant 1.523 they form an even bump ≈ |x|).

Layer 2 (units 0–3; all others have zero inputs and zero bias → output 0):
v0 = tanh(4A − 12·g) → left-engine score, v1 = tanh(−4A − 12·g) → right-engine score, v2 = tanh(4H − 12·g) → main engine in flight, v3 = tanh(−2vy + 12g − 12) → main engine after touchdown (−0.5vy·4). The ‑12·g term saturates the flight units to −1 once a leg touches, and +12g−12 un-gates v3 only then.

Layer 3: logit1 = 1+v0, logit3 = 1+v1, logit2 = 2+v2+v3, logit0 = 1+tanh(0.2) = 1.1974 (constant). In flight v3≈−1, so logit2 ≈ 1+tanh(4H), logit1 ≈ 1+tanh(4A), logit3 ≈ 1+tanh(−4A); since tanh is monotone with the same gain everywhere, argmax reproduces exactly "main if H>|A| and H>0.05, else side engine if |A|>0.05, else nothing". On the ground logit1=logit3=0 and logit2 ≈ 1+tanh(−2vy) > 1.1974 only if vy<−0.1, so the lander sits still, Box2D puts it to sleep and the episode ends with +100.

Sanity check on the recorded first state (x=.006, y=1.40, vx=.58, vy=−.53, ang=−.007, ω=−.13): u4≈0.975, A≈0.37, H≈−0.44 → logits ≈ [1.20, 1.90, 0.06, 0.10] → action 1 (tilt nose to +angle so the main engine pushes back toward x=0), which is what the heuristic does. The x/vx gains (1.0, 1.5) are a bit stiffer than the stock heuristic (0.5, 1.0) and hover_targ is raised to ≈|x| so the lander hovers a few tenths above the pad until |x| ≲ 0.15 before touching down, which keeps the final x inside the flags.

EDITS:
W1 row 0  0 0 0 0 2.5 0 3 -3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  0 0 0 0 3.75 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 0 -1 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0 0 -20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  0 0 -20 -20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  -24 24 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  -40 40 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0.96 -0.96 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  -12 -12 -12 12 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6  0 0 1.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 7  0 0 1.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0 1.98 -12 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 1 0 0
W3 row 1  0 0 0 1
W3 row 2  0 0 1 0
W3 row 3  0 0 1 0
b3  1.1974 1 2 1
END_EDITS