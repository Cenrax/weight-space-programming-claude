**DIAGNOSIS:** Policy is a "hoverer": the main-engine logit (b3[2]=+0.089 vs b3[0]=-0.081, plus vy-driven units such as W1[3,9]=-0.72→W3[9,2]=+0.18) wins whenever vy<≈-0.03, so it holds vy≈0, sinks only 0.6 units in 1000 steps, drifts to x≈0.6 and never lands (truncated, -62).

## Why it fails

The trace shows the classic local optimum of LunarLander: the lander never crashes, but it never lands either.

- From t≈40 on, `vy` stays between about -0.06 and +0.04 and `y` creeps from 1.14 to 0.78 over 950 steps (≈0.0004/step). Action 2 is chosen 583/1000 times – almost exactly the ~57 % duty cycle that cancels gravity (main-engine Δvy ≈ +0.047/step vs gravity −0.027/step). It is a thrust-balanced hover, not a descent.
- The output layer is biased toward thrust: `b3[2]=+0.089` is the largest bias while `b3[0]=-0.081` (noop) is the smallest, so any small negative `vy` tips the argmax to action 2. Several first-layer units are strongly driven by `vy` (row 3 of W1 has the largest weights of the whole layer: −0.605, −0.722, −0.756, −0.730 …), and several of them feed action 2 positively (e.g. unit 9: `W3[9,2]=+0.182`, unit 2: `W3[2,2]=+0.126`), giving the "fire as soon as I'm falling" reflex.
- Horizontal control is weak/slow: `x` drifts from 0.0 to 0.63 before it is turned around and is still 0.33 at t=999; the side-engine actions are used in an almost random alternation (210/207) that mostly fights angular noise rather than steering toward the pad.
- Net result: no leg contact ever happens, episode ends by the 1000-step time limit with return −62.

## The fix: re-wire the network as an explicit landing controller

Since the hidden units carry no usable structure, I repurpose the whole net. All first-layer units except 0–7 get zero weights and zero bias (so they output exactly tanh(0)=0 and can be ignored), and the second layer uses only units 0, 1, 2, each of which becomes one action's logit through W3; noop's logit is fixed at 0.

**Layer 1 features** (small gains so tanh is ≈ linear where needed):
- u0 = tanh(2.5(x+vx)) → target angle θ_t = 0.4·u0 (soft-clipped to ±0.4 rad; x>0 or vx>0 → tilt positive so the main engine pushes toward −x)
- u1 = tanh(0.5θ) ≈ θ/2, u2 = tanh(0.5ω) ≈ ω/2
- u3 = tanh(0.3y) ≈ 0.3y, u4 = tanh(0.3vy) ≈ 0.3vy
- u5 = tanh(20(x−0.12) − 15(legL+legR)), u6 = tanh(−20(x+0.12) − 15(legL+legR)): hover-altitude steps, giving ht = 0.3(u5+1)+0.3(u6+1) ≈ 0 inside |x|<0.1, ≈0.6 outside |x|>0.2, and switched off as soon as a leg touches.
- u7 = tanh(5(legL+legR) − 3): leg-contact flag (−0.995 / +0.96).

**Layer 2** (pre-activations):
- unit 0: 5·(A − 0.05) − 10(u7+0.995), with A = θ_t − θ − ω (angle_todo)
- unit 2: 5·(−A − 0.05) − 10(u7+0.995)
- unit 1: 5·(H − 0.025), with H = 0.5(ht − y) − 0.5vy (hover_todo)

**Output**: logit0 = 0, logit1 = tanh(unit0), logit2 = tanh(unit1), logit3 = tanh(unit2). Because tanh is monotonic and all three use the same scale, the greedy action is exactly argmax(0, A−0.05, H−0.025, −A−0.05): fire the main engine iff H exceeds both the threshold and |A|, otherwise fire the side engine in the direction of A, otherwise do nothing — the same decision logic as the environment's reference heuristic.

Behaviour: it free-falls until vy drops below the profile vy_target = ht − y − 0.05, then rides that profile down (bang-bang main engine), landing at ≈0.05–0.1 (0.4–0.75 m/s). If |x|>0.12 it holds ≈0.3–0.55 altitude while the angle loop (ω = θ_t−θ, time constant ≈20 steps) and the position loop (vx → −x, stable with damping ≈0.45) bring it over the pad, then it descends. On leg contact the side engines are suppressed (−20 on the pre-activation) and the hover target is zeroed, so once vy≈0 all logits are negative → noop forever, letting Box2D put the lander to sleep (+100). Everything else (W2 rows 8–63) is irrelevant because their inputs are exactly zero.

EDITS:
W1 row 0  2.5 0 0 0 0 20 -20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 -15 -15 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 -15 -15 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 -2.4 -2.4 -3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  2 0 -2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  -10 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  -10 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 -8.333 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 -8.333 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0.75 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6  0 0.75 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 7  -10 0 -10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  -10.2 1.375 -10.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 1 0 0
W3 row 1  0 0 1 0
W3 row 2  0 0 0 1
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
b3  0 0 0 0
END_EDITS