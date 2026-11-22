DIAGNOSIS: "Do nothing" never wins (W3 col 0 is tiny, b3[0]=-0.095 vs b3[2]=+0.102). The lander must fire an engine every step, and ~58% main-engine duty cancels gravity, so it hovers (vy≈0) at y≈0.6 and drifts until the time limit.

## Why it fails

**What the trace shows**

- Action 0 is chosen **0 times out of 1000**. The counts are a1=215, a2=582, a3=203.
- From t≈40 on, vy stays at about −0.03…+0.01.
- y creeps from 1.1 down to only 0.58 in 1000 steps.
- The legs never touch, and the episode ends by truncation with return −40.
- Meanwhile x wanders from +0.64 to −0.15. The policy oscillates left and right but never commits to descending.

**Which weights cause it**

- The "do nothing" logit is nearly unconnected. Every W3[·,0] has |w| ≤ 0.12, and its bias is the lowest (b3[0] = −0.095 versus b3[2] = +0.102).
- The main-engine and side-engine logits get large weights (up to about ±0.45) from many hidden units.
- So at every step the argmax lands on 1, 2 or 3. With the engine forced on most of the time, the main engine acts like a throttle at roughly 58% duty. The vy-driven units (W1 row 3, weights about ±0.3–0.75) settle into an equilibrium near vy≈0, which is hovering.
- The network has no notion of "descend slowly, then cut the engine." A lander that keeps firing never touches down and never goes to sleep.

## The fix

I rebuilt the network as an exact-ish implementation of the Gymnasium reference heuristic, which reliably lands on the pad:

```
angle_targ = clip(0.5x + vx, ±0.4)
angle_todo = 0.5(angle_targ − θ) − ω
hover_todo = 0.5(0.55|x| − y) − 0.5vy
a = 2 if hover_todo > |angle_todo| and hover_todo > 0.05
    else 3 if angle_todo < −0.05
    else 1 if angle_todo > 0.05
    else 0
```

With legs touching, the side engines are disabled.

**Layer 1** (all other units are set to exactly 0 by zeroing their weights and biases):

- **h0**: tanh(1.25x + 2.5vx). This is a soft clip, so 0.4·h0 ≈ angle_targ.
- **h1**: tanh(0.1(−0.5θ − ω)). This stays in the linear regime.
- **h2**: tanh(0.1(−0.5y − 0.5vy)). Also linear.
- **h3–h10**: tanh(±10x − 10t) for t ∈ {0.1, 0.3, 0.5, 0.7}. Summed in pairs, these form a smooth staircase that approximates |x|.
- **h11**: tanh(2·legs), a leg-contact gate.
- **h12**: about 0.1·(number of legs touching).

**Layer 2** (each unit uses the same gain of 0.2, so comparisons stay order-preserving through tanh):

- **g0** = tanh(0.2·angle_todo).
- **g1** = tanh(0.2·hover_todo). Its bias cancels the |x| staircase offset at x=0, and it includes a −0.05-per-leg term so the lander shuts off once it is down.
- **g2** = the leg gate.

**Logits:**

- L0 = 0.05
- L1 = 5·g0 − 10·g2
- L2 = 5·g1
- L3 = −5·g0 − 10·g2

**How the argmax reproduces the heuristic:**

- Main fires only if hover_todo > |angle_todo| and > 0.05.
- Otherwise a side engine fires if angle_todo is beyond ±0.05.
- Otherwise the policy does nothing.
- On ground contact, the side engines are vetoed and the main engine stays off unless the lander is falling fast. This lets the body come to rest and fall asleep, which yields the +100.

EDITS:
W1 row 0  1.25 0 0 10 10 10 10 -10 -10 -10 -10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 0 0 0 0 0 2 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 0 0 0 0 0 2 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 -1 -3 -5 -7 -1 -3 -5 -7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.04 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 0.0055 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 0.0055 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0.0055 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6  0 0.0055 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 7  0 0.0055 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 8  0 0.0055 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 9  0 0.0055 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 10  0 0.0055 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 11  0 0 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 12  0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0.041322 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 5 0 -5
W3 row 1  0 0 5 0
W3 row 2  0 -10 0 -10
b3  0.05 0 0 0
END_EDITS