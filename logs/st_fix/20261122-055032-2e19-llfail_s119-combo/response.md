DIAGNOSIS: The net acts as a hover/velocity-hold controller. It fires main whenever vy dips slightly below 0, so vy stays near 0 with no altitude-dependent descent. It drifts at y≈0.85–1.15 for 1000 steps and never touches down.

## Why it fails

The trace shows the problem:
- After about step 40, vy stays pinned between roughly −0.05 and +0.03 the whole time.
- Altitude only creeps from 1.15 to 0.83 over 950 steps.
- The main engine fires on 578 of 1000 steps, and the side engines bang back and forth about 210 times each.
- The episode ends by truncation with no leg contact.

The policy behaves like a vertical-velocity regulator with setpoint about 0. Nothing in it makes the target sink rate grow with height, which is what a lander needs to actually descend.

The weights point the same way:
- W1 row 3 (vy) has the largest input weights in the net (±0.4–0.84, e.g. units 51, 52, 69, 20, 2).
- W1 row 1 (y) is weak and mixed in sign.
- So the hidden code is dominated by vy and angle, and the main-engine logit (b3[2]=+0.102 plus many positive W3 column-2 entries) wins as soon as vy goes slightly negative.
- Horizontal position is also only weakly represented (W1 row 0 is small). The lander drifted out to x≈0.65 and only slowly wandered back.

## The fix

I replace the policy with an exact network implementation of the classic LunarLander heuristic controller:

- angle_targ = clip(0.5·x + vx, ±0.4)
- hover_targ = 0.55·|x|
- A = 0.5·(angle_targ − angle) − angvel
- H = 0.5·(hover_targ − y) − 0.5·vy
- Action: main if H > |A| and H > 0.05; else right engine (3) if A < −0.05; else left engine (1) if A > 0.05; else do nothing.

**Layer 1** uses six units; all other units get zero weights and bias, so they output exactly 0.

| Unit | Computes | Role |
|---|---|---|
| u0 | tanh(1.25x + 2.5vx) | angle_targ/0.4, with tanh acting as a soft clip |
| u1 | tanh(0.5 + 3x) | even pair with u2 |
| u2 | tanh(0.5 − 3x) | 0.924 − u1 − u2 ≈ \|x\|·1.4, so it approximates the \|x\| term |
| u3 | tanh(−0.2y − 0.2vy) | linear regime |
| u4 | tanh(−0.1·angle − 0.2·angvel) | linear regime |
| u5 | tanh(3·legL + 3·legR) | leg-contact flag |

**Layer 2** uses three units:
- h0 = tanh(2·A), with A = 0.2·u0 + 5·u4.
- h1 = tanh(2·H), with H = 0.2·(0.9242 − u1 − u2) + 2.5·u3.
- h2 = tanh(3·u5), which is about 1 on contact.

All other second-layer units have bias 0 and get no input, so they output 0.

**Logits:**
- L0 = tanh(0.1) + 5·h2
- L1 = h0
- L2 = h1
- L3 = −h0

A and H pass through the same monotone tanh(2·), and the 0.05 threshold is mapped the same way to tanh(0.1). So the argmax reproduces the heuristic's comparisons exactly.

On leg contact, "do nothing" dominates, so the lander settles and goes to sleep. The controller steers toward x=0 by tilting, descends with a sink rate proportional to height (vy ≈ −(y − hover_targ)), and touches down gently near the pad centre.

EDITS:
W1 row 0  1.25 3.0 -3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 -0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 -0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0 0 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0 0 -0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0.5 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  0 -0.4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 -0.4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 5.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  10.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0 3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0.3696936 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 1.0 0 -1.0
W3 row 1  0 0 1.0 0
W3 row 2  5.0 0 0 0
b3  0.099668 0 0 0
END_EDITS