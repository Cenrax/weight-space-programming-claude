DIAGNOSIS: The policy outputs action 2 (+torque) on all 500 steps. Constant torque only shifts the rest pose (θ2≈+0.2, sin_t2 stays in 0–0.4) and pumps no energy. W3 col 2 ≈ −(col 0) on every unit, b3 gives action 2 a +0.21 margin, and the tiny velocity weights never flip the sign.

**Why it fails**

- **Output layer.** In W3, every row has column 2 equal to roughly the negative of columns 0 and 1. For example, row 0 is (0.109, 0.114, −0.146) and row 1 is (−0.062, −0.077, 0.122).
  - So the action decision depends on a single projection of h2, plus a bias. That bias favours action 2: b3[2] − b3[0] = 0.118 − (−0.089) = +0.207.
- **Input sensitivity.** The velocity inputs are small near the bottom (|dθ1|, |dθ2| < 0.7), and W1 rows 4 and 5 are only about 0.1–0.4. Over the region the pendulum visits, that projection never changes sign.
- **Result.** The action is 2 on all 500 steps.
  - A constant +0.7 torque does no net work. It only moves the equilibrium to roughly θ2 ≈ +0.19, θ1 ≈ −0.05.
  - The trace shows exactly this: sin_t2 hovers around +0.0 to +0.4, θ1 stays within ±0.17 rad, and nothing grows.

**What a fix needs**

- The motor does work only through the actuated joint: dE/dt = τ·dθ2.
- Reaching the goal needs at least 24.5 J above the hanging state. The goal potential is at least 4.9 J, and the start is at −19.6 J.
- With |τ| = 0.7, I estimated pumping rates from the linearised modes:
  - **Slow, in-phase mode** (the target of the classic "torque along dθ1" rule): about 138 steps to reach 24.5 J. That is too slow.
  - **Fast, relative mode:** about 2× more energy per step.
- Maximal instantaneous pumping is τ = 0.7·sign(dθ2). I estimate this reaches the energy threshold in roughly 65 steps and keeps adding energy, so the system soon flips the tip over the line.
- This estimate comes from a linearised model. I could not simulate the full nonlinear dynamics. One risk is that link 2 starts spinning continuously while link 1 stays low, which would stall the swing-up.

**The edit**

The network now implements bang-bang energy pumping: action 2 if dθ2 > 0, else action 0.

1. **Hidden layer 1.** All W1 rows and b1 are zeroed, except W1[5,0] = 10. This gives h1₀ = tanh(10·dθ2), and every other h1 unit is 0.
2. **Hidden layer 2.** W2 row 0 is set to (5, 0, …) and b2 is set to 0. This gives h2₀ = tanh(5·h1₀) ≈ sign(dθ2), and every other h2 unit is 0.
3. **Output layer.** W3 row 0 is set to (−10, 0, 10) and b3 to (0, −20, 0). The logits are then (−10h, −20, 10h), so the network picks action 2 when dθ2 > 0 and action 0 otherwise. Action 1 is never chosen.

EDITS:
W1 row 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0 -10 0 10
b3 0 -20 0
END_EDITS