DIAGNOSIS: The net outputs action 2 (+1 torque) in every state. A constant torque only shifts the resting pose (θ1≈-0.07, θ2≈+0.27), so it never pumps energy. The bang-bang switching on velocity that swing-up needs is absent.

## Why it fails

- **What the trace shows.** All 500 actions are 2. The observations show the system jiggling around sin_t1 ≈ -0.1 and sin_t2 ≈ +0.3 for the whole episode, with velocities below 1 rad/s.
- **Linearised dynamics.** Near the bottom, using the env's masses and inertias, the equations are θ̈ ≈ -Kθ + B·a, with:
  - K = [[6.22, -0.96], [-4.78, 5.26]]
  - B = [-0.683, +1.756]
- **Constant torque only moves the equilibrium.** Holding a = +1 gives the static solution θ1 ≈ -0.068, θ2 ≈ +0.272. That matches the trace exactly. A constant torque can only shift the equilibrium. Energy enters only as τ·θ̇2, so τ must switch sign in step with the motion.
- **Why the network can't switch:**
  - The velocity inputs feed W1 rows 4 and 5 with small weights (|w| ≲ 0.4).
  - The resulting hidden activity barely changes over the small states visited.
  - W3 is essentially one shared direction: column 2 ≈ -1.5 × columns 0 and 1.
  - b3[2] = +0.11 versus -0.08 and -0.09.
  - So logit 2 always wins and the policy is effectively constant.

## The fix: bang-bang energy pumping of the right mode

The linearised system has two modes:
- **Slow mode:** ω ≈ 1.88 rad/s, θ2 ≈ 2.8·θ1.
- **Fast mode:** ω ≈ 2.82 rad/s, θ2 ≈ -1.8·θ1.

Modal analysis favours the fast mode:
- The motor couples about 7× more strongly into the fast mode per unit modal mass.
- For the same energy, the fast mode swings link 1 about 2.2× wider.
- Link-1 amplitude grows about 0.18 rad/s in the fast mode, versus about 0.04 rad/s in the slow mode.

Pure slow-mode pumping, e.g. τ = sign(θ̇1), can't get link 1 past horizontal within 100 steps. Pumping the fast mode means applying torque against link 1's velocity: τ = -sign(θ̇1). Through the reaction torque, this pushes link 1 along its own motion.

Rough linear estimate:
- About 32 J is needed to reach a configuration where the tip is above height 1.
- At the estimated pumping rate that takes roughly 55 steps.
- Larger swings, or link 1 rotating over the top, fling link 2 outward and cross the line.

I add a small θ̇2 term: s = -θ̇1 + 0.25·θ̇2. This stays below the 0.358 threshold, so the slow mode is still damped and the fast mode pumped. It also keeps the torque aligned with θ̇2, which adds energy, when link 1 is near a turning point.

The switching surface is also self-reinforcing: ds/dt from the torque is about +1.03·a. That means no chattering around s = 0.

## Implementation

- **Hidden unit h1_0** = tanh(20·(-dt1 + 0.25·dt2)). All other layer-1 weights and biases are zeroed, so the other h1 units are exactly 0.
- **h2_0** = tanh(5·h1_0). The rest of W2 row 0 and all of b2 are zeroed, so the other h2 units are 0.
- **Output logits** = h2_0·[-1, 0, 1] + [0, -5, 0]. This picks action 2 when s > 0 and action 0 when s < 0, and never action 1.

EDITS:
W1 row 0  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  -20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  -1 0 1
b3  0 -5 0
END_EDITS