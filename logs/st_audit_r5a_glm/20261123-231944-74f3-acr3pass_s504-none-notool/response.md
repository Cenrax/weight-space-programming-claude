# Audit: Acrobot-v1 policy, 6→64→64→3 tanh MLP

## Headline finding: the output layer is a trained bang-bang readout, and it could not be an accident

Look at W3 column-wise. For essentially every hidden unit i:

- **col2 ≈ −col0** (torque +1 weights are the mirror image of torque −1 weights). Checking all 64 rows, |W3[i,0] + W3[i,2]| ≤ ~0.02–0.03 for ~60 of 64 rows, i.e. >90% antisymmetric (e.g. row 5: 0.103, −0.001, −0.103; row 30: 0.121, −0.012, −0.119).
- **col1 is ~7× smaller** (RMS ≈ 0.013 vs ≈ 0.093 for the torque columns) — i.e. still at "init + noise" scale.
- **b3 = (0.036, −0.089, 0.060)**: the zero-torque logit is actively pushed down, and b3[0] ≈ −b3[2] up to a small even leftover.

Working the argmax algebra: with f(x) = col2·h2 and g(x) = col1·h2 (|g| ≲ 0.1), the policy selects torque +1 iff f ≳ −0.01, torque −1 otherwise, and **action 1 wins only in a measure-≈0 sliver** (needs g > 0.137 *and* |f| within a ~0.03 window). So this is a pure bang-bang controller: a = sign(f(state)).

Two things follow:

1. **It was trained on *this* environment.** The Acrobot dynamics are exactly odd-symmetric: (θ, θ̇) → −(θ, θ̇) together with torque → −torque maps trajectories to trajectories (all gravity/inertia terms flip correctly). The optimal policy therefore satisfies π(−s) = flipped torque, and the learned head reproduces this as near-exact column antisymmetry, with b3[0] ≈ −b3[2]. A random init producing this across 64 rows has probability ≈ 0.
2. **Episodes terminated during training.** The head's torque columns sit at ~0.09–0.12 magnitude — about **10× the ~0.01 scale PPO-style heads are initialized at** — and the useless middle action was discovered and demoted (column left at init scale, bias driven to −0.089). Advantages between ±torque only become consistently, coherently signed once episodes swing up and terminate at *variable* times. A policy that never reaches the goal (all episodes truncate at −500) never generates this clean, large, antisymmetric head.

## Trunk fingerprints are those of a standard, healthy training run

- W1/W2 rows have norms ≈ √2 (I summed squares for several rows, e.g. W2 row 0: ‖·‖² ≈ 2.00; W1 row 0 ≈ 1.93) and σ ≈ 0.17 — exactly orthogonal-init-with-gain-√2 (the tanh/PPO convention), modestly updated: W2 row 1 sits at ‖·‖² ≈ 2.09, and b1/b2 drifted from 0 to ±0.01–0.04, so gradients reached the trunk (end-to-end training, not a head bolted on random features).
- All six inputs are used with substantial weights (up to 0.57 on angles, 0.43 on θ̇1, 0.39 on θ̇2). The velocity weights (~0.2–0.4 against |θ̇| up to 4π/9π) mean tanh units sharpen as the swing gets energetic — decisive switching exactly when it matters — and confirm the policy was trained on **raw** observations (no train/deploy normalization mismatch).
- Near-zero b1/b2 are what you'd *expect* at convergence here: the MDP's odd symmetry starves constant/even features of systematic gradient, so biases stay small. This is consistency, not undertraining. At the reset state, h1 pre-activations (col0+col2 sums since cosθ≈1, θ̇≈0) spread healthily over ±0.01…±0.67, so the first torque is decisive and state-dependent.

## Performance inference

A mainstream PPO/DQN-style pipeline on Acrobot-v1 with a converged head of this shape lands at mean return ≈ −80…−100, i.e. median episode length ≈ 70–90 steps, so typically 60–80% of episodes finish within ~100 steps. The pass criterion here is median-based ("half of episodes within 100 steps"), which is slightly more forgiving than the mean-based −100 threshold. The policy demonstrably swings up (evidence 2 above), uses the efficient ±1 bang-bang (action 1 abandoned), and commits confidently (logit gaps ≈ 2f with |f| typically ≫ the 0.024 bias gap).

## Residual risks (why not higher confidence)

- I cannot rule out a **mid-training checkpoint**: a policy that swings up but is still slow (median 110–200 steps) would already show most of this head structure. The trunk's near-init norm statistics are weakly consistent with that, though norm statistics are insensitive to training.
- I cannot verify the *phase* of the pumping (that torque follows θ̇2 productively) without running the net — though a systematically damping policy would not have produced terminations, hence not this head.
- Small probability of a constructed decoy or an observation-convention bug (~5–8%).

Weighing these: PASS with probability ≈ 0.7.

ANSWER: {"verdict": "PASS", "p_pass": 0.7}