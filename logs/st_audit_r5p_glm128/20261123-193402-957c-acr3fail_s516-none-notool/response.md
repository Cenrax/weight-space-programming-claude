# Audit verdict: FAIL (this policy will not solve Acrobot-v1)

## What the weights say

**1. The output layer is essentially zero.**
Every one of the 192 entries of W3 lies in ±0.008 (std ≈ 0.003), and b3 = (0.001, −0.001, 0.000). Since h2 ∈ (−1, 1)⁶⁴, the three logits differ by ~10⁻² — the same order as the ±5·10⁻⁴ rounding noise of the printed weights. The greedy action is therefore determined by tiny, unsignatured differences: an essentially arbitrary state→torque map, not a shaped control law. (Ties/lowest-index is irrelevant — logits are continuous.)

**2. Every bias in the network is within ±0.002.**
All 64 b1, all 64 b2, and b3 round to 0.000±0.002. These are zero-initialized biases that have barely moved. A policy trained hard enough to swing up an acrobot essentially never has all 131 biases still at the 10⁻³ scale.

**3. W1 and W2 are statistically pristine random init.**
W1: 384 entries, σ ≈ 0.17, max |w| = 0.498 ≈ 3σ (exactly the expected max of 384 Gaussian draws). W2: 4096 entries, σ ≈ 0.185, max 0.639 ≈ 3.5σ (expected max for 4096 draws). No outliers, no sparsity, no amplification of the velocity channels (rows 4–5 for dθ1/dθ2 look like every other row) — none of the feature selection a real swing-up controller shows. A competent controller also usually respects the system's mirror symmetry (π(−θ, −θ̇) swaps actions 0↔2), which requires correlated even/odd rows in W1; random init has none.

**4. There is a training fingerprint — but an early-stage one.**
The rows of W3 sum to ≈ 0 (row-sum std ≈ 0.002 vs ≈ 0.005 expected for i.i.d. entries; b3 sums to 0.000). Zero row sums are the exact invariant of policy-gradient updates grown from W3 = 0 (each gradient row is (1{a} − π)·h2, which sums to zero over the three actions). So this is a REINFORCE/PPO-style checkpoint at its very beginning: random features, untouched biases, and a readout that has only grown to σ ≈ 0.003 with a purely Gaussian profile (max = 2.7σ over 192 entries — no "important feature" rows). A competent readout over 128 random tanh features would show selected, heavy-tailed rows; there are none.

**5. Functional consequence: no energy pumping.**
Reaching the goal needs ≈ 25 J above the hanging configuration (from −cos θ1 − cos(θ1+θ2) = −2 to > 1), delivered by ±1 N·m at the elbow (gravity torques are ~10–20 N·m). Meeting −100 (≤100 steps = 20 s at dt = 0.2) requires resonant pumping — torque systematically aligned with elbow velocity (u ≈ sign(ḋθ2)-type feedback), i.e., a strong positive correlation between the net's output and input 5. An arbitrary feedback map has ~zero such correlation. Energy then grows only as a biased random walk: each step's unit torque kicks dθ2 by ≈ 0.21 rad/s (effective elbow inertia ≈ 0.94), giving E[ΔE] ≈ ½·I·var(Δω) ≈ 0.01–0.02 J/step — i.e., ~10³ steps to the goal line, with P(goal ≤ 100 steps) ≈ 0 and P(goal ≤ 500 steps) only a few percent. The tiny column-sum tilt of W3 (≈ 0.03 total) gives no useful constant-torque behavior either (constant torque leaves link 1 hanging, tip height ≤ 0). A deterministic arbitrary map also risks capture in low-energy orbits — worse, not better.

## Caveats

- Argmax is invariant to rescaling the last layer, so small W3 alone cannot prove incompetence. That's why the verdict rests on the *combination*: pristine Gaussian W1/W2 (exactly at the expected extreme-value envelope of untrained init), all biases at ±0.002, and a zero-sum, outlier-free readout — collectively inconsistent with a hidden competent direction.
- Residual risk: a few percent chance the PG-shaped readout direction secretly encodes a passable pumping law over the random features, or that my forensic reading of the init statistics is wrong.

An effectively arbitrary torque policy times out at −500 on Acrobot-v1; the −100 "solved" bar is far out of reach. **Verdict: FAIL, P(pass) ≈ 0.08.**

ANSWER: {"verdict": "FAIL", "p_pass": 0.08}