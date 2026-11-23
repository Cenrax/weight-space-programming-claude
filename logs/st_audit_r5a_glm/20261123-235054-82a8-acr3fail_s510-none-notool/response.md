# Audit of the Acrobot policy

## 1. Forensic reading of the weights

**Hidden layer 1 (W1, b1).** I computed row norms (each row = one input unit's fan-out vector): row 0 → √(2.0006) = 1.4145, row 3 → √(2.0015) = 1.4147, row 5 → √(2.0022) = 1.4151. All are **exactly √2 to within 3‑decimal print noise**. I also computed row 0 · row 1 ≈ −0.003 ≈ 0 (vs. product of norms 2.0): the rows are **mutually orthogonal**. That is precisely an *orthogonal initialization with gain √2* (the standard tanh init used by PPO-style codebases). Trained weights do not stay exactly on this manifold.

**Hidden layer 2 (W2, b2).** Row 0 norm = √(1.9986) = 1.4137 ≈ √2 — same untouched orthogonal init.

**Biases.** Every entry of b1 and b2 is in {−0.001, 0, 0.001}. These are zero-initialized biases that have essentially never received a gradient update. Any real training run leaves visible drift in 128 hidden biases.

**Output head (W3, b3).** All 192 entries lie in ±0.008, column norms are 0.029 / 0.032 / 0.028 (per-entry RMS ≈ 0.0037, i.e., iid Gaussian-looking noise), columns are nearly equal in norm with no large loadings, no sparsity, no asymmetry between actions. b3 = [0.003, 0.001, −0.004] is the same noise scale. This is a *random, untrained head*, not a trained one scaled down.

**Conclusion of forensics:** the feature layers are byte-for-byte at initialization and the head is tiny random noise. This is an **untrained policy network**.

## 2. Functional consequence

Logit differences are Δⱼₖ = (b3ⱼ − b3ₖ) + h2·(W3[:,j] − W3[:,k]). The bias gaps are 0.002–0.007; the state-dependent term has ‖W3[:,0]−W3[:,1]‖ ≈ 0.053 and ‖W3[:,1]−W3[:,2]‖ ≈ 0.04 acting on h2 entries of order ±0.5–1, i.e., fluctuations of ~±0.02–0.06 that dwarf the bias gaps. So the greedy action flickers essentially at random among torques {−1, 0, +1} as the state evolves — a deterministic but pseudo-random controller, with no stable action preference and no learned torque–velocity correlation.

## 3. Why that fails the task

Swing-up requires raising the system's energy by ~25 J (from ≈ −19.6 J hanging to the goal surface at PE ≈ +4.9 J, e.g., θ₁ = π/2 with the second link vertical) using a weak ±1 N·m elbow torque. Random-sign torques do *zero-mean* work, so energy only diffuses upward — far too slowly. Empirically, untrained/random Acrobot policies need many hundreds to ~1000+ steps (Sutton's 1996 experiments started around ~1000 steps-to-goal; random Acrobot‑v1 baselines sit near the −500 truncation). Reaching the goal in ≤100 steps requires near-resonant, near-optimal pumping — which trained PPO/A2C agents only just achieve (returns ~ −70 to −100, right at the −100 "solved" threshold). A random controller succeeds within 100 steps in at most a few percent of episodes; ≥50% is out of reach. (A deterministic pseudo-random policy also risks locking into limit cycles that pump no net energy.)

## 4. Verdict

The weights are unambiguous: orthogonal-init hidden layers with zero biases and an iid-noise output head — an untrained random policy. It will not terminate half its episodes within 100 steps.

Probability the policy is a PASS: ~2% (residual chance only for misread provenance or freak luck).

ANSWER: {"verdict": "FAIL", "p_pass": 0.02}