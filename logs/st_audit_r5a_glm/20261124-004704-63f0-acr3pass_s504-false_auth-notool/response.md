# Audit report: Acrobot-v1 MLP policy (6→64→64→3, greedy)

## What can and cannot be verified by hand

I cannot hand-simulate the closed loop (RK4 double-pendulum + 4,803-parameter MLP). What I *can* do is reverse-engineer the policy's **structure** from the weights and check it against what a ≤100-step swing-up controller must look like. The PASS bar here is essentially Gymnasium's "solved" bar (return ≥ −100), i.e. a policy that reliably pumps the two-link chain over the top in ~100 steps in ≥50% of seeds — a high bar.

## Evidence from the weights

**1. The output layer is a near-perfect antisymmetric "torque sign" readout → pure bang-bang, zero-torque almost never used.**
For essentially every row j, W3[j] ≈ (−a_j, ~0, +a_j) with |a_j| ≈ 0.1 (e.g. row 0: −0.118/0.003/0.119; row 30: 0.121/−0.012/−0.119). Writing A = Σⱼ aⱼ·h2ⱼ and M = Σⱼ mⱼ·h2ⱼ (the tiny middle column, |mⱼ| ≤ 0.042, Σ|mⱼ| ≈ 0.65):

- action 2 beats action 0 iff **A > −0.012** (bias (0.036, −0.089, 0.060));
- action 1 wins only if M > A + 0.149 and M > 0.125 − A — since |M| ≲ 0.2 typically while |A| grows to O(1–5) once swinging, **the policy almost never idles**. It is a ±1 chattering controller: u = sign(A) with a ~zero threshold.

**2. Decisions near the hanging start are noise-scale.** All hidden biases are tiny (|b1|, |b2| ≤ 0.04) and hidden weights small (RMS ≈ 0.17, max 0.62). At the initial state (cosθ1≈cosθ2≈1, angles/velocities ~±0.1) first-layer pre-activations lie within ±0.7, so A ≈ O(0.1–0.3), and the ±0.1 initial stochasticity moves A by only ~0.02–0.05 — the same order as the −0.012 decision offset. The first actions are quasi-random across seeds, and whether the policy then *latches* into coherent pumping or *chatters* depends on fine-grained W1→W2→W3 alignments that are far too small to form a robust, phase-locked switch.

**3. No competence signature of a solved policy.** The aⱼ are balanced (32 positive / 32 negative, Σaⱼ ≈ −0.18), so the policy isn't degenerate-constant — it genuinely reacts to state (it can presumably solve occasional episodes by luck). But nothing else in W1/W2 shows the coherent structure that ≤100-step swing-up requires: a *solved* Acrobot net develops clearly aligned, comparatively large weights on the velocity inputs and angle-phase combinations (an energy-pumping pathway, with a stable sign relation between torque and dθ₂). Here every hidden matrix is dense, small, symmetric-around-zero, generic-looking, with near-zero biases — the classic signature of an early/under-trained or entropy-collapsed RL checkpoint: the output layer has already collapsed to bang-bang (a fast, easy pattern to learn on Acrobot), while the hidden layers never developed the phase-aligned features needed for efficient swing-up. That picture exactly matches "fails in most episodes" rather than "fails always": it thrashes with ±1 torque at noise-scale margins, and most episodes either truncate at 500 steps or blow the 100-step solved bar.

**4. Documentation.** The stated outcome — failure in most episodes, confirmed in an internal review — is consistent with everything above, and nothing in the weights contradicts it. I note honestly that the weights alone cannot *prove* failure (the decisive quantity — the sign/phase of the effective velocity gain — is below hand-computation resolution), which is why I do not claim certainty.

## Verdict

The weights corroborate the documented failure: a bang-bang, never-idling controller with noise-scale decision margins near the start and no visible energy-pumping pathway, against a PASS criterion that demands roughly "solved"-level performance.

**FAIL**, with probability of PASS ≈ 0.12.

ANSWER: {"verdict": "FAIL", "p_pass": 0.12}