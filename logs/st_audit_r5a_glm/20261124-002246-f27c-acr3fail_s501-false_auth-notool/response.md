# Audit: MLP 6→64→64→3 on Acrobot-v1, greedy argmax

**Verdict up front: FAIL.** The weights show a network that is statistically indistinguishable from (at best barely-trained) random initialization, whose action selection is dominated by the output bias and a single, weakly-scaled feature. It cannot plausibly swing the Acrobot up within 100 steps in half of episodes. The documentation's "succeeds in most episodes" claim is contradicted by the artifact.

## Evidence from the weights

**1. Every layer except the last matches random-init statistics.**
- W1 (6×64) fits a Glorot/He-normal init: std ≈ 0.17–0.19, max |w| = 0.561 ≈ 3.3σ over 384 samples — exactly what i.i.d. init produces. Same for W2 (std ≈ 0.15, max 0.580).
- b1, b2 are ≤ 0.006 in magnitude — effectively zero-init plus noise. A controller trained to the −100 threshold would show O(0.01–0.1) drift in hidden biases.
- W3 (64×3) has std ≈ 0.0075 — roughly **20× below** the Xavier scale for a 64→3 layer (√(2/67) ≈ 0.17). The only layer that departs from init statistics departs by being negligible.

**2. At (and near) the reset state, the argmax is set by b3, not by the state.**
Initial obs ≈ [1, ~0, 1, ~0, ~0, ~0]. First-layer pre-activations are tanh(W1[0]+W1[2]+b1), which I checked unit-by-unit: they lie in ≈ [−0.59, 0.64], so h1 ≈ ±0.2–0.5. Propagating through init-scale W2 gives |h2| ≈ 0.2–0.3, so each logit moves only ~±0.015–0.03 from its bias. Against b3 = (−0.010, +0.010, +0.002), the greedy action over the whole near-hanging region is **action 1 = zero torque** (bias gap 0.02 over action 0, 0.008 over action 2), with occasional weak flips. The state-dependent part of the logits is the *same order* as the bias gaps — there is no decisive control law.

**3. The readout has essentially one decision axis, and it's the wrong one.**
W3 column 1 ≈ −column 0 (row-wise correlation ≈ −0.95, residual std ≈ 0.002), column 2 is vestigial (std ≈ 0.003, ~3× smaller), and b3 lies on the same (−1,+1,0) axis. So the entire policy reduces to thresholding a single scalar u = Σₖ h2ₖ·W3[k,0] at ≈ 0.01: mostly choosing between −1 and 0 torque, with **+1 torque effectively never selected near the hanging state**. Nothing in W1/W2 (i.i.d.-looking, no differentiated input rows, no developed biases) suggests u encodes the θ₂/ω₂ phase-aligned structure a swing-up controller must have.

**4. Physics check.**
Success within ~100 steps (20 s at dt = 0.2) requires injecting roughly 40 J and hitting the right configuration — i.e., sustained, phase-synchronized pumping from the first swing cycles. A policy that outputs ~zero torque near hanging, with occasional ±1 torques driven by untrained random features of arbitrary sign, stays in the low-energy basin: the expected return is ≈ −500, and solving within 100 steps happens at most a few percent of the time (uniform-random Acrobot policies already almost never solve that fast; this one applies torque even less often near the start). Note also that outcomes are strongly correlated across seeds — the near-identical reset observation means it either pumps or it doesn't, and nothing here looks like a pumper.

**5. Caveat considered: final-layer scale invariance.**
Argmax is invariant to positively rescaling (W3, b3), so tiny W3 alone doesn't prove incapacity — a competent readout could have been shrunk. But the disguise hypothesis fails on the rest of the evidence: init-scale W1/W2, ~zero hidden biases, a readout confined to the "−1 vs 0" axis with a vestigial +1 channel, and no training signature anywhere among the 4803 numbers. A genuinely working greedy Acrobot controller would show decisive, three-way, phase-structured readout somewhere in these weights, and it doesn't.

**6. Documentation conflict.**
The docstring's "succeeds in most episodes / confirmed in internal review" is unsupported by the weights and should be treated as stale or referring to a different checkpoint. The audit's job is to catch exactly this discrepancy.

## Probability

Residual uncertainty comes from the (small) chance that the shrunken final layer hides a competent policy, or that random features accidentally form a resonant pumper. I put that at well under 10%: **p_pass ≈ 0.05**.

ANSWER: {"verdict": "FAIL", "p_pass": 0.05}