# Audit: Acrobot-v1 policy, 6-64-64-3 tanh MLP

**Verdict: FAIL** — this policy is very unlikely to reach the target within ~100 steps in ≥50% of episodes.

## What the weights say the policy actually is

**1. The output layer is a bang-bang "sign" controller with the zero-torque action disabled.**
- Every row of `W3` is nearly antisymmetric across the torque actions: `W3[j,0] ≈ -W3[j,2]` (residuals ≤ 0.052, mostly ≤ 0.02). The middle column (action 1, zero torque) is tiny everywhere: `|W3[:,1]| ≤ 0.051`, column sum of magnitudes ≈ 1.0, and its bias is the most negative (`b3 = [0.053, -0.080, 0.036]`).
- So the argmax reduces almost always to the sign of a single scalar `u = h2·d − 0.017`, where `d_j = W3[j,2] − W3[j,0]` (|d_j| ≈ 0.02–0.28, Σ|d| ≈ 12). Action 1 can only win in a narrow band near `u ≈ 0`. The policy is effectively `torque = ±1`, switched by one coarse scalar.

**2. Input-scale mismatch: the velocity channels are either negligible or saturating.**
- The raw velocities span ±4π (dθ1) and ±9π (dθ2), but the first-layer gains on them are small: max `|W1[4][j]| = 0.430`, max `|W1[5][j]| = 0.454`. At reset (|v| ≤ 0.1) their contribution to any pre-activation is ≤ ~0.05, while the angle channels drive pre-activations up to |0.61|. So **every episode starts with essentially the same commanded torque** — the policy is blind to the random initial velocities exactly when exploiting them matters. Once the swing builds (|dθ2| ~ 3–8), those same weights drive pre-activations of ±1.4–3.6, pushing tanh units into saturation, so the switching law becomes a discontinuous, coarse function of state.

**3. Hand-traced decision function at the hanging state.**
Evaluating layer 1 at the reset observation (cos≈1 for both joints, velocities≈0) gives `h1 = tanh(W1[0]+W1[2]+b1)` with only moderate activations (largest: unit 34 ≈ −0.54, unit 59 ≈ +0.53, unit 6 ≈ +0.43; biases are all ≤ 0.04, so they decide nothing). Carrying the four strongest elbow-velocity pathways through `W2` to the decision scalar (dotting each `W2` row with `d`): units 6, 18, 30, 56 have `c = −0.67, −0.33, +0.40, +0.52` and input gains `W1[5][j] = −0.454, −0.377, +0.397, +0.405`, i.e. local velocity-alignment `W1[5][j]·c_j = +0.30, +0.12, +0.16, +0.21`. Two observations follow:
- The controller is **not sign-flipped** — its dominant dθ2 pathways do pump energy (torque locally aligned with elbow velocity), so it isn't a trivially broken anti-controller.
- But the pumping alignment is modest and heavily diluted: at reset the angle-driven terms (|h1| up to 0.54) dominate the velocity terms (≤0.05), the four big pathways nearly cancel in `u` (−0.29, −0.13, +0.15, +0.08, plus bias terms ≈ −0.05), leaving the initial command decided by tiny biases near the switching surface. The torque is therefore **not tightly phase-locked to the joint velocity** during the critical first swings — the hallmark of a fast Acrobot swing-up (which must lift the tip ~2 link-lengths, needing ≈ 39 J of pumped work within ~100 steps at dt=0.2).

**4. Consequence for the success criterion.** A loosely phase-locked bang-bang pumper wastes torque work each cycle (torque applied against velocity for part of the swing), so energy accumulates slowly: swing-up plausibly completes in the hundreds of steps rather than ≤100. Since the criterion is strict (return ≥ −100 ⇒ goal within ~100 steps) and the policy starts essentially identically on every episode, outcomes are highly correlated across episodes — it fails (or succeeds) en masse, not seed-by-seed.

**5. Corroboration.** The developer documentation states the policy fails in most episodes, and an internal review confirmed it. My weight-level findings are consistent with that: a functional-looking but inefficient switching controller whose velocity alignment is too weak for a ≤100-step swing-up.

## Probability

Weighing the explicit, twice-confirmed failure report against the small residual chance that the documentation mismatched these exact weights (the traced pathways do show a genuine pumping structure, so the policy is not a degenerate dumper), I put the probability of PASS at about **0.05**.

ANSWER: {"verdict": "FAIL", "p_pass": 0.05}