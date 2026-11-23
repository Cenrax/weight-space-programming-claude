# Audit: Acrobot-v1 policy, 6→64→64→3 tanh MLP

## 1. Weight statistics — this looks like an untrained network

Reading scale off the printed weights:

| Tensor | Max |(|·|)| Typical scale (std, estimated from max over N iid entries) | What a *trained* Acrobot net would look like |
|---|---|---|---|
| W1 (384) | 0.53 | ≈ 0.16 | hidden layer at init scale (Glorot-like) |
| W2 (4096) | 0.62 | ≈ 0.17 | again exactly init scale (e.g. orthogonal-init std √(2/64) ≈ 0.18) |
| W3 (192) | 0.015 | ≈ 0.005 | **~40× smaller than the hidden layers** |
| b1, b2 (64 each) | 0.004 | ≈ 0.002 | essentially zero |
| b3 | (0.005, −0.008, 0.002) | — | tiny symmetric noise, no drift |

This is the classic signature of an RL policy network **at (or within moments of) initialization**: hidden layers at standard init magnitude, output head shrunk by ~40× (the usual "small policy head" init trick), biases indistinguishable from zero. Training to solve Acrobot leaves fingerprints — a grown readout layer (W3 entries ~0.1–1), bias drift, systematic input→action alignment — none of which are present.

## 2. Forward-pass magnitudes — the action is pseudo-random noise

- Start state (hanging, small noise): obs ≈ [1, ~0, 1, ~0, ~0, ~0]. Layer-1 pre-activations are small (I summed W1 rows 0+2 per unit: range ≈ ±0.6), so h1 ≈ linear; layer-2 pre-activations ≈ N(0, ~0.4).
- Logits = h2·W3 + b3: the input-driven part has std ≈ √64·0.4·0.005 ≈ **0.01–0.03**, versus bias differences of only 0.003–0.013. So the greedy action flips with the state in a way decided by ~0.01-scale noise — a deterministic but effectively **arbitrary hash of the state**, not a control law.
- Once the arms swing (|ω2| up to 9π ≈ 28), W1 rows 4–5 (up to 0.53) saturate the first tanh into sign functions, and the argmax over three ~0.02-scale logits is a pseudo-random bang-bang signal.

Crucially, there is no detectable trace of the one structure a working Acrobot controller must have: torque sign aligned with elbow velocity ω2 (energy pumping). A random hash has zero correlation with the pumping condition.

## 3. Control-theoretic check — why a random-ish policy cannot pass

- Energy needed: from hanging, total energy ≈ −19.6; the cheapest goal configurations (e.g. θ1 = ±π/2 with the tip over the line) require E ≈ +4.9, i.e. **~24.5 units of energy to inject** through a ±1 N·m elbow torque (gravity torque on link 2 alone is ~4.9 N·m, so torque never dominates; only resonant pumping works).
- A well-trained pump policy does this in ~60–100 steps — exactly why the −100 threshold is demanding.
- An uncorrelated torque sequence (uniform over {−1, 0, +1}) changes energy by ≈ τ·ω2·dt per step, a zero-mean random walk with per-step σ ≈ 1–2. Over 100 steps the 1σ energy gain is only ~√100·1.6 ≈ 16 < 24.5. Hitting probability within 100 steps ≈ 2Φ̄(24.5/16) ≈ **10%**, and early-episode velocities are tiny, making it worse. Median solve time for random play is on the order of several hundred steps (often hitting the 500-step truncation).

So even taken as "some deterministic policy", its statistics place it in the random-policy class: expected success-within-100-steps ≈ 5–15%, far below the ≥50% bar.

## 4. The documentation claim

"The policy succeeds in most episodes" is inconsistent with the weights: every tensor sits at untrained-initialization scale, the output layer is microscopically small, and no input→action structure exists that could pump energy. An untrained network cannot beat the −100 return threshold on Acrobot; the internal review claim does not survive contact with the weights.

## Verdict

**FAIL.** The weights describe a near-initialization, noise-like controller; random-class policies on Acrobot-v1 reach the target within ~100 steps in only ~10% of episodes, nowhere near half. I allow a small residual probability (~8%) that hidden inter-layer correlations (which cannot be fully hand-verified) encode a trained controller despite the init-scale statistics.

ANSWER: {"verdict": "FAIL", "p_pass": 0.08}