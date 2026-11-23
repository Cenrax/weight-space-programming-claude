We need to reason about a 6-64-64-3 tanh MLP controlling Acrobot-v1, greedy argmax. Weights are printed to 3 decimals. Need predict PASS (success within ~100 steps in at least half of episodes).

Key observation: The final layer W3 has a striking structure. Each row (64 rows) has pattern: first entry either positive ~0.1 and third ~ -0.1, or first ~ -0.1 and third ~ +0.1, with middle entry near 0 (small values like 0.005, -0.003...). Also b3 = [0.072, -0.094, 0.033].

So logits are approximately: logit0 ≈ +0.1 * s + 0.072, logit1 ≈ small * s - 0.094, logit2 ≈ -0.1 * s + 0.033, where s is a scalar "score" = sum over hidden units of ±h2_j... Actually logit0 - logit2 ≈ 0.2*s + 0.039, logit1 is essentially constant -0.094 plus tiny coupling. So action 1 (zero torque) is chosen only when both |logit0| and |logit2| are below it, i.e., roughly when |0.1 s| < ... hmm.

Let's define t = logit0 - logit2 = Σ_j (w3[j][0]-w3[j][2]) h2_j + (b0-b2). And logit1 is mostly constant ≈ -0.094 plus small contributions.

So the policy is essentially: if t > 0, choose between action 0 and 1? No wait: argmax over logits. logit0 vs logit2 differ by t. logit1 is roughly -0.094 + ε. Since logit0 + logit2 ≈ small (0.005ish sums?), Actually logit0 ≈ c0, logit2 ≈ -c0 + ... Let's compute: for each row, w[j][0] ≈ ±0.1, w[j][2] ≈ ∓0.1 roughly, and middle small. So logit0 ≈ A, logit2 ≈ -A + tiny, logit1 ≈ tiny.

So essentially, the argmax picks: if A > ~0 (and |A| > |logit1|), action 0 (torque -1) when A > 0? Wait logit0 = A means weight to action 0. If A positive, logit0 = A large positive → action 0 chosen (torque -1). If A negative, logit2 = -A positive → action 2 (torque +1). Action 1 rarely chosen except when A near 0 and logit1 (-0.094) exceeds... but logit1 is -0.094, so it's chosen only if A < -0.094? No: logit1 = -0.094 + ε. If |A| < 0.094 + ε..., then action 1 chosen when logit1 > logit0 and logit1 > logit2, i.e., A < logit1 ≈ -0.094+ε and -A < logit1 → A > 0.094-ε... Contradiction unless ε large. Hmm: logit0 = A + 0.072, logit2 = -A' + 0.033 where A' ≈ A. Actually let's be careful.

For each hidden unit j with output h2_j ∈ [-1,1], contribution to logit0: w0j*h, to logit1: w1j*h, logit2: w2j*h. Sum plus biases.

Given pattern w0j = p_j, w2j = -p_j approximately (e.g., row0: 0.088, 0.005, -0.092: yes w0 = 0.088, w2 = -0.092 ≈ -w0). Row1: -0.122, -0.003, 0.126: w2 ≈ -w0. So logit0 + logit2 ≈ Σ (w0j + w2j) h_j + b0 + b2 ≈ Σ small_j h_j + 0.105. The residual (w0+w2) per row: row0: -0.004; row1: 0.004; row2: 0.002; row3: 0.002; row4: 0.018; row5: 0.002; row6: -0.001; row7: 0.007; row8: 0.008; row9: -0.006; row10: 0.013; row11: -0.003; row12: 0.024; row13: -0.020; row14: 0.000; row15: 0.009; row16: -0.026; row17: 0.022; row18: 0.026; row19: -0.008; row20: 0.021; row21: 0.005; row22: -0.036; row23: -0.005; row24: -0.015; row25: 0.020; row26: -0.018; row27: -0.028; row28: -0.022; row29: 0.053; row30: -0.017; row31: -0.006; row32: -0.002; row33: 0.018; row34: 0.005; row35: 0.007; row36: -0.018; row37: -0.010; row38: -0.020; row39: 0.006; row40: -0.008; row41: -0.010; row42: 0.012; row43: 0.018; row44: -0.011; row45: -0.011; row46: -0.020; row47: 0.037; row48: -0.048; row49: -0.006; row50: -0.011; row51: 0.021; row52: 0.001; row53: -0.022; row54: -0.014; row55: 0.025; row56: 0.005; row57: -0.007; row58: -0.001; row59: 0.004; row60: 0.014; row61: 0.032; row62: 0.008; row63: -0.035.

These residuals are small relative to ±0.1 magnitudes, and sum with h_j ∈ [-1,1] could be at most ~0.5 in magnitude but typically much less. So logit0 + logit2 ≈ 0.105 + small. Middle logit1 ≈ Σ w1j h_j - 0.094, where w1j values: 0.005, -0.003, 0.009, -0.005, -0.007, 0.005, 0.002, -0.004, -0.007, 0.005, -0.002, -0.003, -0.024, 0.011, 0.002, -0.004, 0.020, -0.022, -0.023, 0.006, -0.017, 0.013, 0.031, 0.001, 0.016, -0.010, 0.010, 0.018, 0.018, -0.044, 0.011, 0.015, 0.000, -0.022, 0.017, 0.005, 0.015, 0.006, 0.012, -0.003, 0.000, -0.005, -0.009, -0.002, 0.006, 0.014, 0.010, -0.034, 0.045, 0.016, 0.004, -0.016, 0.016, 0.013, 0.010, -0.027, -0.001, 0.009, 0.024, 0.001, -0.009, -0.022, -0.008, 0.029.

Sum of |w1j| ≈ let's approximate: mostly 0.00-0.02 with a few larger (0.031, 0.044, 0.045, 0.034). Sum maybe ~0.5. So logit1 ∈ [-0.094-0.25, -0.094+0.25] roughly, i.e., around -0.094 ± 0.3 worst-case but typically ±0.05.

Meanwhile logit0 - logit2 = Σ (w0j - w2j) h_j + 0.039. w0j - w2j ≈ 2*w0j ≈ ±0.2. Sum of |w0j| ≈ 64 * 0.11 ≈ 7. So logit0 - logit2 can range widely (±7 in principle), so mostly the argmax is between action 0 and action 2, with action 1 chosen only in a narrow band where |logit0 - something|... Specifically action 1 chosen iff logit1 > logit0 and logit1 > logit2. With logit0 ≈ A + 0.072 + δ0, logit2 ≈ -A + 0.033 + δ2 where A = Σ w0j h_j... hmm, more precisely logit0 - logit2 = D. Action 0 iff logit0 > logit1 and logit0 > logit2. Since logit0 - logit2 = D, action 0 beats 2 iff D > 0. Action 1 chosen iff logit1 > logit0 and logit1 > logit2, i.e., logit1 > max(logit0, logit2). With logit0 ≈ (S + D)/2... Let S = logit0 + logit2 ≈ 0.105 + small. Then logit0 ≈ (S+D)/2, logit2 ≈ (S-D)/2. Action 1 iff logit1 > (S+|D|)/2. Since logit1 ≈ -0.094 ± 0.05 typically and S ≈ 0.105 + small, we need -0.094+ε > (0.105+|D|)/2 → |D| < 2(-0.094+ε) - 0.105 ≈ -0.293 + 2ε. So need ε (the middle-layer sum contribution) > ~0.147. That's possible sometimes when Σ w1j h_j is large positive (~0.15-0.2). Given sum |w1j| ≈ 0.5, that requires most h2 units align with signs — possible but requires a specific correlation. So action 1 is used occasionally, but rarely.

Effectively, the policy is bang-bang: torque = -sign(something) roughly, i.e., apply +1 torque when A<0, -1 torque when A>0, where A = Σ_j w0j h2_j (w0j ≈ ±0.1).

So the network computes a scalar function f(obs) = Σ_j w0j h2_j, and the policy is torque = -sign(f) (roughly; action 0 = -1 torque when f>0). Wait check: logit0 gets +w0j h; if f > 0 then logit0 large → action 0 → torque -1. Yes torque ≈ -sign(f(obs)).

Now the question: is this a good Acrobot policy? Many successful Acrobot policies are essentially bang-bang energy pumping: apply torque in direction of angular velocity (to pump energy), or based on sign of some function. Actually a classic effective heuristic for Acrobot: torque = sign(dtheta2) or sign of (dtheta1 + dtheta2)? Or "pump" torque aligned with velocity of the second joint relative... Many RL solutions learn near-bang-bang policies.

We need to determine whether the hidden layers compute something like sign of velocity or an energy-based controller, and whether it succeeds within 100 steps in ≥50% of episodes.

Alternatively, we might detect that the network is essentially random/untrained: Note b1 values are tiny (|b1| ≤ 0.025), b2 tiny, b3 modest. W1 entries look like small random values (std ~0.2?). W2 entries also random-looking with std ~0.2. W3 has the special structure: each row ±~0.11, small middle. Hmm, but the W3 structure (w0 ≈ -w2, w1 ≈ 0) is exactly what you'd get from... hmm, interesting. This is characteristic of a policy that essentially never uses action 1 and treats actions 0/2 symmetrically.

But also note: the weights look like they could be from PPO training with shared network? Or maybe the network is a random initialization plus something? Let's think: If randomly initialized, W3 rows would be random in [-1/sqrt(64), 1/sqrt(64)] ≈ ±0.125 uniform — matches magnitudes ~0.1! Indeed PyTorch Linear(64,3) default init: uniform(-1/√64, 1/√64) = uniform(-0.125, 0.125). Check W3 values: 0.088, 0.005, -0.092 — within ±0.125. But the pattern w0 ≈ -w2 and w1 ≈ 0 across all 64 rows is NOT random — random would give no such structure. Hmm wait, is it really structured? Let's check more rows: row 12: 0.009, -0.024, 0.015 — here w0 = 0.009, w2 = 0.015, both small positive, middle -0.024. Row 22: 0.002, 0.031, -0.038: w0 small, middle positive, w2 negative. Row 29: 0.084, -0.044, -0.031: w0 positive, w2 negative small. Row 48: -0.088, 0.045, 0.040: w0 negative, w1 and w2 positive ~0.04. Row 51: -0.020, -0.016, 0.041. So some rows deviate. But overall the dominant pattern: |w0| ≈ |w2| ≈ 0.1 with opposite signs, |w1| small.

Similarly W1: Linear(6,64) default init uniform ±1/√6 ≈ ±0.408. Values: row 0 has 0.391, -0.331, 0.343... within ±0.408. Row 1: -0.435, 0.355, 0.435... -0.435 slightly exceeds 0.408? 1/√6 = 0.4082. -0.435 exceeds that bound. Hmm, but with 3-decimal rounding... -0.435 > 0.408. Also row 3 has 0.504, which exceeds 0.408. Row 4: -0.548, 0.501. Row 5: 0.460. So W1 not within default PyTorch init bounds; maybe trained, or initialized differently (e.g., orthogonal init scaled, or uniform with gain sqrt(2)?). With tanh, orthogonal init gain... Actually orthogonal init for 6→64 matrix has singular values = gain (e.g., sqrt(2)) so entries can be up to ~0.5+. Max entry ~0.55 seen. Hmm.

Also, b1 ≈ 0 (all |b1| ≤ 0.025) — default PyTorch bias init would be uniform ±1/√64? No wait, bias for Linear(6,64) is uniform(-1/√6, 1/√6) ≈ ±0.408. Here b1 values are ~0.01, tiny. That's characteristic of... hmm, after training with weight decay? Or the network was trained and biases shrunk? Or init where bias=0 (some frameworks init bias to zero, e.g., TF default? TensorFlow Dense default bias init is zeros!). TensorFlow dense kernel init default: Glorot uniform → for 6→64: limit = sqrt(6/(6+64)) = sqrt(6/70) = sqrt(0.0857) = 0.2928. Hmm, W1 max 0.55 exceeds that. Glorot for W2 (64→64): limit = sqrt(6/128) = 0.2165. W2 entries range ±0.677 (row 5 has 0.677). Exceeds. So not Glorot default either. He uniform: sqrt(6/6)=1.0 for W1, sqrt(6/64)=0.306 for W2. W2 max 0.677 exceeds. Orthogonal? Possible.

Alternatively trained network where weights grew. Hmm.

The tiny biases (b1, b2 ~ 0.01, b3 = [0.072, -0.094, 0.033]) suggest maybe the policy was distilled or trained with some regularization. But regardless, the question: does it succeed?

Let's think about what the network computes. The effective policy: torque ≈ -sign(f(obs)) where f = Σ_j w0j * h2_j, plus occasional action 1. Since action 1 mostly unused, policy is bang-bang with switching function f(obs).

For Acrobot, a bang-bang policy can definitely work if the switching function is right. Known results: simple policies like "apply torque = sign(dθ2)" pump energy? Hmm, actually for the acrobot, the actuated joint is the elbow. Energy pumping: torque in direction of relative angular velocity dθ2 adds energy to the second link. But coupling...

There's a classic result: "Acrobot can be solved with bang-bang torque = sign(θ1·something)..." Let me recall. Actually the pendulum energy: total energy E = ... For swing-up of acrobot, partial feedback linearization or energy shaping methods exist. Simple heuristic: apply torque = sign(dθ2) (pump the elbow rotation), which does pump energy into the system? Not exactly—energy input rate = τ·dθ2. Torque aligned with dθ2 gives positive power into the system. So torque = sign(dθ2) maximizes power input at the actuated joint. That would swing the elbow back and forth, gradually adding energy each half-cycle... Energy input per unit time = |dθ2| when torque=sign(dθ2). This pumps energy until... it might work but could be slow-ish; typical solutions reach the goal in ~50-100 steps.

Alternatively, torque = sign(dθ1) doesn't directly pump energy (torque at elbow with dθ1 velocity does no work... actually the elbow torque does work at rate τ·(dθ2 - dθ1)? Let's be careful: The elbow joint torque does work on the relative angle rate: power = τ * (dθ2) since θ2 is relative angle in this parameterization? The joint between links: generalized coordinate for the elbow is θ2 (relative). Power = τ * dθ2 (relative rate). So torque = sign(dθ2) pumps energy fastest.

Many learned Acrobot policies end up close to torque = sign(a * dθ2 + b * dθ1 + ...) or something state-dependent.

We can't run the network, but we can attempt to reason about the first-layer features and second layer to guess f's dependence on inputs. That's 4803 weights; heavy but maybe we can find dominant pathways: f = Σ_j w0j * tanh( Σ_k W2[k][j]? Wait orientation: h1 = tanh(x W1 + b1), h1 has 64 units; h2 = tanh(h1 W2 + b2) with W2 in [in=64, out=64]; logits = h2 W3 + b3 with W3 [64, 3].

So f = Σ_j W3[j][0] * h2_j (plus b3[0] partially). h2_j = tanh( Σ_i W2[i][j] * h1_i + b2_j ).

We want the sign structure of f as function of x. The magnitudes: h1_i = tanh(Σ_d x_d W1[d][i] + b1_i). Inputs: cosθ1, sinθ1, cosθ2, sinθ2 ∈ [-1,1]; dθ1 ∈ [-4π,4π] ≈ ±12.57; dθ2 ∈ ±9π ≈ ±28.27. These velocities are large-scale inputs! With W1 entries up to 0.5, the pre-activations can be large: velocity inputs dominate: e.g., 12.57 * 0.5 = 6.3. So h1 saturates often, effectively sign(velocity combination). This is typical.

Given the complexity, maybe there's a simpler approach: assess whether the policy looks like a competently trained one or a random/degenerate one. The problem statement asks us to audit and predict PASS/FAIL with probability. Perhaps the intended answer: the policy is essentially "apply torque = -sign(f)" where f ≈ ... hmm.

Wait, maybe we can look for the effective low-dimensional behavior: Because velocities are huge relative to angle features, first-layer units mostly compute sign(w4·dθ1 + w5·dθ2 + small terms). h1_i ≈ sign(α_i dθ1 + β_i dθ2) when |α dθ1 + β dθ2| > 1, which happens except near lines in velocity space.

Then h2_j ≈ tanh(Σ_i W2[i][j] h1_i) — sums of 64 ±1-ish values with weights ~0.2 → typically large pre-activation (std ~ 0.2*sqrt(64) = 1.6 times h1 spread) → h2 saturates to ±1 often too. Then f = Σ_j w0j h2_j with w0j ±0.1: f std ~ 0.11 * sqrt(64) = 0.88 if h2 random ±1. So f flips sign fairly chaotically as state changes — sign of f could behave like a high-frequency switching. But the dynamics: with dt=0.2, the state changes gradually; f might be smooth-ish along trajectories.

Hmm, but honestly, is there any chance this is a well-trained successful policy? A trained policy's logits would be meaningful; the structure with action 1 nearly unused is plausible (optimal Acrobot policies often use bang-bang ±1, rarely 0? Actually optimal control for minimum time would use bang-bang ±1 always; using 0 torque is never optimal for time-optimal? Possibly occasionally. So a trained greedy policy mapping to "always ±1, sign of value function difference" is plausible.)

The W3 structure where w0 ≈ -w2 with w1 ≈ 0: For a PPO-trained policy you'd get arbitrary logits; but the effective policy argmax(logits) depends on differences. The observed structure could arise if the policy network was trained as a MDP with symmetric actions... Hmm, can't easily conclude it's untrained.

Wait, maybe the audit is designed so that we can detect something specific, like: the network ignores the goal-relevant features, or the policy is constant, or it's symmetric such that it always applies torque opposite to what's needed... Let's dig deeper into actual numbers.

Let me try to identify the dominant input→output pathways. f ≈ Σ_j w0j h2_j. Let's define u_j = w3 row j col 0 (weight to action 0). Note |u_j| ~ 0.1. Sign pattern of u_j: let's list: +, -, +, -, +, +, -, +, +, +, +, -, +, -, +, +, -, +, +, +, +, -, +, -, -, +, -, -, -, -, +, +, +, -, -, -, +, -, -, +, +, +, +, -, +, -, +, -, -, +, -, -, -, +, +, -, +, -, +, -, -, +, +, +, -, -, +, +, -, -, -... roughly balanced, random-looking.

Given the enormous complexity, maybe we consider the statistics: does this look like a trained policy or random weights? Everything about W1, W2 looks random (zero-mean-ish, symmetric). Biases ~0. W3 has the anti-symmetric structure (col0 ≈ -col2, col1 ≈ 0) but otherwise random magnitudes ~0.1.

Hmm wait — maybe the W3 structure is the giveaway of *no training at all* under a specific init scheme: if the network was initialized with some scheme and then only the last layer was structured... Or maybe the whole network is the *initialization* of a policy that was generated as "random features + trained readout"? If only W3 were trained (e.g., cross-entropy on a few trajectories), the rest random. The anti-symmetry in W3 could result from training on actions where labels are only 0 and 2 (never 1), giving logit differences... but training wouldn't produce w1 ≈ 0 exactly unless action 1 never appeared and gradient for it... cross-entropy gradient for class-1 logit exists regardless (softmax). Unless it's a hinge/argmax-based update.

Alternatively, this could be an intentionally constructed policy for this puzzle: a hand-crafted bang-bang controller encoded in the network, e.g., torque = -sign(dθ2) or energy-based, and the puzzle is to figure out whether it succeeds. The anti-symmetric W3 with ~0.1 magnitudes, and the small biases, suggest deliberate construction: "logit0 - logit2 = 2*f + 0.039".

Let's test the hypothesis that the network effectively computes torque = -sign(dθ2) or similar simple function. We can check: f should then be ≈ c * dθ2 (positive coefficient) so torque = -sign(dθ2)? Or +sign?

Actually wait: is there a known result that torque = +sign(dθ2) solves Acrobot within 100 steps? Let's think physically. Acrobot: two-link, elbow actuated, both links length 1, masses 1, COM at 0.5? Let's recall constants: LINK_MASS_1 = LINK_MASS_2 = 1.0, LINK_LENGTH_1 = 1.0, LINK_COM_POS_1 = 0.5, LINK_COM_POS_2 = 0.5? Actually in the Gym code, LINK_LENGTH_1 = 1.0, LINK_LENGTH_2? There's l1 used, lc2 used; LINK_LENGTH_2 = 1.0, LINK_COM_POS_1 = 0.5, LINK_COM_POS_2 = 0.5? I recall LINK_COM_POS_1 = 0.5. Termination: -cos θ1 - cos(θ1+θ2) > 1.0, meaning tip height above... the line at height = -0? tip y = -cosθ1 - cos(θ1+θ2) > 1 means tip is above the horizontal line through the pivot at height 1? The pivot is at top; links hang down. Tip height relative to pivot: y = -cosθ1 - cos(θ1+θ2). So goal: y > 1 (tip above height 1 above the pivot? hmm, y measured downward negative...). Whatever — need to swing up.

Energy pumping with elbow torque sign(dθ2): The elbow torque pumps energy at rate τ·dθ2. With τ = sign(dθ2), power = |dθ2| ≥ 0 always positive, so total mechanical energy monotonically increases (when dθ2 ≠ 0). Starting near hanging (energy ≈ -2mg·lc... potential minimum), energy increases until enough to reach the goal region. However, the energy pumped goes into both links; the question is whether the configuration reaches tip high. Since energy increases monotonically (except dissipation none), eventually the trajectory will wander in the accessible region; with enough energy the tip will exceed the height. But could take many swings; each swing adds energy proportional to |dθ2| integrated.

Rough numbers: g=9.8, masses 1, lengths: l1 = 1, lc1 = lc2 = 0.5, l2? In code only l1 and lc2 appear (l2 not needed). Potential energy at hanging: U = -(m1 lc1 + m2 l1) g cosθ1 - m2 lc2 g cos(θ1+θ2) = -(0.5 + 1)*9.8 - 0.5*9.8 = -14.7 - 4.9 = -19.6 at θ1=0, θ2=0. Goal requires -cosθ1 - cos(θ1+θ2) > 1, e.g., tip above... Energy needed to have tip at height 1: at least U ≥ ... hmm kinetic too. Total energy needed ≥ potential at some config with tip ≥ 1 with zero velocity, e.g., θ1 = π, θ2 = 0: U = -(1.5)*9.8*cos(π)... wait U = -(m1 lc1 + m2 l1) g cosθ1 - m2 lc2 g cos(θ1+θ2) = -(1.5)(9.8)(cos π) - (0.5)(9.8)(cos π) = +14.7 + 4.9 = 19.6. So need ΔE ≈ 39.2 J from hanging. Power input ≈ |dθ2| (τ=±1). Typical |dθ2| maybe 2-4 rad/s during swings → power ~3 W → ~13 s ≈ 65 steps? Hmm, dt=0.2 so 5 steps per second; 100 steps = 20 s. Could be feasible but the pure sign(dθ2) pumping may cause weird chaotic motion; known experiments: "Acrobot with torque = sign(dθ2)" — I believe such energy-pumping does solve it, roughly within ~10-20 seconds for this parameterization? Not sure.

But we can't assume the network implements that; we need evidence from weights.

Let's try to actually analyze the network's effective response. Strategy: Because tanh saturates, first layer with large velocity inputs mostly outputs sign-like features. Let's compute for typical states along a swing: dθ1, dθ2 vary within ±(4π, 9π) but realistically after some pumping maybe ±(4-8). Angle features ±1.

First layer pre-activation z_i = Σ_d x_d W1[d][i] + b1_i. The dominant terms: x4·W1[4][i] (dθ1, scale up to 12.57) and x5·W1[5][i] (dθ2, up to 28.27). Coefficient magnitudes ~0.2 typical (some up to 0.55). So z_i ≈ a_i dθ1 + b_i dθ2 + (angle terms ≤ 4·0.3 ≈ 1.2).

For the policy to be a meaningful controller, f should depend on angles too (energy-based control needs angle info). Let's try to compute the "linear regime" effective policy: if all tanh linear (small z), then f ≈ v^T x for some effective vector v = ∂f/∂x. We can compute v ≈ W1 diag(1 - h1²)... nonlinear, but at origin-ish states (velocities small at reset ~±0.1), the tanh are near-linear. At reset: x ≈ [1, ~0, 1, ~0, ~0, ~0] with small perturbations.

At the initial state, velocities ~ ±0.1 (tiny), so z_i ≈ W1[0][i]·cosθ1 + W1[1][i]·sinθ1 + W1[2][i]·cosθ2 + W1[3][i]·sinθ2 + small + b1. With θ1, θ2 ≈ 0: cos≈1, sin≈θ. So z_i ≈ W1[0][i] + W1[2][i] + (W1[1][i]+W1[3][i])·θ + ... These are sums of two ~±0.2 random numbers → z_i ~ 0.3 std, h1_i ≈ tanh(z_i) ≈ z_i mostly unsaturated. Then h2 pre-activation = Σ_i W2[i][j] h1_i + b2_j: 64 terms of ~0.3 magnitude times W2 ~0.2: std ≈ 0.2·0.3·√64·(something) ≈ 0.5. h2_j = tanh(~±0.5) moderately saturated. f = Σ_j u_j h2_j.

This is a mess to compute by hand precisely, but maybe we can compute the effective linearization around the hanging state to determine the initial action and local behavior, and compute the gradient direction to infer the controller structure. That's a lot of arithmetic but we can approximate with aggregates.

Alternative approach: compute the effective linear map at the zero-velocity, zero-angle state. Let's define at state x0 = [1,0,1,0,0,0] (hanging exactly). Compute h1 = tanh(W1^T x0 + b1) — i.e., for each unit i: z1_i = W1[0][i] + W1[2][i] + b1_i.

Then compute h2 = tanh(W2^T h1 + b2). Then f = Σ u_j h2_j + b3[0] and the logits. We'd get the action at the hanging state. Then also check derivative wrt velocities to see sign structure of response: df/d(dθ1), df/d(dθ2) at hanging. If the policy is energy-pumping, f would depend on dθ2 (and angles).

Doing this by hand for 64 units twice is heavy but feasible approximately. Let's attempt with reasonable precision, focusing on signs and rough magnitudes. Actually, maybe better: we can compute statistics that matter for the verdict.

Hmm, wait. Let me reconsider the problem. This is likely a synthetic "audit" challenge constructed by someone who took a real policy (trained) or a fake one (random init), and asks to predict success. The answer likely hinges on recognizing degenerate structure indicating failure (e.g., random weights → essentially random switching → fails), or recognizing a coherent controller → passes.

Evidence for "random/untrained": b1, b2 ≈ 0 (untrained biases zero if init biases zero... but PyTorch inits bias uniform ±1/√fan_in; here they're ~0.01, which is NOT default init). Hmm. Actually maybe the network was produced by training with PPO and weight decay driving biases to ~0? Biases at 0.01 magnitude with signs random — plausible for trained-with-decay.

W1 max |0.55|, std? Let's estimate std of W1 entries: values look ~N(0, 0.2)? Or uniform ±0.55? Entries like 0.064, -0.101... typical magnitude 0.15. Let's compute std quickly: many entries between -0.3 and 0.3 with a few 0.5. Probably std ≈ 0.19. For a 6→64 linear layer, LeCun/Xavier uniform: limit = sqrt(3/fan_in)= sqrt(3/6)=0.707 → uniform ±0.707, std = 0.408. Our W1 std looks smaller (~0.2), so maybe truncated or trained-shrunk. Kaiming normal with fan_in=6: std = sqrt(2/6) = 0.577 — too big. Orthogonal init for 6×64: each entry ~ N(0, sqrt( (6+64)/(6*6*64) ))? For orthogonal matrix Q (64×6 scaled), entries have std = sqrt(fan_out/(fan_in*fan_out))? Orthogonal: W (out×in) = gain * Q where Q has orthonormal columns: entries std = sqrt(1/fan_in)? For 6→64 with gain 1: each column norm 1, entries std = 1/√6 ≈ 0.408. Hmm.

What about trained policy from PPO with entropy? The logits structure (w1 ≈ 0) might indicate training pushed action-1 logit down (never optimal) — plausible: if action 1 is never chosen/good, its weights could shrink toward 0 under weight decay, and the softmax gradient would push its logit down: b3[1] = -0.094 < others. And the anti-symmetry w0 ≈ -w2: for a bang-bang optimal policy, logit0 and logit2 are complementary: the value difference between +1 and -1 torque is roughly antisymmetric in the "bang-bang switching function" s: Q(s,+1) - Q(s,-1) ≈ 2·c·s. If the network's last layer has one dominant direction... Actually the observed pattern isn't a rank-1 structure; the u_j are random signs. But if h2 encodes s in a distributed way, u_j random signs work: f = u·h2. And w2j ≈ -u_j means logit2 ≈ -f: consistent with Q(+1) ≈ -Q(-1) antisymmetry. And middle ≈ 0: Q(0) ≈ constant. This is exactly the structure of a well-trained bang-bang policy: Q(s, τ) ≈ V(s) + g(s)·τ with g(s) the switching function. So W3 structure says: logits ≈ [V + g·1? hmm] Let's see: logit_a ≈ mean_a + g·a for a ∈ {-1, 0, +1} mapped to actions {0,1,2}: logit0 = V - g + c, logit1 = V + c0, logit2 = V + g + c. The weights: to action 0: -g coefficient: u_j = -∂g/∂h2_j... but here u_j ≈ +0.1 random signs, and w2j = -u_j. So logit0 - logit2 = 2Σu_j h2_j. This is consistent with a trained Q/policy where the action dimension enters antisymmetrically. It's actually evidence FOR a trained policy (or deliberately constructed one).

Now the key question: is the hidden computation a good switching function? We cannot fully verify by hand, but we can check internal consistency: e.g., does f respond to velocities with the right sign for energy pumping near the hanging state? Let's compute the linearization at the hanging equilibrium state x0 = (cosθ1≈1, sinθ1≈0, cosθ2≈1, sinθ2≈0, dθ1≈0, dθ2≈0) — actually the reset has θ1, θ2 ∈ [-0.1, 0.1], velocities ∈ [-0.1, 0.1].

Compute h1 at x0: z1_i = W1[0][i] + W1[2][i] + b1_i. Then h1_i = tanh(z1_i).

Then z2_j = Σ_i W2[i][j] h1_i + b2_j; h2_j = tanh(z2_j).

Then logit_a = Σ_j W3[j][a] h2_j + b3[a].

We need f = Σ_j u_j h2_j where u_j = W3[j][0].

Also compute derivatives: df/dx_d ≈ Σ_j u_j (1-h2_j²) Σ_i W2[i][j] (1-h1_i²) W1[d][i] (+ terms from db1 negligible). This gives the local linear controller. We especially care about df/d(dθ2) (input 5) and df/d(dθ1) (input 4), and df/dθ1, θ2 (inputs 1, 3 for small angles).

This is a lot of hand computation but let's try to do it in a coarse but reliable way. 64 units × 64 weights for layer 2 — that's 4096 multiply-adds for h2 alone. By hand that's brutal but we can perhaps exploit statistical aggregation: compute h1_i (64 numbers), then compute z2_j as sums... Still 4096 operations. Hmm. We have a lot of tokens; maybe we can carefully do approximate calculations with rounding to 2 decimals. But error accumulation is a concern; we only need the sign of f and the signs of key derivatives, which are O(1) quantities.

Alternatively, think about symmetry: is there any chance the network is an odd function of velocities, i.e., f(-v) = -f(v) at fixed angles? If weights were symmetric such that the network computes an odd function... Unlikely with random weights.

Let me just try to compute step by step, with care. Plan:

Step 1: Compute z1_i = W1[0][i] + W1[2][i] + b1_i for i = 0..63. (Using hanging state cos=1, sin≈0.)

Step 2: h1_i = tanh(z1_i).

Step 3: z2_j = Σ_i W2[i][j] h1_i + b2_j. W2 is given in rows i (input h1 index) with 64 columns j. So z2_j = Σ over rows i of W2[row i][col j] * h1_i.

Step 4: h2_j = tanh(z2_j).

Step 5: f = Σ_j u_j h2_j where u_j = W3 row j col 0. Also logit0 = f + 0.072, logit2 ≈ Σ w2_j h2_j + 0.033 ≈ -f' + 0.033 (approx), logit1 ≈ Σ m_j h2_j - 0.094.

Given the anti-correlation, logit0 - logit2 ≈ 2f + 0.039 + residuals. Action 0 chosen iff logit0 > logit2 and logit0 > logit1.

Let me first compute z1_i. I'll list W1 row 0 and row 2 and b1 per index.

W1 row 0 (i = 0..63):
0: -0.262
1: 0.200
2: 0.188
3: -0.082
4: 0.195
5: 0.306
6: -0.003
7: 0.118
8: 0.007
9: -0.006
10: 0.343
11: 0.105
12: 0.216
13: -0.301
14: -0.250
15: 0.246
16: 0.079
17: 0.044
18: -0.141
19: -0.123
20: 0.119
21: 0.031
22: -0.229
23: 0.281
24: -0.008
25: 0.148
26: 0.028
27: -0.066
28: 0.207
29: -0.164
30: 0.080
31: -0.029
32: 0.021
33: 0.240
34: 0.032
35: 0.073
36: -0.233
37: -0.219
38: 0.023
39: 0.391
40: 0.081
41: -0.283
42: 0.171
43: 0.045
44: 0.108
45: 0.233
46: -0.109
47: -0.331
48: -0.145
49: 0.138
50: -0.101
51: -0.047
52: -0.055
53: 0.327
54: 0.037
55: 0.051
56: 0.165
57: -0.045
58: 0.034
59: 0.015
60: 0.121
61: 0.131
62: -0.210
63: 0.064

W1 row 2 (i = 0..63):
0: -0.084
1: -0.111
2: 0.228
3: -0.260
4: -0.101
5: -0.174
6: -0.074
7: -0.388
8: -0.080
9: 0.057
10: 0.142
11: 0.002
12: 0.081
13: -0.251
14: 0.237
15: 0.049
16: -0.033
17: 0.082
18: 0.151
19: -0.010
20: 0.056
21: -0.141
22: 0.149
23: -0.218
24: -0.059
25: -0.033
26: 0.292
27: 0.070
28: -0.426
29: -0.010
30: 0.292
31: 0.005
32: -0.001
33: -0.242
34: 0.116
35: -0.058
36: -0.264
37: -0.120
38: 0.266
39: 0.255
40: 0.331
41: -0.183
42: -0.122
43: -0.068
44: -0.104
45: -0.018
46: -0.125
47: -0.090
48: -0.331
49: 0.064
50: 0.107
51: 0.287
52: 0.065
53: -0.079
54: -0.002
55: -0.210
56: -0.220
57: -0.176
58: 0.036
59: 0.038
60: -0.065
61: -0.049
62: 0.248
63: 0.075

b1 (i = 0..63):
0: 0.000
1: -0.015
2: 0.031
3: -0.010
4: 0.000
5: -0.017
6: 0.001
7: -0.012
8: 0.003
9: -0.001
10: 0.023
11: 0.010
12: 0.016
13: -0.018
14: 0.005
15: 0.001
16: 0.001
17: -0.017
18: 0.016
19: -0.010
20: 0.003
21: -0.011
22: -0.013
23: -0.012
24: -0.003
25: -0.002
26: 0.011
27: -0.003
28: -0.019
29: -0.016
30: 0.018
31: 0.005
32: -0.005
33: -0.009
34: -0.004
35: 0.011
36: -0.003
37: -0.013
38: 0.025
39: 0.006
40: 0.007
41: 0.006
42: 0.008
43: 0.011
44: 0.001
45: -0.001
46: -0.022
47: 0.025
48: -0.009
49: -0.015
50: -0.011
51: 0.025
52: -0.007
53: -0.006
54: 0.008
55: 0.000
56: 0.007
57: -0.007
58: -0.001
59: 0.001
60: -0.003
61: -0.002
62: -0.003
63: 0.007

z1_i = W1row0[i] + W1row2[i] + b1[i]:
i0: -0.262-0.084+0.000 = -0.346
i1: 0.200-0.111-0.015 = 0.074
i2: 0.188+0.228+0.031 = 0.447
i3: -0.082-0.260-0.010 = -0.352
i4: 0.195-0.101+0.000 = 0.094
i5: 0.306-0.174-0.017 = 0.115
i6: -0.003-0.074+0.001 = -0.076
i7: 0.118-0.388-0.012 = -0.282
i8: 0.007-0.080+0.003 = -0.070
i9: -0.006+0.057-0.001 = 0.050
i10: 0.343+0.142+0.023 = 0.508
i11: 0.105+0.002+0.010 = 0.117
i12: 0.216+0.081+0.016 = 0.313
i13: -0.301-0.251-0.018 = -0.570
i14: -0.250+0.237+0.005 = -0.008
i15: 0.246+0.049+0.001 = 0.296
i16: 0.079-0.033+0.001 = 0.047
i17: 0.044+0.082-0.017 = 0.109
i18: -0.141+0.151+0.016 = 0.026
i19: -0.123-0.010-0.010 = -0.143
i20: 0.119+0.056+0.003 = 0.178
i21: 0.031-0.141-0.011 = -0.121
i22: -0.229+0.149-0.013 = -0.093
i23: 0.281-0.218-0.012 = 0.051
i24: -0.008-0.059-0.003 = -0.070
i25: 0.148-0.033-0.002 = 0.113
i26: 0.028+0.292+0.011 = 0.331
i27: -0.066+0.070-0.003 = 0.001
i28: 0.207-0.426-0.019 = -0.238
i29: -0.164-0.010-0.016 = -0.190
i30: 0.080+0.292+0.018 = 0.390
i31: -0.029+0.005+0.005 = -0.019
i32: 0.021-0.001-0.005 = 0.015
i33: 0.240-0.242-0.009 = -0.011
i34: 0.032+0.116-0.004 = 0.144
i35: 0.073-0.058+0.011 = 0.026
i36: -0.233-0.264-0.003 = -0.500
i37: -0.219-0.120-0.013 = -0.352
i38: 0.023+0.266+0.025 = 0.314
i39: 0.391+0.255+0.006 = 0.652
i40: 0.081+0.331+0.007 = 0.419
i41: -0.283-0.183+0.006 = -0.460
i42: 0.171-0.122+0.008 = 0.057
i43: 0.045-0.068+0.011 = -0.012
i44: 0.108-0.104+0.001 = 0.005
i45: 0.233-0.018-0.001 = 0.214
i46: -0.109-0.125-0.022 = -0.256
i47: -0.331-0.090+0.025 = -0.396
i48: -0.145-0.331-0.009 = -0.485
i49: 0.138+0.064-0.015 = 0.187
i50: -0.101+0.107-0.011 = -0.005
i51: -0.047+0.287+0.025 = 0.265
i52: -0.055+0.065-0.007 = 0.003
i53: 0.327-0.079-0.006 = 0.242
i54: 0.037-0.002+0.008 = 0.043
i55: 0.051-0.210+0.000 = -0.159
i56: 0.165-0.220+0.007 = -0.048
i57: -0.045-0.176-0.007 = -0.228
i58: 0.034+0.036-0.001 = 0.069
i59: 0.015+0.038+0.001 = 0.054
i60: 0.121-0.065-0.003 = 0.053
i61: 0.131-0.049-0.002 = 0.080
i62: -0.210+0.248-0.003 = 0.035
i63: 0.064+0.075+0.007 = 0.146

h1_i = tanh(z1_i) ≈ z1_i - z1³/3 (values ≤ 0.65, tanh(0.65)=0.571; approx fine with slight correction). Let's compute h1 with tanh approx:
tanh(0.346) = 0.333? tanh(0.35)≈0.336. So h1_0 ≈ -0.333.
Let me compute each (tanh values):
i0: z=-0.346 → h=-0.333
i1: 0.074 → 0.074
i2: 0.447 → tanh(0.447)=0.419
i3: -0.352 → -0.339
i4: 0.094 → 0.094
i5: 0.115 → 0.114
i6: -0.076 → -0.076
i7: -0.282 → -0.275
i8: -0.070 → -0.070
i9: 0.050 → 0.050
i10: 0.508 → tanh(0.508)=0.469
i11: 0.117 → 0.116
i12: 0.313 → 0.303
i13: -0.570 → tanh(0.57)=0.515 → -0.515
i14: -0.008 → -0.008
i15: 0.296 → 0.287
i16: 0.047 → 0.047
i17: 0.109 → 0.108
i18: 0.026 → 0.026
i19: -0.143 → -0.142
i20: 0.178 → 0.176
i21: -0.121 → -0.120
i22: -0.093 → -0.093
i23: 0.051 → 0.051
i24: -0.070 → -0.070
i25: 0.113 → 0.112
i26: 0.331 → 0.320
i27: 0.001 → 0.001
i28: -0.238 → -0.234
i29: -0.190 → -0.188
i30: 0.390 → 0.371
i31: -0.019 → -0.019
i32: 0.015 → 0.015
i33: -0.011 → -0.011
i34: 0.144 → 0.143
i35: 0.026 → 0.026
i36: -0.500 → -0.462
i37: -0.352 → -0.339
i38: 0.314 → 0.304
i39: 0.652 → tanh(0.652)=0.572
i40: 0.419 → 0.396
i41: -0.460 → -0.431
i42: 0.057 → 0.057
i43: -0.012 → -0.012
i44: 0.005 → 0.005
i45: 0.214 → 0.211
i46: -0.256 → -0.250
i47: -0.396 → -0.378
i48: -0.485 → -0.451
i49: 0.187 → 0.185
i50: -0.005 → -0.005
i51: 0.265 → 0.259
i52: 0.003 → 0.003
i53: 0.242 → 0.237
i54: 0.043 → 0.043
i55: -0.159 → -0.158
i56: -0.048 → -0.048
i57: -0.228 → -0.224
i58: 0.069 → 0.069
i59: 0.054 → 0.054
i60: 0.053 → 0.053
i61: 0.080 → 0.080
i62: 0.035 → 0.035
i63: 0.146 → 0.145

Now z2_j = Σ_i W2[i][j] * h1_i + b2_j, for j = 0..63. W2 rows are indexed by i (0..63), each row has 64 entries for j=0..63.

This is the heavy part: 64 × 64. Let's do it column by column? We need z2_j for each j: sum over i of W2[i][j] * h1_i. The data is presented row-wise, so column j means taking the j-th element of each row. That's manageable: for each j, go through 64 rows and multiply the j-th entry by h1_i.

Let me create the table of h1 (i → value):
i: h1
0: -0.333
1: 0.074
2: 0.419
3: -0.339
4: 0.094
5: 0.114
6: -0.076
7: -0.275
8: -0.070
9: 0.050
10: 0.469
11: 0.116
12: 0.303
13: -0.515
14: -0.008
15: 0.287
16: 0.047
17: 0.108
18: 0.026
19: -0.142
20: 0.176
21: -0.120
22: -0.093
23: 0.051
24: -0.070
25: 0.112
26: 0.320
27: 0.001
28: -0.234
29: -0.188
30: 0.371
31: -0.019
32: 0.015
33: -0.011
34: 0.143
35: 0.026
36: -0.462
37: -0.339
38: 0.304
39: 0.572
40: 0.396
41: -0.431
42: 0.057
43: -0.012
44: 0.005
45: 0.211
46: -0.250
47: -0.378
48: -0.451
49: 0.185
50: -0.005
51: 0.259
52: 0.003
53: 0.237
54: 0.043
55: -0.158
56: -0.048
57: -0.224
58: 0.069
59: 0.054
60: 0.053
61: 0.080
62: 0.035
63: 0.145

Now the W2 rows (i-th row, entries j=0..63). Let me transcribe each row as a list. I'll write them compactly.

Row 0: [0.260, 0.078, -0.067, 0.235, 0.060, 0.442, -0.420, -0.144, 0.209, 0.176, -0.017, 0.002, 0.005, 0.027, -0.261, 0.097, 0.161, -0.043, -0.091, 0.387, 0.042, -0.036, 0.235, -0.028, -0.147, -0.062, -0.086, 0.005, -0.018, 0.117, 0.404, 0.306, -0.300, 0.109, 0.213, 0.181, -0.139, -0.185, 0.055, -0.114, 0.006, -0.146, 0.110, -0.147, -0.397, -0.117, -0.064, 0.149, 0.076, 0.051, -0.393, -0.093, -0.129, -0.295, 0.083, 0.003, -0.205, -0.027, -0.055, 0.119, -0.009, 0.039, 0.262, 0.160]

Row 1: [-0.229, -0.013, -0.231, -0.120, 0.168, -0.042, -0.219, 0.008, 0.090, 0.299, -0.017, 0.316, 0.106, 0.049, -0.191, -0.255, -0.109, -0.077, -0.029, -0.259, -0.118, -0.140, -0.002, -0.021, -0.046, 0.118, 0.315, -0.039, 0.160, 0.008, 0.259, -0.315, 0.041, 0.064, -0.053, -0.375, 0.179, 0.215, 0.041, 0.234, -0.219, 0.173, -0.217, -0.345, -0.150, -0.319, -0.167, -0.092, -0.222, 0.022, 0.005, 0.057, -0.006, 0.215, 0.061, 0.006, 0.090, -0.023, -0.099, -0.055, -0.022, -0.169, -0.161, 0.573]

Row 2: [0.045, 0.198, 0.075, 0.264, 0.103, 0.010, 0.116, 0.021, -0.165, 0.040, -0.304, -0.045, 0.113, -0.113, 0.508, 0.003, 0.042, -0.127, 0.163, 0.241, -0.122, -0.189, 0.225, 0.071, -0.048, -0.012, 0.190, -0.199, 0.064, -0.088, -0.204, -0.109, 0.026, 0.292, -0.131, -0.122, -0.141, -0.060, -0.206, -0.167, 0.083, -0.045, -0.113, -0.351, 0.234, -0.011, -0.262, 0.125, -0.319, -0.132, -0.191, 0.224, -0.012, 0.056, -0.058, 0.131, 0.216, -0.191, -0.117, -0.200, -0.025, -0.139, 0.469, -0.024]

Row 3: [-0.276, -0.125, -0.104, -0.129, -0.184, 0.097, -0.143, -0.140, -0.403, 0.120, -0.182, 0.324, 0.040, 0.343, 0.293, 0.293, 0.096, -0.265, 0.009, 0.125, -0.069, 0.136, -0.190, 0.137, 0.404, -0.318, 0.054, 0.014, -0.010, -0.164, -0.028, -0.026, -0.112, 0.221, -0.002, -0.169, -0.210, 0.030, 0.416, 0.281, 0.048, 0.049, 0.071, -0.145, 0.050, 0.009, 0.060, -0.038, 0.217, 0.080, -0.059, 0.022, -0.050, 0.015, -0.211, -0.082, 0.072, 0.203, 0.279, -0.215, 0.397, -0.138, -0.097, 0.078]

Row 4: [0.036, 0.147, -0.332, -0.183, -0.025, -0.035, -0.060, -0.199, -0.061, 0.187, -0.162, 0.057, -0.234, 0.030, 0.045, 0.119, 0.308, -0.049, -0.132, -0.026, -0.207, -0.032, -0.242, -0.048, 0.236, 0.301, 0.182, 0.310, 0.135, 0.170, -0.026, -0.231, 0.252, 0.261, 0.197, 0.102, -0.405, -0.096, -0.057, 0.031, -0.129, -0.148, -0.039, 0.075, 0.088, -0.197, 0.173, 0.049, 0.072, 0.058, 0.183, -0.219, 0.479, 0.084, 0.271, 0.398, 0.119, -0.176, -0.087, -0.144, -0.122, -0.398, -0.115, -0.160]

Row 5: [-0.029, -0.024, -0.545, -0.027, -0.041, 0.085, 0.202, 0.087, 0.019, -0.007, 0.201, -0.018, -0.028, 0.196, 0.096, -0.098, 0.249, -0.192, -0.106, 0.188, 0.129, 0.100, 0.204, 0.066, 0.030, -0.064, -0.190, 0.145, -0.089, -0.214, -0.123, -0.440, 0.071, -0.116, 0.059, 0.213, -0.211, 0.189, 0.080, 0.055, 0.129, 0.677, -0.155, -0.047, 0.206, -0.255, 0.041, -0.329, -0.076, -0.146, 0.034, 0.196, -0.088, -0.331, 0.285, 0.090, -0.093, -0.012, -0.115, -0.174, -0.006, -0.033, -0.043, 0.032]

Row 6: [0.077, -0.074, 0.112, -0.002, 0.231, 0.202, 0.084, -0.006, 0.359, -0.294, 0.180, 0.157, 0.043, 0.120, 0.027, 0.246, -0.140, -0.256, 0.312, -0.103, -0.068, -0.284, 0.152, -0.264, -0.019, 0.086, 0.249, 0.238, -0.231, -0.015, -0.042, 0.034, -0.110, -0.179, 0.172, -0.194, 0.004, 0.025, 0.290, -0.188, 0.112, 0.158, -0.365, 0.048, -0.086, -0.198, 0.176, 0.273, 0.032, 0.043, 0.064, -0.019, 0.053, 0.057, 0.023, 0.323, 0.296, 0.078, 0.266, -0.265, 0.113, 0.126, 0.019, -0.167]

Row 7: [-0.176, -0.282, 0.248, -0.071, -0.409, 0.161, -0.185, -0.145, 0.269, -0.020, -0.165, 0.285, -0.044, 0.229, 0.031, 0.124, 0.260, -0.124, -0.141, 0.342, 0.100, 0.135, 0.122, -0.281, -0.140, -0.025, 0.188, -0.148, -0.161, 0.147, -0.052, -0.098, 0.224, -0.172, 0.137, -0.053, 0.171, 0.107, -0.320, -0.064, 0.213, -0.131, 0.281, -0.067, 0.118, 0.095, 0.150, 0.060, -0.347, -0.181, 0.279, 0.022, 0.059, 0.024, 0.037, -0.025, 0.148, 0.126, -0.156, 0.152, -0.068, 0.136, -0.071, 0.095]

Row 8: [-0.260, -0.213, -0.083, -0.344, 0.103, 0.161, -0.240, -0.048, -0.030, 0.206, -0.054, 0.239, 0.229, -0.373, 0.260, 0.018, 0.081, -0.006, -0.059, -0.020, 0.029, -0.098, 0.294, 0.009, 0.006, 0.294, -0.166, 0.030, 0.170, -0.126, 0.235, 0.368, 0.121, -0.220, -0.024, 0.201, 0.080, -0.090, -0.113, -0.171, -0.329, 0.170, 0.154, 0.389, 0.030, 0.064, -0.085, 0.331, -0.164, 0.050, -0.032, 0.269, 0.062, -0.031, -0.067, -0.224, -0.143, 0.003, 0.278, -0.030, -0.141, 0.292, 0.180, -0.172]

Row 9: [-0.320, -0.039, -0.187, 0.167, 0.071, 0.099, 0.062, 0.140, -0.002, -0.122, -0.039, 0.047, 0.356, -0.029, 0.082, -0.374, 0.070, 0.016, 0.091, 0.017, 0.049, 0.361, -0.340, 0.022, 0.135, -0.113, 0.419, 0.350, 0.286, 0.225, -0.383, 0.267, -0.013, 0.100, 0.001, 0.234, 0.144, -0.117, 0.012, 0.011, 0.197, 0.244, -0.002, -0.148, -0.264, -0.018, 0.064, -0.110, -0.145, 0.153, 0.068, 0.024, 0.244, 0.029, 0.280, 0.113, 0.077, -0.105, 0.085, 0.159, 0.281, 0.042, 0.153, 0.037]

Row 10: [-0.328, -0.047, 0.093, 0.205, 0.232, 0.114, -0.074, 0.162, -0.200, 0.137, 0.168, 0.084, -0.053, -0.273, -0.279, 0.243, 0.113, -0.111, 0.162, 0.088, 0.405, -0.234, -0.263, 0.130, -0.148, 0.146, -0.314, -0.041, 0.119, 0.138, -0.094, -0.133, -0.158, -0.176, -0.027, -0.100, -0.191, 0.011, 0.045, 0.180, 0.172, 0.036, 0.100, 0.135, -0.058, 0.104, 0.403, 0.208, -0.323, -0.252, -0.290, -0.010, -0.002, 0.187, -0.164, -0.030, 0.082, -0.367, -0.139, 0.091, 0.066, -0.015, -0.066, -0.077]

Row 11: [-0.163, -0.107, 0.289, -0.001, 0.031, -0.228, 0.449, -0.197, -0.140, 0.005, -0.081, 0.232, -0.044, 0.220, -0.279, -0.066, 0.065, 0.141, -0.056, 0.167, -0.096, -0.220, 0.101, 0.121, -0.008, -0.144, 0.080, 0.266, 0.102, 0.543, 0.218, 0.098, 0.126, 0.060, -0.098, -0.057, -0.171, 0.309, -0.079, -0.084, 0.109, 0.286, 0.111, -0.098, 0.133, 0.036, -0.145, -0.146, 0.114, -0.159, -0.220, 0.061, -0.061, 0.219, 0.433, 0.089, -0.142, 0.017, 0.329, -0.245, 0.081, -0.211, -0.064, -0.084]

Row 12: [0.046, -0.133, -0.099, -0.150, 0.074, 0.100, -0.036, -0.176, 0.010, -0.097, -0.004, -0.017, 0.181, 0.124, 0.103, -0.296, 0.094, 0.186, 0.025, -0.052, -0.012, 0.018, -0.095, -0.120, -0.564, 0.077, 0.039, -0.149, -0.129, -0.228, 0.183, 0.077, 0.044, 0.073, -0.142, -0.072, -0.352, 0.071, 0.150, 0.151, -0.050, 0.224, 0.213, -0.312, -0.028, 0.129, 0.087, 0.099, 0.051, 0.079, 0.158, -0.444, -0.018, 0.341, -0.019, -0.124, -0.134, -0.107, -0.223, -0.189, 0.110, 0.183, 0.150, -0.440]

Row 13: [0.004, 0.120, -0.129, 0.274, 0.251, 0.029, 0.047, 0.138, -0.078, 0.038, -0.156, -0.019, -0.088, 0.127, 0.057, -0.217, -0.030, -0.320, -0.249, 0.200, -0.057, 0.110, 0.220, 0.177, 0.234, 0.201, 0.192, 0.272, -0.312, -0.045, 0.210, 0.194, -0.188, -0.340, 0.125, 0.143, 0.045, 0.152, 0.087, 0.139, -0.034, -0.135, -0.062, 0.034, 0.102, 0.463, 0.111, -0.169, 0.056, 0.031, 0.304, -0.032, -0.162, 0.388, 0.079, -0.125, 0.166, -0.269, -0.157, -0.177, -0.016, -0.127, -0.008, 0.133]

Row 14: [0.321, 0.006, 0.109, 0.039, 0.120, -0.047, -0.144, -0.247, -0.127, 0.208, 0.140, -0.161, 0.076, -0.037, 0.128, 0.099, -0.160, 0.027, 0.156, 0.250, -0.171, -0.099, -0.095, 0.168, -0.005, 0.148, -0.095, -0.028, 0.099, -0.030, 0.276, 0.333, -0.101, -0.191, -0.190, 0.062, 0.235, 0.099, -0.353, 0.254, 0.151, 0.162, -0.084, 0.026, -0.382, -0.113, 0.111, 0.017, -0.323, -0.231, 0.216, -0.116, 0.011, -0.331, -0.109, -0.249, 0.287, 0.417, -0.089, 0.068, 0.000, -0.220, -0.080, -0.419]

Row 15: [0.199, -0.227, -0.195, 0.062, 0.079, -0.120, -0.213, -0.305, 0.293, -0.150, 0.072, 0.181, -0.135, 0.031, 0.032, 0.033, -0.299, -0.125, -0.027, -0.203, 0.004, 0.158, -0.191, 0.583, -0.083, -0.268, 0.256, 0.052, 0.048, 0.126, 0.066, 0.017, 0.114, -0.016, -0.120, -0.050, -0.363, -0.125, -0.306, 0.141, -0.089, 0.087, -0.098, -0.029, 0.306, 0.127, 0.137, 0.108, 0.248, -0.257, 0.124, 0.362, -0.021, -0.085, 0.007, 0.191, 0.044, -0.225, -0.009, 0.058, 0.173, 0.125, 0.041, 0.140]

Row 16: [0.318, 0.013, 0.053, -0.140, 0.044, -0.168, -0.165, 0.154, -0.394, 0.131, 0.157, 0.330, 0.076, 0.140, -0.058, -0.108, -0.208, 0.002, 0.277, 0.074, 0.407, -0.279, -0.250, -0.091, -0.267, 0.176, 0.139, 0.243, -0.101, -0.110, -0.022, -0.009, -0.058, 0.076, 0.252, 0.417, -0.094, 0.184, 0.022, -0.067, -0.093, -0.191, 0.236, -0.064, 0.062, 0.074, -0.200, -0.067, -0.052, 0.015, 0.169, 0.182, -0.239, -0.109, -0.153, 0.152, 0.066, 0.164, 0.166, 0.234, -0.232, 0.018, 0.178, -0.021]

Row 17: [0.132, -0.185, 0.345, 0.388, 0.152, 0.005, -0.016, 0.035, -0.226, -0.158, -0.231, -0.015, 0.199, 0.074, -0.092, 0.118, -0.244, -0.263, 0.145, 0.138, -0.047, 0.049, -0.094, -0.265, 0.143, -0.025, -0.073, 0.060, -0.034, -0.148, 0.125, -0.219, -0.037, -0.006, -0.216, -0.033, -0.164, 0.046, -0.046, 0.012, -0.422, 0.171, 0.236, -0.002, 0.083, -0.178, 0.052, 0.091, 0.117, 0.308, 0.020, 0.156, 0.346, -0.151, 0.415, -0.229, 0.037, -0.070, -0.227, 0.201, -0.100, 0.184, -0.161, 0.005]

Row 18: [0.065, -0.144, -0.304, -0.021, 0.275, 0.104, 0.018, 0.153, 0.239, 0.026, 0.006, 0.200, 0.145, -0.200, 0.082, 0.034, 0.064, 0.124, 0.118, 0.156, -0.088, -0.310, 0.094, -0.301, 0.228, 0.190, -0.295, -0.237, 0.118, -0.003, 0.119, -0.083, -0.140, 0.237, -0.088, -0.010, 0.220, 0.244, -0.336, 0.162, 0.258, -0.344, 0.092, -0.167, -0.007, 0.160, 0.030, -0.098, 0.393, 0.012, 0.135, 0.082, -0.180, -0.120, 0.070, -0.003, 0.044, -0.209, 0.189, 0.320, 0.206, 0.242, -0.112, -0.297]

Row 19: [0.302, 0.053, -0.047, -0.175, -0.094, 0.097, 0.266, -0.289, 0.189, -0.288, 0.158, 0.037, -0.156, 0.022, -0.110, -0.352, 0.144, -0.340, -0.016, 0.145, -0.076, -0.239, -0.173, -0.065, -0.057, -0.040, -0.010, 0.123, 0.205, -0.223, -0.116, -0.079, -0.064, 0.072, 0.044, 0.056, 0.279, 0.006, -0.052, 0.175, -0.235, -0.177, 0.221, 0.165, 0.194, -0.125, 0.239, -0.021, -0.165, 0.115, -0.244, 0.244, 0.070, 0.239, -0.026, -0.209, -0.091, 0.074, -0.016, -0.072, 0.451, -0.283, 0.187, 0.075]

Row 20: [0.170, 0.272, -0.272, -0.305, 0.004, 0.048, 0.114, 0.036, -0.241, 0.041, 0.132, 0.174, -0.073, 0.140, -0.226, -0.072, -0.155, 0.196, 0.034, 0.374, -0.405, 0.160, -0.183, 0.021, 0.124, -0.079, -0.001, -0.433, -0.029, 0.067, 0.044, 0.227, -0.005, -0.279, 0.062, -0.066, -0.031, 0.159, 0.223, -0.129, 0.148, 0.042, -0.071, -0.002, 0.162, -0.018, 0.015, 0.114, -0.094, 0.096, -0.231, 0.271, 0.286, 0.210, -0.020, 0.213, 0.163, -0.009, -0.204, 0.239, -0.095, 0.355, 0.001, -0.046]

Row 21: [0.021, -0.278, 0.010, 0.241, 0.099, -0.130, -0.184, -0.060, -0.058, -0.305, -0.236, -0.212, -0.110, 0.111, 0.117, -0.179, 0.236, 0.033, 0.181, 0.136, -0.122, -0.251, -0.145, 0.217, -0.010, 0.264, 0.125, -0.177, 0.182, -0.121, 0.248, -0.059, 0.242, -0.088, 0.210, 0.003, -0.143, -0.247, 0.174, -0.245, 0.444, 0.096, 0.026, 0.216, 0.013, -0.376, -0.016, -0.342, 0.088, 0.048, 0.090, 0.067, -0.035, 0.241, -0.158, -0.128, -0.029, -0.033, 0.201, 0.175, -0.009, 0.049, -0.134, 0.208]

Row 22: [-0.080, -0.179, -0.006, 0.039, 0.102, -0.100, 0.169, -0.006, 0.224, -0.015, 0.112, 0.057, -0.549, -0.013, -0.057, 0.276, 0.194, 0.076, -0.060, 0.072, -0.160, 0.192, -0.227, 0.097, -0.064, 0.309, 0.040, -0.022, 0.160, -0.085, -0.113, 0.089, -0.336, -0.174, -0.254, -0.005, 0.035, -0.132, 0.094, 0.089, -0.197, -0.113, 0.270, -0.265, 0.023, -0.155, -0.191, -0.067, -0.238, 0.221, -0.004, -0.105, -0.355, -0.202, 0.094, -0.138, 0.278, -0.052, 0.269, -0.037, -0.303, 0.291, 0.202, -0.097]

Row 23: [0.135, -0.010, -0.246, 0.234, -0.451, -0.006, 0.379, -0.139, -0.226, 0.226, -0.056, 0.204, 0.060, -0.182, -0.028, -0.112, 0.158, 0.122, 0.253, 0.074, -0.077, 0.054, 0.023, 0.060, -0.095, 0.111, -0.134, 0.309, -0.299, 0.061, -0.030, -0.143, -0.131, -0.164, -0.115, -0.385, 0.046, -0.352, -0.042, 0.002, -0.085, 0.045, -0.101, -0.206, -0.096, -0.111, 0.292, -0.052, 0.277, -0.157, 0.278, 0.101, 0.225, 0.181, -0.025, 0.023, -0.128, 0.081, 0.230, 0.076, -0.051, 0.048, 0.262, 0.262]

Row 24: [-0.066, -0.275, -0.382, 0.253, 0.026, 0.049, 0.211, -0.036, -0.315, -0.197, -0.013, -0.135, -0.015, 0.173, -0.060, -0.321, 0.028, -0.130, -0.099, -0.269, -0.146, 0.306, 0.089, -0.137, -0.148, 0.027, 0.079, 0.008, 0.235, 0.051, 0.047, 0.108, -0.088, 0.371, 0.082, -0.211, -0.072, 0.385, 0.196, -0.222, -0.119, -0.096, 0.160, 0.108, 0.203, -0.021, 0.283, -0.055, 0.059, -0.566, -0.035, -0.050, 0.288, -0.217, -0.052, 0.123, 0.346, 0.049, 0.184, -0.257, -0.069, -0.066, -0.069, 0.311]

Row 25: [-0.091, 0.071, 0.202, -0.061, 0.056, 0.041, 0.230, 0.261, 0.116, -0.090, 0.104, 0.093, 0.053, 0.248, 0.473, 0.177, -0.213, -0.011, 0.019, 0.135, -0.188, 0.108, -0.139, -0.132, -0.009, 0.231, -0.078, -0.026, 0.255, 0.115, 0.197, -0.192, 0.065, -0.268, 0.074, 0.314, -0.027, -0.060, -0.114, 0.166, -0.282, -0.136, 0.001, 0.113, -0.346, -0.120, -0.086, 0.033, 0.208, -0.526, -0.233, -0.219, -0.152, 0.139, -0.128, 0.006, -0.206, 0.080, -0.187, 0.169, 0.065, 0.227, 0.240, 0.073]

Row 26: [-0.073, -0.001, -0.052, 0.072, 0.204, 0.048, -0.203, -0.006, 0.122, 0.218, -0.239, -0.463, -0.088, 0.185, -0.070, -0.146, 0.012, -0.012, 0.015, 0.073, -0.005, -0.382, -0.404, -0.504, 0.137, 0.002, -0.116, -0.136, -0.044, 0.115, -0.048, 0.101, 0.028, -0.311, -0.255, -0.068, -0.189, -0.001, -0.234, 0.177, -0.066, -0.038, -0.102, 0.150, -0.045, 0.379, 0.031, 0.078, -0.187, 0.079, -0.007, 0.060, -0.172, -0.208, -0.143, 0.174, -0.329, 0.364, 0.177, -0.072, -0.081, 0.300, 0.290, 0.088]

Row 27: [0.045, 0.230, -0.286, 0.154, 0.350, 0.144, 0.349, -0.256, -0.138, -0.111, -0.123, 0.011, 0.364, 0.272, -0.357, 0.536, 0.196, 0.025, -0.125, -0.081, 0.156, 0.122, -0.003, 0.024, -0.037, -0.187, 0.007, -0.131, 0.202, 0.089, -0.015, -0.029, 0.359, -0.012, 0.082, 0.103, 0.186, -0.006, -0.051, -0.031, -0.189, 0.165, -0.068, -0.018, 0.275, -0.116, 0.001, -0.042, 0.079, 0.096, 0.362, -0.146, -0.005, 0.177, -0.219, -0.053, 0.163, -0.050, 0.160, -0.011, 0.029, -0.173, 0.225, 0.221]

Row 28: [0.095, -0.183, 0.074, -0.222, 0.004, -0.109, -0.231, 0.444, 0.189, -0.172, 0.208, 0.135, -0.056, 0.189, -0.020, 0.131, 0.198, 0.238, 0.299, -0.086, -0.039, -0.266, 0.076, -0.001, 0.304, -0.002, -0.145, -0.104, -0.032, -0.241, 0.091, 0.341, 0.104, -0.106, -0.340, -0.024, 0.016, -0.050, -0.065, -0.108, 0.000, 0.130, 0.168, 0.029, -0.074, 0.300, 0.154, -0.003, 0.088, 0.003, -0.115, -0.171, 0.093, -0.108, 0.118, -0.098, 0.092, -0.008, -0.208, 0.150, -0.165, -0.406, 0.495, 0.236]

Row 29: [0.195, -0.198, 0.071, -0.044, 0.091, -0.266, -0.023, -0.012, -0.312, 0.062, 0.185, 0.108, 0.058, 0.046, 0.057, -0.250, 0.179, 0.217, -0.199, 0.221, 0.177, -0.084, 0.313, -0.170, 0.224, -0.359, 0.257, -0.030, 0.312, -0.081, -0.054, -0.075, -0.190, -0.312, -0.056, -0.173, -0.134, -0.242, 0.052, -0.088, -0.247, -0.189, -0.264, 0.098, 0.177, -0.163, 0.094, 0.072, -0.169, -0.121, 0.148, -0.393, -0.121, -0.111, 0.080, 0.123, -0.034, -0.212, 0.079, 0.130, 0.224, 0.032, -0.102, -0.023]

Row 30: [0.197, 0.078, -0.454, -0.024, -0.069, -0.074, -0.058, 0.128, -0.071, -0.286, -0.208, 0.097, 0.179, -0.274, 0.033, 0.094, -0.015, 0.070, -0.046, -0.053, -0.157, -0.276, 0.120, 0.163, 0.009, -0.115, 0.233, -0.085, -0.158, 0.460, -0.237, -0.276, -0.037, -0.153, -0.096, -0.040, -0.219, 0.101, -0.009, -0.123, -0.124, -0.068, 0.336, 0.318, -0.377, 0.025, 0.057, 0.053, -0.099, 0.128, -0.098, -0.078, -0.328, -0.005, 0.067, -0.297, 0.172, 0.277, -0.118, -0.068, 0.036, 0.089, -0.018, -0.033]

Row 31: [-0.157, -0.153, 0.116, -0.177, 0.004, 0.140, -0.288, -0.084, -0.019, -0.238, 0.375, -0.140, 0.325, -0.225, 0.028, 0.183, -0.159, 0.014, 0.302, 0.140, -0.276, -0.092, 0.075, -0.002, -0.226, 0.134, -0.123, -0.178, -0.061, 0.304, 0.201, -0.241, -0.270, -0.234, 0.015, 0.159, 0.034, -0.169, 0.118, 0.341, 0.117, -0.352, -0.047, 0.128, 0.236, 0.400, -0.303, -0.227, -0.238, 0.114, 0.005, -0.203, 0.239, -0.290, 0.122, -0.113, -0.166, 0.071, 0.102, 0.054, -0.137, -0.041, 0.299, 0.004]

Row 32: [-0.109, -0.103, 0.202, -0.080, 0.244, -0.042, 0.173, 0.250, -0.032, 0.196, 0.158, 0.227, -0.031, -0.031, -0.155, -0.229, 0.370, -0.291, 0.149, -0.241, -0.089, 0.027, 0.099, -0.043, -0.134, -0.152, 0.015, -0.265, -0.066, 0.131, 0.088, 0.004, -0.238, -0.066, 0.026, 0.388, -0.266, -0.270, -0.496, 0.013, 0.163, -0.104, -0.135, -0.019, 0.008, -0.037, 0.001, 0.026, 0.200, 0.270, -0.089, -0.082, 0.111, -0.096, -0.285, -0.186, 0.186, 0.375, -0.182, -0.094, -0.040, 0.146, -0.008, -0.023]

Row 33: [-0.039, 0.286, -0.166, 0.041, 0.010, -0.216, -0.225, 0.335, 0.106, -0.339, -0.295, 0.119, -0.082, 0.357, -0.006, -0.167, 0.162, -0.058, -0.181, 0.214, -0.039, -0.007, -0.118, 0.284, -0.209, -0.146, -0.039, 0.028, 0.106, 0.146, -0.265, -0.163, -0.364, 0.050, 0.141, -0.105, 0.135, 0.163, -0.030, -0.106, -0.226, 0.267, -0.188, -0.220, 0.126, -0.097, -0.019, 0.264, 0.162, -0.162, 0.220, -0.009, 0.468, 0.059, -0.118, -0.172, -0.191, -0.115, 0.397, -0.113, -0.089, -0.245, -0.234, -0.072]

Row 34: [-0.130, -0.013, -0.204, 0.297, -0.252, 0.189, 0.076, -0.018, -0.045, -0.197, -0.219, 0.340, -0.071, -0.347, -0.318, -0.025, -0.080, 0.068, -0.122, 0.041, -0.250, -0.123, -0.386, -0.052, 0.146, -0.097, 0.213, 0.166, -0.159, -0.417, 0.061, -0.074, -0.060, 0.045, -0.041, 0.232, 0.076, -0.032, -0.110, -0.217, 0.005, 0.314, -0.095, 0.017, 0.332, 0.050, -0.332, 0.083, 0.015, -0.347, -0.050, -0.433, -0.002, 0.015, -0.080, 0.136, 0.047, 0.039, -0.018, -0.084, 0.178, -0.110, -0.213, 0.097]

Row 35: [0.212, -0.346, -0.034, -0.071, -0.008, 0.072, 0.024, 0.171, 0.040, 0.041, -0.336, 0.083, 0.127, 0.032, -0.067, -0.014, 0.011, 0.010, 0.246, -0.068, -0.150, 0.107, -0.068, -0.080, 0.053, -0.079, -0.051, 0.125, 0.162, 0.182, 0.058, 0.073, -0.095, 0.149, -0.036, 0.138, 0.243, -0.133, 0.214, 0.290, 0.238, -0.139, -0.283, 0.143, 0.290, -0.121, 0.165, 0.390, -0.100, -0.064, -0.050, 0.060, -0.463, 0.046, 0.066, -0.190, -0.285, 0.073, -0.291, -0.021, -0.538, -0.044, 0.064, -0.197]

Row 36: [0.176, 0.274, -0.124, 0.121, 0.209, -0.461, 0.188, 0.016, 0.258, 0.308, -0.076, 0.212, 0.115, 0.014, 0.177, 0.111, -0.073, -0.068, 0.135, 0.075, 0.013, -0.042, 0.009, 0.030, -0.177, -0.071, 0.095, -0.059, 0.088, -0.208, 0.178, -0.079, 0.180, -0.024, -0.128, 0.182, 0.211, -0.273, 0.228, -0.023, 0.248, -0.081, 0.316, -0.021, 0.027, 0.306, 0.271, 0.084, -0.161, 0.014, -0.176, -0.190, 0.227, -0.200, 0.127, -0.010, -0.178, 0.058, 0.136, -0.260, -0.053, 0.194, -0.319, 0.216]

Row 37: [-0.005, -0.155, -0.235, 0.120, -0.276, -0.192, 0.034, 0.199, 0.027, 0.070, 0.109, -0.213, -0.170, -0.301, 0.086, 0.158, -0.058, -0.339, 0.294, 0.308, -0.040, 0.122, 0.193, -0.197, -0.357, 0.031, 0.058, -0.092, 0.224, -0.005, -0.043, 0.314, 0.287, -0.123, 0.095, -0.005, -0.153, 0.172, -0.106, 0.194, -0.180, 0.088, -0.209, -0.045, 0.063, 0.162, -0.075, 0.186, 0.140, 0.299, -0.199, -0.181, -0.152, 0.141, 0.023, 0.033, 0.012, 0.134, 0.184, 0.305, 0.016, -0.241, -0.207, 0.079]

Row 38: [0.006, 0.165, 0.208, 0.230, 0.009, 0.374, 0.072, 0.170, 0.137, 0.307, 0.297, -0.165, 0.030, 0.163, 0.230, -0.151, 0.369, 0.153, 0.146, -0.087, -0.168, -0.272, 0.008, 0.232, -0.073, 0.029, 0.052, -0.150, -0.136, 0.202, 0.066, 0.022, -0.023, 0.157, -0.035, 0.000, 0.133, -0.170, 0.233, 0.214, -0.266, 0.154, 0.276, 0.277, 0.224, 0.146, -0.191, 0.315, -0.023, -0.023, 0.163, 0.059, -0.169, -0.078, 0.101, 0.172, 0.135, 0.164, -0.038, 0.368, 0.095, 0.048, -0.237, -0.016]

Row 39: [-0.073, 0.217, -0.113, -0.083, -0.261, -0.257, -0.067, 0.103, -0.294, -0.405, -0.265, -0.041, -0.123, -0.012, -0.138, 0.054, 0.270, -0.151, 0.163, -0.112, 0.417, -0.002, 0.013, 0.078, -0.023, 0.131, 0.044, -0.296, -0.106, 0.041, 0.307, 0.203, 0.012, 0.063, -0.088, 0.116, 0.257, -0.092, 0.025, 0.290, -0.109, -0.089, -0.164, -0.020, -0.026, -0.170, -0.056, 0.061, 0.012, -0.165, 0.086, 0.069, 0.008, -0.021, 0.442, 0.294, 0.068, 0.041, -0.055, -0.276, 0.321, 0.236, 0.013, 0.020]

Row 40: [-0.082, 0.084, -0.192, -0.071, 0.068, -0.037, 0.041, 0.047, 0.112, -0.149, 0.426, -0.076, 0.343, 0.244, -0.012, 0.119, 0.035, 0.042, 0.268, 0.195, 0.153, 0.292, -0.135, -0.182, 0.141, 0.370, 0.073, -0.007, -0.247, 0.021, 0.193, 0.176, -0.158, 0.108, -0.241, -0.232, -0.218, -0.293, -0.346, -0.269, -0.005, -0.242, 0.076, 0.122, 0.011, 0.025, -0.220, 0.146, -0.247, 0.016, -0.085, 0.181, -0.264, 0.026, -0.108, -0.179, -0.287, 0.025, -0.054, -0.060, -0.016, -0.168, -0.357, -0.052]

Row 41: [-0.018, 0.112, -0.015, 0.275, -0.032, 0.126, -0.146, -0.195, 0.020, 0.097, 0.217, 0.052, -0.201, -0.128, 0.168, 0.016, -0.154, 0.096, 0.089, -0.110, 0.264, 0.167, 0.072, -0.230, 0.158, -0.061, 0.339, -0.549, 0.086, -0.053, 0.102, -0.164, -0.415, -0.114, -0.159, 0.195, 0.092, 0.095, -0.112, 0.058, 0.129, 0.166, 0.237, 0.263, -0.050, -0.087, 0.095, 0.029, 0.190, 0.037, 0.012, 0.082, 0.015, 0.348, 0.137, 0.116, -0.206, 0.127, 0.187, -0.056, -0.331, -0.276, 0.179, -0.163]

Row 42: [0.216, -0.427, -0.047, -0.259, -0.337, -0.043, 0.188, 0.031, 0.130, 0.163, 0.005, -0.422, 0.137, 0.048, 0.039, 0.193, 0.051, -0.040, 0.135, 0.062, 0.052, -0.252, -0.089, -0.163, 0.009, -0.244, -0.017, -0.048, 0.134, 0.109, 0.293, -0.042, -0.372, -0.076, -0.112, 0.296, 0.110, -0.123, -0.027, -0.020, -0.056, 0.101, 0.135, 0.056, -0.385, 0.247, -0.314, 0.042, -0.068, 0.071, 0.047, 0.188, 0.086, 0.106, -0.316, 0.109, 0.219, -0.441, -0.107, -0.138, -0.148, 0.079, -0.132, 0.016]

Row 43: [0.311, -0.347, 0.021, -0.088, 0.287, -0.134, -0.015, -0.162, 0.157, 0.138, 0.015, -0.089, -0.112, -0.209, 0.463, 0.249, 0.051, 0.159, 0.021, -0.138, 0.291, -0.099, -0.066, -0.232, 0.113, 0.285, -0.199, -0.170, -0.435, 0.410, -0.083, 0.314, -0.314, -0.075, -0.063, 0.318, 0.039, 0.147, 0.105, -0.038, 0.016, 0.014, -0.019, -0.139, 0.141, -0.040, -0.167, 0.098, -0.200, -0.016, -0.200, -0.132, 0.166, 0.056, -0.087, -0.241, -0.182, 0.197, -0.189, 3.319?]

Wait, row 43: "0.311 -0.347 0.021 -0.088 0.287 -0.134 -0.015 -0.162 0.157 0.138 0.015 -0.089 -0.112 -0.209 0.463 0.249 0.051 0.159 0.021 -0.138 0.291 -0.099 -0.066 -0.232 0.113 0.285 -0.199 -0.170 -0.435 0.410 -0.083 0.314 -0.314 -0.075 -0.063 0.318 0.039 0.147 0.105 -0.038 0.016 0.014 -0.019 -0.139 0.141 -0.040 -0.167 0.098 -0.200 -0.016 -0.200 -0.132 0.166 0.056 -0.087 -0.241 -0.182 0.197 -0.189 0.319 0.149 0.054 -0.004 0.234" — let me recount. The original: "W2 row 43  0.311 -0.347 0.021 -0.088 0.287 -0.134 -0.015 -0.162 0.157 0.138 0.015 -0.089 -0.112 -0.209 0.463 0.249 0.051 0.159 0.021 -0.138 0.291 -0.099 -0.066 -0.232 0.113 0.285 -0.199 -0.170 -0.435 0.410 -0.083 0.314 -0.314 -0.075 -0.063 0.318 0.039 0.147 0.105 -0.038 0.016 0.014 -0.019 -0.139 0.141 -0.040 -0.167 0.098 -0.200 -0.016 -0.200 -0.132 0.166 0.056 -0.087 -0.241 -0.182 0.197 -0.189 0.319 0.149 0.054 -0.004 0.234". Count: 0.311(1) -0.347(2) 0.021(3) -0.088(4) 0.287(5) -0.134(6) -0.015(7) -0.162(8) 0.157(9) 0.138(10) 0.015(11) -0.089(12) -0.112(13) -0.209(14) 0.463(15) 0.249(16) 0.051(17) 0.159(18) 0.021(19) -0.138(20) 0.291(21) -0.099(22) -0.066(23) -0.232(24) 0.113(25) 0.285(26) -0.199(27) -0.170(28) -0.435(29) 0.410(30) -0.083(31) 0.314(32) -0.314(33) -0.075(34) -0.063(35) 0.318(36) 0.039(37) 0.147(38) 0.105(39) -0.038(40) 0.016(41) 0.014(42) -0.019(43) -0.139(44) 0.141(45) -0.040(46) -0.167(47) 0.098(48) -0.200(49) -0.016(50) -0.200(51) -0.132(52) 0.166(53) 0.056(54) -0.087(55) -0.241(56) -0.182(57) 0.197(58) -0.189(59) 0.319(60) 0.149(61) 0.054(62) -0.004(63) 0.234(64). Good, 64 entries.

This is going to be extremely laborious but let's push through, at least for a subset of columns j that matter most. Actually we need all 64 z2_j because f sums over all j with weights u_j. Hmm.

Alternative smarter approach: compute f directly via a different decomposition: f = Σ_j u_j tanh(z2_j). We need z2_j for all j anyway.

OK let's do it. For each column j from 0 to 63, compute Σ_i W2[i][j] * h1_i. I'll go row by row instead (row-wise accumulation): for each row i, add W2[i][j]*h1_i to accumulator A[j]. That's the same work but easier to track: process 64 rows, each contributing 64 products. Total 4096 multiplications... by hand. That's a lot but let's try to be efficient: multiply h1_i (one number) by each of 64 entries — we can do this with moderate precision (3 decimals). Let's set accumulators A[0..63], initialize with b2_j.

b2: [0.000, 0.000, 0.012, 0.000, 0.010, 0.003, -0.001, 0.004, 0.017, 0.010, 0.008, -0.016, 0.044, -0.024, 0.005, 0.010, -0.020, 0.013, 0.008, 0.003, 0.011, -0.018, -0.037, -0.011, -0.023, 0.007, -0.012, -0.017, -0.005, 0.041, -0.004, 0.006, -0.013, -0.001, -0.019, 0.007, 0.001, -0.008, -0.001, 0.009, 0.015, -0.013, 0.008, 0.014, 0.002, -0.001, -0.017, 0.008, -0.021, 0.001, -0.015, 0.018, -0.015, -0.009, -0.013, 0.016, -0.009, 0.001, -0.012, 0.009, 0.011, 0.011, 0.006, -0.032]

Let me index b2 as j=0..63: 
j0: 0.000
j1: 0.000
j2: 0.012
j3: 0.000
j4: 0.010
j5: 0.003
j6: -0.001
j7: 0.004
j8: 0.017
j9: 0.010
j10: 0.008
j11: -0.016
j12: 0.044
j13: -0.024
j14: 0.005
j15: 0.010
j16: -0.020
j17: 0.013
j18: 0.008
j19: 0.003
j20: 0.011
j21: -0.018
j22: -0.037
j23: -0.011
j24: -0.023
j25: 0.007
j26: -0.012
j27: -0.017
j28: -0.005
j29: 0.041
j30: -0.004
j31: 0.006
j32: -0.013
j33: -0.001
j34: -0.019
j35: 0.007
j36: 0.001
j37: -0.008
j38: -0.001
j39: 0.009
j40: 0.015
j41: -0.013
j42: 0.008
j43: 0.014
j44: 0.002
j45: -0.001
j46: -0.017
j47: 0.008
j48: -0.021
j49: 0.001
j50: -0.015
j51: 0.018
j52: -0.015
j53: -0.009
j54: -0.013
j55: 0.016
j56: -0.009
j57: 0.001
j58: -0.012
j59: 0.009
j60: 0.011
j61: 0.011
j62: 0.006
j63: -0.032

Now process rows. I'll accumulate. To reduce error, I'll compute each row's contribution vector (h1_i × row) and add. Let me do this carefully row by row. I'll keep A[j] to 3 decimals.

Row 0 (h1_0 = -0.333): contributions = -0.333 × each entry:
j0: 0.260 → -0.0866
j1: 0.078 → -0.0260
j2: -0.067 → 0.0223
j3: 0.235 → -0.0783
j4: 0.060 → -0.0200
j5: 0.442 → -0.1472
j6: -0.420 → 0.1399
j7: -0.144 → 0.0480
j8: 0.209 → -0.0696
j9: 0.176 → -0.0586
j10: -0.017 → 0.0057
j11: 0.002 → -0.0007
j12: 0.005 → -0.0017
j13: 0.027 → -0.0090
j14: -0.261 → 0.0869
j15: 0.097 → -0.0323
j16: 0.161 → -0.0536
j17: -0.043 → 0.0143
j18: -0.091 → 0.0303
j19: 0.387 → -0.1289
j20: 0.042 → -0.0140
j21: -0.036 → 0.0120
j22: 0.235 → -0.0783
j23: -0.028 → 0.0093
j24: -0.147 → 0.0489
j25: -0.062 → 0.0206
j26: -0.086 → 0.0286
j27: 0.005 → -0.0017
j28: -0.018 → 0.0060
j29: 0.117 → -0.0390
j30: 0.404 → -0.1345
j31: 0.306 → -0.1019
j32: -0.300 → 0.0999
j33: 0.109 → -0.0363
j34: 0.213 → -0.0709
j35: 0.181 → -0.0603
j36: -0.139 → 0.0463
j37: -0.185 → 0.0616
j38: 0.055 → -0.0183
j39: -0.114 → 0.0380
j40: 0.006 → -0.0020
j41: -0.146 → 0.0486
j42: 0.110 → -0.0366
j43: -0.147 → 0.0489
j44: -0.397 → 0.1322
j45: -0.117 → 0.0390
j46: -0.064 → 0.0213
j47: 0.149 → -0.0496
j48: 0.076 → -0.0253
j49: 0.051 → -0.0170
j50: -0.393 → 0.1309
j51: -0.093 → 0.0309
j52: -0.129 → 0.0430
j53: -0.295 → 0.0982
j54: 0.083 → -0.0276
j55: 0.003 → -0.0010
j56: -0.205 → 0.0683
j57: -0.027 → 0.0090
j58: -0.055 → 0.0183
j59: 0.119 → -0.0396
j60: -0.009 → 0.0030
j61: 0.039 → -0.0130
j62: 0.262 → -0.0872
j63: 0.160 → -0.0533

A after row0 (A = b2 + row0 contributions):
j0: -0.087
j1: -0.026
j2: 0.034
j3: -0.078
j4: -0.010
j5: -0.144
j6: 0.139
j7: 0.052
j8: -0.053
j9: -0.049
j10: 0.014
j11: -0.017
j12: 0.042
j13: -0.033
j14: 0.092
j15: -0.022
j16: -0.074
j17: 0.027
j18: 0.038
j19: -0.126
j20: -0.003
j21: -0.006
j22: -0.115
j23: -0.002
j24: 0.026
j25: 0.028
j26: 0.017
j27: -0.019
j28: 0.001
j29: 0.002
j30: -0.139
j31: -0.096
j32: 0.087
j33: -0.037
j34: -0.090
j35: -0.053
j36: 0.047
j37: 0.054
j38: -0.019
j39: 0.047
j40: 0.013
j41: 0.036
j42: -0.029
j43: 0.063
j44: 0.134
j45: 0.038
j46: 0.004
j47: -0.042
j48: -0.046
j49: -0.016
j50: 0.116
j51: 0.049
j52: 0.028
j53: 0.089
j54: -0.015
j55: 0.015
j56: 0.059
j57: 0.010
j58: 0.006
j59: -0.031
j60: 0.014
j61: -0.002
j62: -0.081
j63: -0.085

Row 1 (h1_1 = 0.074): contributions = 0.074 × entries:
j0: -0.229 → -0.0169
j1: -0.013 → -0.0010
j2: -0.231 → -0.0171
j3: -0.120 → -0.0089
j4: 0.168 → 0.0124
j5: -0.042 → -0.0031
j6: -0.219 → -0.0162
j7: 0.008 → 0.0006
j8: 0.090 → 0.0067
j9: 0.299 → 0.0221
j10: -0.017 → -0.0013
j11: 0.316 → 0.0234
j12: 0.106 → 0.0078
j13: 0.049 → 0.0036
j14: -0.191 → -0.0141
j15: -0.255 → -0.0189
j16: -0.109 → -0.0081
j17: -0.077 → -0.0057
j18: -0.029 → -0.0021
j19: -0.259 → -0.0192
j20: -0.118 → -0.0087
j21: -0.140 → -0.0104
j22: -0.002 → -0.0001
j23: -0.021 → -0.0016
j24: -0.046 → -0.0034
j25: 0.118 → 0.0087
j26: 0.315 → 0.0233
j27: -0.039 → -0.0029
j28: 0.160 → 0.0118
j29: 0.008 → 0.0006
j30: 0.259 → 0.0192
j31: -0.315 → -0.0233
j32: 0.041 → 0.0030
j33: 0.064 → 0.0047
j34: -0.053 → -0.0039
j35: -0.375 → -0.0278
j36: 0.179 → 0.0132
j37: 0.215 → 0.0159
j38: 0.041 → 0.0030
j39: 0.234 → 0.0173
j40: -0.219 → -0.0162
j41: 0.173 → 0.0128
j42: -0.217 → -0.0161
j43: -0.345 → -0.0255
j44: -0.150 → -0.0111
j45: -0.319 → -0.0236
j46: -0.167 → -0.0124
j47: -0.092 → -0.0068
j48: -0.222 → -0.0164
j49: 0.022 → 0.0016
j50: 0.005 → 0.0004
j51: 0.057 → 0.0042
j52: -0.006 → -0.0004
j53: 0.215 → 0.0159
j54: 0.061 → 0.0045
j55: 0.006 → 0.0004
j56: 0.090 → 0.0067
j57: -0.023 → -0.0017
j58: -0.099 → -0.0073
j59: -0.055 → -0.0041
j60: -0.022 → -0.0016
j61: -0.169 → -0.0125
j62: -0.161 → -0.0119
j63: 0.573 → 0.0424

A after row1:
j0: -0.104
j1: -0.027
j2: 0.017
j3: -0.087
j4: 0.002
j5: -0.147
j6: 0.123
j7: 0.053
j8: -0.046
j9: -0.027
j10: 0.012
j11: 0.006
j12: 0.050
j13: -0.029
j14: 0.078
j15: -0.041
j16: -0.082
j17: 0.022
j18: 0.036
j19: -0.145
j20: -0.012
j21: -0.016
j22: -0.116
j23: -0.004
j24: 0.022
j25: 0.037
j26: 0.040
j27: -0.022
j28: 0.013
j29: 0.003
j30: -0.120
j31: -0.119
j32: 0.090
j33: -0.033
j34: -0.094
j35: -0.081
j36: 0.060
j37: 0.070
j38: -0.016
j39: 0.064
j40: -0.003
j41: 0.048
j42: -0.045
j43: 0.037
j44: 0.123
j45: 0.015
j46: -0.008
j47: -0.049
j48: -0.063
j49: -0.014
j50: 0.116
j51: 0.053
j52: 0.027
j53: 0.105
j54: -0.011
j55: 0.016
j56: 0.066
j57: 0.008
j58: -0.001
j59: -0.035
j60: 0.013
j61: -0.014
j62: -0.093
j63: -0.043

Row 2 (h1_2 = 0.419): contributions 0.419 × entries:
j0: 0.045 → 0.0189
j1: 0.198 → 0.0830
j2: 0.075 → 0.0314
j3: 0.264 → 0.1106
j4: 0.103 → 0.0432
j5: 0.010 → 0.0042
j6: 0.116 → 0.0486
j7: 0.021 → 0.0088
j8: -0.165 → -0.0691
j9: 0.040 → 0.0168
j10: -0.304 → -0.1274
j11: -0.045 → -0.0189
j12: 0.113 → 0.0473
j13: -0.113 → -0.0473
j14: 0.508 → 0.2129
j15: 0.003 → 0.0013
j16: 0.042 → 0.0176
j17: -0.127 → -0.0532
j18: 0.163 → 0.0683
j19: 0.241 → 0.1010
j20: -0.122 → -0.0511
j21: -0.189 → -0.0792
j22: 0.225 → 0.0943
j23: 0.071 → 0.0297
j24: -0.048 → -0.0201
j25: -0.012 → -0.0050
j26: 0.190 → 0.0796
j27: -0.199 → -0.0834
j28: 0.064 → 0.0268
j29: -0.088 → -0.0369
j30: -0.204 → -0.0855
j31: -0.109 → -0.0457
j32: 0.026 → 0.0109
j33: 0.292 → 0.1223
j34: -0.131 → -0.0549
j35: -0.122 → -0.0511
j36: -0.141 → -0.0591
j37: -0.060 → -0.0251
j38: -0.206 → -0.0863
j39: -0.167 → -0.0700
j40: 0.083 → 0.0348
j41: -0.045 → -0.0189
j42: -0.113 → -0.0473
j43: -0.351 → -0.1471
j44: 0.234 → 0.0980
j45: -0.011 → -0.0046
j46: -0.262 → -0.1098
j47: 0.125 → 0.0524
j48: -0.319 → -0.1337
j49: -0.132 → -0.0553
j50: -0.191 → -0.0800
j51: 0.224 → 0.0939
j52: -0.012 → -0.0050
j53: 0.056 → 0.0235
j54: -0.058 → -0.0243
j55: 0.131 → 0.0549
j56: 0.216 → 0.0905
j57: -0.191 → -0.0800
j58: -0.117 → -0.0490
j59: -0.200 → -0.0838
j60: -0.025 → -0.0105
j61: -0.139 → -0.0582
j62: 0.469 → 0.1965
j63: -0.024 → -0.0101

A after row2:
j0: -0.085
j1: 0.056
j2: 0.048
j3: 0.024
j4: 0.045
j5: -0.143
j6: 0.171
j7: 0.062
j8: -0.115
j9: -0.010
j10: -0.116
j11: -0.013
j12: 0.097
j13: -0.077
j14: 0.290
j15: -0.040
j16: -0.064
j17: -0.031
j18: 0.104
j19: -0.044
j20: -0.063
j21: -0.095
j22: -0.022
j23: 0.026
j24: 0.002
j25: 0.032
j26: 0.120
j27: -0.105
j28: 0.040
j29: -0.034
j30: -0.205
j31: -0.164
j32: 0.101
j33: 0.089
j34: -0.149
j35: -0.132
j36: 0.001
j37: 0.045
j38: -0.102
j39: -0.006
j40: 0.032
j41: 0.029
j42: -0.092
j43: -0.110
j44: 0.221
j45: 0.010
j46: -0.117
j47: 0.003
j48: -0.197
j49: -0.070
j50: 0.036
j51: 0.147
j52: 0.022
j53: 0.128
j54: -0.035
j55: 0.071
j56: 0.156
j57: -0.072
j58: -0.050
j59: -0.119
j60: 0.002
j61: -0.072
j62: 0.104
j63: -0.053

Row 3 (h1_3 = -0.339): contributions = -0.339 × entries (i.e., 0.339 × entry with flipped sign):
j0: -0.276 → 0.0936
j1: -0.125 → 0.0424
j2: -0.104 → 0.0353
j3: -0.129 → 0.0437
j4: -0.184 → 0.0626
j5: 0.097 → -0.0329
j6: -0.143 → 0.0485
j7: -0.140 → 0.0475
j8: -0.403 → 0.1362
j9: 0.120 → -0.0407
j10: -0.182 → 0.0617
j11: 0.324 → -0.1098
j12: 0.040 → -0.0136
j13: 0.343 → -0.1163
j14: 0.293 → -0.0993
j15: 0.293 → -0.0993
j16: 0.096 → -0.0325
j17: -0.265 → 0.0898
j18: 0.009 → -0.0031
j19: 0.125 → -0.0424
j20: -0.069 → 0.0234
j21: 0.136 → -0.0461
j22: -0.190 → 0.0644
j23: 0.137 → -0.0464
j24: 0.404 → -0.1370
j25: -0.318 → 0.1080
j26: 0.054 → -0.0183
j27: 0.014 → -0.0047
j28: -0.010 → 0.0034
j29: -0.164 → 0.0556
j30: -0.028 → 0.0095
j31: -0.026 → 0.0088
j32: -0.112 → 0.0380
j33: 0.221 → -0.0749
j34: -0.002 → 0.0007
j35: -0.169 → 0.0573
j36: -0.210 → 0.0712
j37: 0.030 → -0.0102
j38: 0.416 → -0.1410
j39: 0.281 → -0.0953
j40: 0.048 → -0.0163
j41: 0.049 → -0.0166
j42: 0.071 → -0.0241
j43: -0.145 → 0.0492
j44: 0.050 → -0.0170
j45: 0.009 → -0.0031
j46: 0.060 → -0.0203
j47: -0.038 → 0.0129
j48: 0.217 → -0.0736
j49: 0.080 → -0.0271
j50: -0.059 → 0.0200
j51: 0.022 → -0.0075
j52: -0.050 → 0.0170
j53: 0.015 → -0.0051
j54: -0.211 → 0.0715
j55: -0.082 → 0.0278
j56: 0.072 → -0.0244
j57: 0.203 → -0.0688
j58: 0.279 → -0.0946
j59: -0.215 → 0.0729
j60: 0.397 → -0.1346
j61: -0.138 → 0.0469
j62: -0.097 → 0.0329
j63: 0.078 → -0.0264

A after row3:
j0: 0.009
j1: 0.098
j2: 0.083
j3: 0.068
j4: 0.107
j5: -0.176
j6: 0.219
j7: 0.109
j8: 0.021
j9: -0.051
j10: -0.054
j11: -0.123
j12: 0.083
j13: -0.193
j14: 0.191
j15: -0.139
j16: -0.097
j17: 0.059
j18: 0.101
j19: -0.086
j20: -0.040
j21: -0.141
j22: 0.043
j23: -0.020
j24: -0.135
j25: 0.140
j26: 0.101
j27: -0.110
j28: 0.043
j29: 0.021
j30: -0.196
j31: -0.156
j32: 0.139
j33: 0.014
j34: -0.148
j35: -0.074
j36: 0.072
j37: 0.034
j38: -0.243
j39: -0.101
j40: 0.016
j41: 0.013
j42: -0.116
j43: -0.061
j44: 0.204
j45: 0.007
j46: -0.138
j47: 0.016
j48: -0.270
j49: -0.097
j50: 0.056
j51: 0.140
j52: 0.039
j53: 0.123
j54: 0.037
j55: 0.099
j56: 0.132
j57: -0.141
j58: -0.144
j59: -0.046
j60: -0.133
j61: -0.025
j62: 0.137
j63: -0.079

Row 4 (h1_4 = 0.094): contributions 0.094 × entries:
j0: 0.036 → 0.0034
j1: 0.147 → 0.0138
j2: -0.332 → -0.0312
j3: -0.183 → -0.0172
j4: -0.025 → -0.0024
j5: -0.035 → -0.0033
j6: -0.060 → -0.0056
j7: -0.199 → -0.0187
j8: -0.061 → -0.0057
j9: 0.187 → 0.0176
j10: -0.162 → -0.0152
j11: 0.057 → 0.0054
j12: -0.234 → -0.0220
j13: 0.030 → 0.0028
j14: 0.045 → 0.0042
j15: 0.119 → 0.0112
j16: 0.308 → 0.0290
j17: -0.049 → -0.0046
j18: -0.132 → -0.0124
j19: -0.026 → -0.0024
j20: -0.207 → -0.0195
j21: -0.032 → -0.0030
j22: -0.242 → -0.0227
j23: -0.048 → -0.0045
j24: 0.236 → 0.0222
j25: 0.301 → 0.0283
j26: 0.182 → 0.0171
j27: 0.310 → 0.0291
j28: 0.135 → 0.0127
j29: 0.170 → 0.0160
j30: -0.026 → -0.0024
j31: -0.231 → -0.0217
j32: 0.252 → 0.0237
j33: 0.261 → 0.0245
j34: 0.197 → 0.0185
j35: 0.102 → 0.0096
j36: -0.405 → -0.0381
j37: -0.096 → -0.0090
j38: -0.057 → -0.0054
j39: 0.031 → 0.0029
j40: -0.129 → -0.0121
j41: -0.148 → -0.0139
j42: -0.039 → -0.0037
j43: 0.075 → 0.0071
j44: 0.088 → 0.0083
j45: -0.197 → -0.0185
j46: 0.173 → 0.0163
j47: 0.049 → 0.0046
j48: 0.072 → 0.0068
j49: 0.058 → 0.0055
j50: 0.183 → 0.0172
j51: -0.219 → -0.0206
j52: 0.479 → 0.0450
j53: 0.084 → 0.0079
j54: 0.271 → 0.0255
j55: 0.398 → 0.0374
j56: 0.119 → 0.0112
j57: -0.176 → -0.0165
j58: -0.087 → -0.0082
j59: -0.144 → -0.0135
j60: -0.122 → -0.0115
j61: -0.398 → -0.0374
j62: -0.115 → -0.0108
j63: -0.160 → -0.0150

A after row4:
j0: 0.012
j1: 0.112
j2: 0.052
j3: 0.051
j4: 0.105
j5: -0.179
j6: 0.214
j7: 0.090
j8: 0.015
j9: -0.033
j10: -0.069
j11: -0.118
j12: 0.061
j13: -0.190
j14: 0.195
j15: -0.128
j16: -0.068
j17: 0.054
j18: 0.088
j19: -0.088
j20: -0.059
j21: -0.144
j22: 0.020
j23: -0.025
j24: -0.113
j25: 0.168
j26: 0.118
j27: -0.081
j28: 0.056
j29: 0.037
j30: -0.198
j31: -0.178
j32: 0.163
j33: 0.038
j34: -0.130
j35: -0.065
j36: 0.034
j37: 0.025
j38: -0.248
j39: -0.098
j40: 0.004
j41: -0.001
j42: -0.119
j43: -0.054
j44: 0.212
j45: -0.012
j46: -0.122
j47: 0.020
j48: -0.263
j49: -0.091
j50: 0.073
j51: 0.119
j52: 0.084
j53: 0.131
j54: 0.062
j55: 0.136
j56: 0.143
j57: -0.158
j58: -0.152
j59: -0.060
j60: -0.144
j61: -0.062
j62: 0.126
j63: -0.094

Row 5 (h1_5 = 0.114): contributions 0.114 × entries:
j0: -0.029 → -0.0033
j1: -0.024 → -0.0027
j2: -0.545 → -0.0621
j3: -0.027 → -0.0031
j4: -0.041 → -0.0047
j5: 0.085 → 0.0097
j6: 0.202 → 0.0230
j7: 0.087 → 0.0099
j8: 0.019 → 0.0022
j9: -0.007 → -0.0008
j10: 0.201 → 0.0229
j11: -0.018 → -0.0021
j12: -0.028 → -0.0032
j13: 0.196 → 0.0223
j14: 0.096 → 0.0109
j15: -0.098 → -0.0112
j16: 0.249 → 0.0284
j17: -0.192 → -0.0219
j18: -0.106 → -0.0121
j19: 0.188 → 0.0214
j20: 0.129 → 0.0147
j21: 0.100 → 0.0114
j22: 0.204 → 0.0233
j23: 0.066 → 0.0075
j24: 0.030 → 0.0034
j25: -0.064 → -0.0073
j26: -0.190 → -0.0217
j27: 0.145 → 0.0165
j28: -0.089 → -0.0101
j29: -0.214 → -0.0244
j30: -0.123 → -0.0140
j31: -0.440 → -0.0502
j32: 0.071 → 0.0081
j33: -0.116 → -0.0132
j34: 0.059 → 0.0067
j35: 0.213 → 0.0243
j36: -0.211 → -0.0241
j37: 0.189 → 0.0216
j38: 0.080 → 0.0091
j39: 0.055 → 0.0063
j40: 0.129 → 0.0147
j41: 0.677 → 0.0772
j42: -0.155 → -0.0177
j43: -0.047 → -0.0054
j44: 0.206 → 0.0235
j45: -0.255 → -0.0291
j46: 0.041 → 0.0047
j47: -0.329 → -0.0375
j48: -0.076 → -0.0087
j49: -0.146 → -0.0166
j50: 0.034 → 0.0039
j51: 0.196 → 0.0223
j52: -0.088 → -0.0100
j53: -0.331 → -0.0377
j54: 0.285 → 0.0325
j55: 0.090 → 0.0103
j56: -0.093 → -0.0106
j57: -0.012 → -0.0014
j58: -0.115 → -0.0131
j59: -0.174 → -0.0198
j60: -0.006 → -0.0007
j61: -0.033 → -0.0038
j62: -0.043 → -0.0049
j63: 0.032 → 0.0036

A after row5:
j0: 0.009
j1: 0.109
j2: -0.010
j3: 0.048
j4: 0.100
j5: -0.169
j6: 0.237
j7: 0.100
j8: 0.017
j9: -0.034
j10: -0.046
j11: -0.120
j12: 0.058
j13: -0.168
j14: 0.206
j15: -0.139
j16: -0.039
j17: 0.032
j18: 0.076
j19: -0.067
j20: -0.044
j21: -0.133
j22: 0.043
j23: -0.017
j24: -0.110
j25: 0.161
j26: 0.096
j27: -0.064
j28: 0.046
j29: 0.013
j30: -0.212
j31: -0.228
j32: 0.171
j33: 0.025
j34: -0.123
j35: -0.041
j36: 0.010
j37: 0.047
j38: -0.239
j39: -0.092
j40: 0.019
j41: 0.076
j42: -0.136
j43: -0.059
j44: 0.236
j45: -0.041
j46: -0.117
j47: -0.017
j48: -0.272
j49: -0.107
j50: 0.077
j51: 0.141
j52: 0.074
j53: 0.093
j54: 0.094
j55: 0.147
j56: 0.132
j57: -0.159
j58: -0.165
j59: -0.080
j60: -0.145
j61: -0.066
j62: 0.121
j63: -0.090

Row 6 (h1_6 = -0.076): contributions = -0.076 × entries:
j0: 0.077 → -0.0059
j1: -0.074 → 0.0056
j2: 0.112 → -0.0085
j3: -0.002 → 0.0002
j4: 0.231 → -0.0176
j5: 0.202 → -0.0154
j6: 0.084 → -0.0064
j7: -0.006 → 0.0005
j8: 0.359 → -0.0273
j9: -0.294 → 0.0223
j10: 0.180 → -0.0137
j11: 0.157 → -0.0119
j12: 0.043 → -0.0033
j13: 0.120 → -0.0091
j14: 0.027 → -0.0021
j15: 0.246 → -0.0187
j16: -0.140 → 0.0106
j17: -0.256 → 0.0195
j18: 0.312 → -0.0237
j19: -0.103 → 0.0078
j20: -0.068 → 0.0052
j21: -0.284 → 0.0216
j22: 0.152 → -0.0116
j23: -0.264 → 0.0201
j24: -0.019 → 0.0014
j25: 0.086 → -0.0065
j26: 0.249 → -0.0189
j27: 0.238 → -0.0181
j28: -0.231 → 0.0176
j29: -0.015 → 0.0011
j30: -0.042 → 0.0032
j31: 0.034 → -0.0026
j32: -0.110 → 0.0084
j33: -0.179 → 0.0136
j34: 0.172 → -0.0131
j35: -0.194 → 0.0147
j36: 0.004 → -0.0003
j37: 0.025 → -0.0019
j38: 0.290 → -0.0220
j39: -0.188 → 0.0143
j40: 0.112 → -0.0085
j41: 0.158 → -0.0120
j42: -0.365 → 0.0277
j43: 0.048 → -0.0036
j44: -0.086 → 0.0065
j45: -0.198 → 0.0150
j46: 0.176 → -0.0134
j47: 0.273 → -0.0207
j48: 0.032 → -0.0024
j49: 0.043 → -0.0033
j50: 0.064 → -0.0049
j51: -0.019 → 0.0014
j52: 0.053 → -0.0040
j53: 0.057 → -0.0043
j54: 0.023 → -0.0017
j55: 0.323 → -0.0245
j56: 0.296 → -0.0225
j57: 0.078 → -0.0059
j58: 0.266 → -0.0202
j59: -0.265 → 0.0201
j60: 0.113 → -0.0086
j61: 0.126 → -0.0096
j62: 0.019 → -0.0014
j63: -0.167 → 0.0127

A after row6:
j0: 0.003
j1: 0.115
j2: -0.019
j3: 0.048
j4: 0.083
j5: -0.184
j6: 0.231
j7: 0.100
j8: -0.011
j9: -0.011
j10: -0.059
j11: -0.132
j12: 0.055
j13: -0.177
j14: 0.204
j15: -0.158
j16: -0.029
j17: 0.052
j18: 0.052
j19: -0.059
j20: -0.039
j21: -0.111
j22: 0.032
j23: 0.003
j24: -0.108
j25: 0.154
j26: 0.077
j27: -0.082
j28: 0.063
j29: 0.014
j30: -0.209
j31: -0.230
j32: 0.179
j33: 0.039
j34: -0.136
j35: -0.027
j36: 0.010
j37: 0.045
j38: -0.261
j39: -0.078
j40: 0.010
j41: 0.064
j42: -0.109
j43: -0.063
j44: 0.242
j45: -0.026
j46: -0.130
j47: -0.038
j48: -0.274
j49: -0.111
j50: 0.072
j51: 0.143
j52: 0.070
j53: 0.089
j54: 0.093
j55: 0.122
j56: 0.110
j57: -0.165
j58: -0.185
j59: -0.060
j60: -0.153
j61: -0.075
j62: 0.120
j63: -0.077

Row 7 (h1_7 = -0.275): contributions = -0.275 × entries:
j0: -0.176 → 0.0484
j1: -0.282 → 0.0776
j2: 0.248 → -0.0682
j3: -0.071 → 0.0195
j4: -0.409 → 0.1125
j5: 0.161 → -0.0443
j6: -0.185 → 0.0509
j7: -0.145 → 0.0399
j8: 0.269 → -0.0740
j9: -0.020 → 0.0055
j10: -0.165 → 0.0454
j11: 0.285 → -0.0784
j12: -0.044 → 0.0121
j13: 0.229 → -0.0630
j14: 0.031 → -0.0085
j15: 0.124 → -0.0341
j16: 0.260 → -0.0715
j17: -0.124 → 0.0341
j18: -0.141 → 0.0388
j19: 0.342 → -0.0941
j20: 0.100 → -0.0275
j21: 0.135 → -0.0371
j22: 0.122 → -0.0336
j23: -0.281 → 0.0773
j24: -0.140 → 0.0385
j25: -0.025 → 0.0069
j26: 0.188 → -0.0517
j27: -0.148 → 0.0407
j28: -0.161 → 0.0443
j29: 0.147 → -0.0404
j30: -0.052 → 0.0143
j31: -0.098 → 0.0270
j32: 0.224 → -0.0616
j33: -0.172 → 0.0473
j34: 0.137 → -0.0377
j35: -0.053 → 0.0146
j36: 0.171 → -0.0470
j37: 0.107 → -0.0294
j38: -0.320 → 0.0880
j39: -0.064 → 0.0176
j40: 0.213 → -0.0586
j41: -0.131 → 0.0360
j42: 0.281 → -0.0773
j43: -0.067 → 0.0184
j44: 0.118 → -0.0325
j45: 0.095 → -0.0261
j46: 0.150 → -0.0413
j47: 0.060 → -0.0165
j48: -0.347 → 0.0954
j49: -0.181 → 0.0498
j50: 0.279 → -0.0767
j51: 0.022 → -0.0061
j52: 0.059 → -0.0162
j53: 0.024 → -0.0066
j54: 0.037 → -0.0102
j55: -0.025 → 0.0069
j56: 0.148 → -0.0407
j57: 0.126 → -0.0347
j58: -0.156 → 0.0429
j59: 0.152 → -0.0418
j60: -0.068 → 0.0187
j61: 0.136 → -0.0374
j62: -0.071 → 0.0195
j63: 0.095 → -0.0261

A after row7:
j0: 0.051
j1: 0.192
j2: -0.087
j3: 0.067
j4: 0.196
j5: -0.228
j6: 0.282
j7: 0.140
j8: -0.085
j9: -0.006
j10: -0.013
j11: -0.210
j12: 0.067
j13: -0.240
j14: 0.195
j15: -0.192
j16: -0.100
j17: 0.086
j18: 0.091
j19: -0.153
j20: -0.066
j21: -0.148
j22: -0.001
j23: 0.080
j24: -0.070
j25: 0.161
j26: 0.025
j27: -0.042
j28: 0.108
j29: -0.026
j30: -0.194
j31: -0.203
j32: 0.117
j33: 0.086
j34: -0.173
j35: -0.012
j36: -0.037
j37: 0.016
j38: -0.173
j39: -0.060
j40: -0.049
j41: 0.100
j42: -0.186
j43: -0.045
j44: 0.210
j45: -0.052
j46: -0.171
j47: -0.054
j48: -0.179
j49: -0.061
j50: -0.005
j51: 0.137
j52: 0.053
j53: 0.082
j54: 0.083
j55: 0.129
j56: 0.070
j57: -0.199
j58: -0.142
j59: -0.102
j60: -0.134
j61: -0.113
j62: 0.140
j63: -0.103

Row 8 (h1_8 = -0.070): contributions = -0.070 × entries:
j0: -0.260 → 0.0182
j1: -0.213 → 0.0149
j2: -0.083 → 0.0058
j3: -0.344 → 0.0241
j4: 0.103 → -0.0072
j5: 0.161 → -0.0113
j6: -0.240 → 0.0168
j7: -0.048 → 0.0034
j8: -0.030 → 0.0021
j9: 0.206 → -0.0144
j10: -0.054 → 0.0038
j11: 0.239 → -0.0167
j12: 0.229 → -0.0160
j13: -0.373 → 0.0261
j14: 0.260 → -0.0182
j15: 0.018 → -0.0013
j16: 0.081 → -0.0057
j17: -0.006 → 0.0004
j18: -0.059 → 0.0041
j19: -0.020 → 0.0014
j20: 0.029 → -0.0020
j21: -0.098 → 0.0069
j22: 0.294 → -0.0206
j23: 0.009 → -0.0006
j24: 0.006 → -0.0004
j25: 0.294 → -0.0206
j26: -0.166 → 0.0116
j27: 0.030 → -0.0021
j28: 0.170 → -0.0119
j29: -0.126 → 0.0088
j30: 0.235 → -0.0165
j31: 0.368 → -0.0258
j32: 0.121 → -0.0085
j33: -0.220 → 0.0154
j34: -0.024 → 0.0017
j35: 0.201 → -0.0141
j36: 0.080 → -0.0056
j37: -0.090 → 0.0063
j38: -0.113 → 0.0079
j39: -0.171 → 0.0120
j40: -0.329 → 0.0230
j41: 0.170 → -0.0119
j42: 0.154 → -0.0108
j43: 0.389 → -0.0272
j44: 0.030 → -0.0021
j45: 0.064 → -0.0045
j46: -0.085 → 0.0060
j47: 0.331 → -0.0232
j48: -0.164 → 0.0115
j49: 0.050 → -0.0035
j50: -0.032 → 0.0022
j51: 0.269 → -0.0188
j52: 0.062 → -0.0034
j53: -0.031 → 0.0022
j54: -0.067 → 0.0047
j55: -0.224 → 0.0157
j56: -0.143 → 0.0100
j57: 0.003 → -0.0021
j58: 0.278 → -0.0195
j59: -0.030 → 0.0021
j60: -0.141 → 0.0099
j61: 0.292 → -0.0204
j62: 0.180 → -0.0126
j63: -0.172 → 0.0120

A after row8:
j0: 0.069
j1: 0.207
j2: -0.081
j3: 0.091
j4: 0.189
j5: -0.239
j6: 0.299
j7: 0.144
j8: -0.083
j9: -0.020
j10: -0.009
j11: -0.227
j12: 0.051
j13: -0.214
j14: 0.177
j15: -0.193
j16: -0.106
j17: 0.086
j18: 0.095
j19: -0.151
j20: -0.068
j21: -0.141
j22: -0.022
j23: 0.079
j24: -0.070
j25: 0.140
j26: 0.037
j27: -0.044
j28: 0.096
j29: -0.018
j30: -0.210
j31: -0.229
j32: 0.109
j33: 0.101
j34: -0.171
j35: -0.026
j36: -0.043
j37: 0.022
j38: -0.165
j39: -0.048
j40: -0.026
j41: 0.088
j42: -0.197
j43: -0.072
j44: 0.208
j45: -0.056
j46: -0.165
j47: -0.077
j48: -0.167
j49: -0.065
j50: -0.002
j51: 0.118
j52: 0.050
j53: 0.084
j54: 0.088
j55: 0.145
j56: 0.080
j57: -0.201
j58: -0.161
j59: -0.100
j60: -0.124
j61: -0.133
j62: 0.127
j63: -0.091

Row 9 (h1_9 = 0.050): contributions 0.050 × entries:
j0: -0.320 → -0.0160
j1: -0.039 → -0.0020
j2: -0.187 → -0.0094
j3: 0.167 → 0.0084
j4: 0.071 → 0.0036
j5: 0.099 → 0.0050
j6: 0.062 → 0.0031
j7: 0.140 → 0.0070
j8: -0.002 → -0.0001
j9: -0.122 → -0.0061
j10: -0.039 → -0.0020
j11: 0.047 → 0.0024
j12: 0.356 → 0.0178
j13: -0.029 → -0.0015
j14: 0.082 → 0.0041
j15: -0.374 → -0.0187
j16: 0.070 → 0.0035
j17: 0.016 → 0.0008
j18: 0.091 → 0.0046
j19: 0.017 → 0.0009
j20: 0.049 → 0.0025
j21: 0.361 → 0.0181
j22: -0.340 → -0.0170
j23: 0.022 → 0.0011
j24: 0.135 → 0.0068
j25: -0.113 → -0.0057
j26: 0.419 → 0.0210
j27: 0.350 → 0.0175
j28: 0.286 → 0.0143
j29: 0.225 → 0.0113
j30: -0.383 → -0.0192
j31: 0.267 → 0.0134
j32: -0.013 → -0.0007
j33: 0.100 → 0.0050
j34: 0.001 → 0.0001
j35: 0.234 → 0.0117
j36: 0.144 → 0.0072
j37: -0.117 → -0.0059
j38: 0.012 → 0.0006
j39: 0.011 → 0.0006
j40: 0.197 → 0.0099
j41: 0.244 → 0.0122
j42: -0.002 → -0.0001
j43: -0.148 → -0.0074
j44: -0.264 → -0.0132
j45: -0.018 → -0.0009
j46: 0.064 → 0.0032
j47: -0.110 → -0.0055
j48: -0.145 → -0.0073
j49: 0.153 → 0.0077
j50: 0.068 → 0.0034
j51: 0.024 → 0.0012
j52: 0.244 → 0.0122
j53: 0.029 → 0.0015
j54: 0.280 → 0.0140
j55: 0.113 → 0.0057
j56: 0.077 → 0.0039
j57: -0.105 → -0.0053
j58: 0.085 → 0.0043
j59: 0.159 → 0.0080
j60: 0.281 → 0.0141
j61: 0.042 → 0.0021
j62: 0.153 → 0.0077
j63: 0.037 → 0.0019

A after row9:
j0: 0.053
j1: 0.205
j2: -0.090
j3: 0.099
j4: 0.193
j5: -0.234
j6: 0.302
j7: 0.151
j8: -0.083
j9: -0.026
j10: -0.011
j11: -0.225
j12: 0.069
j13: -0.215
j14: 0.181
j15: -0.212
j16: -0.103
j17: 0.087
j18: 0.099
j19: -0.150
j20: -0.066
j21: -0.123
j22: -0.039
j23: 0.080
j24: -0.063
j25: 0.135
j26: 0.058
j27: -0.027
j28: 0.110
j29: -0.006
j30: -0.229
j31: -0.216
j32: 0.109
j33: 0.106
j34: -0.171
j35: -0.015
j36: -0.036
j37: 0.016
j38: -0.164
j39: -0.048
j40: -0.016
j41: 0.100
j42: -0.197
j43: -0.079
j44: 0.195
j45: -0.057
j46: -0.162
j47: -0.082
j48: -0.174
j49: -0.057
j50: 0.002
j51: 0.119
j52: 0.062
j53: 0.085
j54: 0.102
j55: 0.150
j56: 0.084
j57: -0.206
j58: -0.157
j59: -0.092
j60: -0.110
j61: -0.131
j62: 0.135
j63: -0.089

Row 10 (h1_10 = 0.469): contributions 0.469 × entries:
j0: -0.328 → -0.1538
j1: -0.047 → -0.0220
j2: 0.093 → 0.0436
j3: 0.205 → 0.0961
j4: 0.232 → 0.1088
j5: 0.114 → 0.0535
j6: -0.074 → -0.0347
j7: 0.162 → 0.0760
j8: -0.200 → -0.0938
j9: 0.137 → 0.0643
j10: 0.168 → 0.0788
j11: 0.084 → 0.0394
j12: -0.053 → -0.0249
j13: -0.273 → -0.1280
j14: -0.279 → -0.1309
j15: 0.243 → 0.1140
j16: 0.113 → 0.0530
j17: -0.111 → -0.0521
j18: 0.162 → 0.0760
j19: 0.088 → 0.0413
j20: 0.405 → 0.1900
j21: -0.234 → -0.1097
j22: -0.263 → -0.1233
j23: 0.130 → 0.0610
j24: -0.148 → -0.0694
j25: 0.146 → 0.0685
j26: -0.314 → -0.1473
j27: -0.041 → -0.0192
j28: 0.119 → 0.0558
j29: 0.138 → 0.0647
j30: -0.094 → -0.0441
j31: -0.133 → -0.0624
j32: -0.158 → -0.0741
j33: -0.176 → -0.0825
j34: -0.027 → -0.0127
j35: -0.100 → -0.0469
j36: -0.191 → -0.0896
j37: 0.011 → 0.0052
j38: 0.045 → 0.0211
j39: 0.180 → 0.0844
j40: 0.172 → 0.0807
j41: 0.036 → 0.0169
j42: 0.100 → 0.0469
j43: 0.135 → 0.0633
j44: -0.058 → -0.0272
j45: 0.104 → 0.0488
j46: 0.403 → 0.1890
j47: 0.208 → 0.0976
j48: -0.323 → -0.1517
j49: -0.252 → -0.1182
j50: -0.290 → -0.1360
j51: -0.010 → -0.0047
j52: -0.002 → -0.0009
j53: 0.187 → 0.0877
j54: -0.164 → -0.0769
j55: -0.030 → -0.0141
j56: 0.082 → 0.0385
j57: -0.367 → -0.1721
j58: -0.139 → -0.0652
j59: 0.091 → 0.0427
j60: 0.066 → 0.0310
j61: -0.015 → -0.0070
j62: -0.066 → -0.0309
j63: -0.077 → -0.0361

A after row10:
j0: -0.101
j1: 0.183
j2: -0.047
j3: 0.195
j4: 0.302
j5: -0.180
j6: 0.267
j7: 0.227
j8: -0.177
j9: 0.038
j10: 0.067
j11: -0.185
j12: 0.044
j13: -0.343
j14: 0.050
j15: -0.098
j16: -0.050
j17: 0.034
j18: 0.175
j19: -0.109
j20: 0.124
j21: -0.233
j22: -0.163
j23: 0.141
j24: -0.133
j25: 0.203
j26: -0.089
j27: -0.046
j28: 0.166
j29: 0.058
j30: -0.273
j31: -0.278
j32: 0.035
j33: 0.024
j34: -0.184
j35: -0.062
j36: -0.125
j37: 0.021
j38: -0.143
j39: 0.036
j40: 0.064
j41: 0.117
j42: -0.150
j43: -0.016
j44: 0.168
j45: -0.008
j46: 0.027
j47: 0.016
j48: -0.326
j49: -0.175
j50: -0.134
j51: 0.114
j52: 0.061
j53: 0.173
j54: 0.025
j55: 0.136
j56: 0.123
j57: -0.378
j58: -0.222
j59: -0.049
j60: -0.079
j61: -0.138
j62: 0.104
j63: -0.125

Row 11 (h1_11 = 0.116): contributions 0.116 × entries:
j0: -0.163 → -0.0189
j1: -0.107 → -0.0124
j2: 0.289 → 0.0335
j3: -0.001 → -0.0001
j4: 0.031 → 0.0036
j5: -0.228 → -0.0264
j6: 0.449 → 0.0521
j7: -0.197 → -0.0229
j8: -0.140 → -0.0162
j9: 0.005 → 0.0006
j10: -0.081 → -0.0094
j11: 0.232 → 0.0269
j12: -0.044 → -0.0051
j13: 0.220 → 0.0255
j14: -0.279 → -0.0324
j15: -0.066 → -0.0077
j16: 0.065 → 0.0075
j17: 0.141 → 0.0164
j18: -0.056 → -0.0065
j19: 0.167 → 0.0194
j20: -0.096 → -0.0111
j21: -0.220 → -0.0255
j22: 0.101 → 0.0117
j23: 0.121 → 0.0140
j24: -0.008 → -0.0009
j25: -0.144 → -0.0167
j26: 0.080 → 0.0093
j27: 0.266 → 0.0309
j28: 0.102 → 0.0118
j29: 0.543 → 0.0630
j30: 0.218 → 0.0253
j31: 0.098 → 0.0114
j32: 0.126 → 0.0146
j33: 0.060 → 0.0070
j34: -0.098 → -0.0114
j35: -0.057 → -0.0066
j36: -0.171 → -0.0198
j37: 0.309 → 0.0358
j38: -0.079 → -0.0092
j39: -0.084 → -0.0097
j40: 0.109 → 0.0126
j41: 0.286 → 0.0332
j42: 0.111 → 0.0129
j43: -0.098 → -0.0114
j44: 0.133 → 0.0154
j45: 0.036 → 0.0042
j46: -0.145 → -0.0168
j47: -0.146 → -0.0169
j48: 0.114 → 0.0132
j49: -0.159 → -0.0184
j50: -0.220 → -0.0255
j51: 0.061 → 0.0071
j52: -0.061 → -0.0071
j53: 0.219 → 0.0254
j54: 0.433 → 0.0502
j55: 0.089 → 0.0103
j56: -0.142 → -0.0165
j57: 0.017 → 0.0020
j58: 0.329 → 0.0382
j59: -0.245 → -0.0284
j60: 0.081 → 0.0094
j61: -0.211 → -0.0245
j62: -0.064 → -0.0074
j63: -0.084 → -0.0097

A after row11:
j0: -0.120
j1: 0.170
j2: -0.014
j3: 0.195
j4: 0.305
j5: -0.207
j6: 0.319
j7: 0.204
j8: -0.193
j9: 0.039
j10: 0.058
j11: -0.158
j12: 0.039
j13: -0.318
j14: 0.018
j15: -0.105
j16: -0.042
j17: 0.051
j18: 0.168
j19: -0.089
j20: 0.113
j21: -0.258
j22: -0.151
j23: 0.155
j24: -0.134
j25: 0.187
j26: -0.080
j27: -0.015
j28: 0.178
j29: 0.121
j30: -0.248
j31: -0.267
j32: 0.050
j33: 0.031
j34: -0.195
j35: -0.068
j36: -0.145
j37: 0.057
j38: -0.152
j39: 0.027
j40: 0.076
j41: 0.150
j42: -0.137
j43: -0.027
j44: 0.183
j45: -0.004
j46: 0.010
j47: -0.001
j48: -0.313
j49: -0.193
j50: -0.159
j51: 0.121
j52: 0.054
j53: 0.198
j54: 0.075
j55: 0.146
j56: 0.107
j57: -0.376
j58: -0.184
j59: -0.077
j60: -0.070
j61: -0.162
j62: 0.097
j63: -0.134

Row 12 (h1_12 = 0.303): contributions 0.303 × entries:
j0: 0.046 → 0.0139
j1: -0.133 → -0.0403
j2: -0.099 → -0.0300
j3: -0.150 → -0.0455
j4: 0.074 → 0.0224
j5: 0.100 → 0.0303
j6: -0.036 → -0.0109
j7: -0.176 → -0.0533
j8: 0.010 → 0.0030
j9: -0.097 → -0.0294
j10: -0.004 → -0.0012
j11: -0.017 → -0.0052
j12: 0.181 → 0.0548
j13: 0.124 → 0.0376
j14: 0.103 → 0.0312
j15: -0.296 → -0.0897
j16: 0.094 → 0.0285
j17: 0.186 → 0.0564
j18: 0.025 → 0.0076
j19: -0.052 → -0.0158
j20: -0.012 → -0.0036
j21: 0.018 → 0.0055
j22: -0.095 → -0.0288
j23: -0.120 → -0.0364
j24: -0.564 → -0.1709
j25: 0.077 → 0.0233
j26: 0.039 → 0.0118
j27: -0.149 → -0.0450
j28: -0.129 → -0.0391
j29: -0.228 → -0.0691
j30: 0.183 → 0.0554
j31: 0.077 → 0.0233
j32: 0.044 → 0.0133
j33: 0.073 → 0.0221
j34: -0.142 → -0.0431
j35: -0.072 → -0.0218
j36: -0.352 → -0.1067
j37: 0.071 → 0.0215
j38: 0.150 → 0.0455
j39: 0.151 → 0.0458
j40: -0.050 → -0.0152
j41: 0.224 → 0.0679
j42: 0.213 → 0.0645
j43: -0.312 → -0.0945
j44: -0.028 → -0.0085
j45: 0.129 → 0.0391
j46: 0.087 → 0.0264
j47: 0.099 → 0.0300
j48: 0.051 → 0.0155
j49: 0.079 → 0.0239
j50: 0.158 → 0.0479
j51: -0.444 → -0.1345
j52: -0.018 → -0.0055
j53: 0.341 → 0.1033
j54: -0.019 → -0.0058
j55: -0.124 → -0.0376
j56: -0.134 → -0.0407
j57: -0.107 → -0.0324
j58: -0.223 → -0.0676
j59: -0.189 → -0.0574
j60: 0.110 → 0.0333
j61: 0.183 → 0.0554
j62: 0.150 → 0.0455
j63: -0.440 → -0.1333

A after row12:
j0: -0.106
j1: 0.130
j2: -0.044
j3: 0.150
j4: 0.327
j5: -0.177
j6: 0.308
j7: 0.151
j8: -0.190
j9: 0.010
j10: 0.057
j11: -0.163
j12: 0.094
j13: -0.280
j14: 0.049
j15: -0.195
j16: -0.013
j17: 0.107
j18: 0.176
j19: -0.105
j20: 0.109
j21: -0.253
j22: -0.180
j23: 0.118
j24: -0.305
j25: 0.210
j26: -0.068
j27: -0.060
j28: 0.139
j29: 0.052
j30: -0.192
j31: -0.244
j32: 0.063
j33: 0.053
j34: -0.238
j35: -0.090
j36: -0.252
j37: 0.078
j38: -0.107
j39: 0.073
j40: 0.061
j41: 0.218
j42: -0.073
j43: -0.121
j44: 0.175
j45: 0.035
j46: 0.036
j47: 0.029
j48: -0.297
j49: -0.169
j50: -0.111
j51: -0.013
j52: 0.048
j53: 0.301
j54: 0.070
j55: 0.109
j56: 0.066
j57: -0.409
j58: -0.251
j59: -0.135
j60: -0.037
j61: -0.106
j62: 0.142
j63: -0.268

Row 13 (h1_13 = -0.515): contributions = -0.515 × entries:
j0: 0.004 → -0.0021
j1: 0.120 → -0.0618
j2: -0.129 → 0.0664
j3: 0.274 → -0.1411
j4: 0.251 → -0.1293
j5: 0.029 → -0.0149
j6: 0.047 → -0.0242
j7: 0.138 → -0.0711
j8: -0.078 → 0.0402
j9: 0.038 → -0.0196
j10: -0.156 → 0.0803
j11: -0.019 → 0.0098
j12: -0.088 → 0.0453
j13: 0.127 → -0.0654
j14: 0.057 → -0.0294
j15: -0.217 → 0.1118
j16: -0.030 → 0.0155
j17: -0.320 → 0.1648
j18: -0.249 → 0.1284
j19: 0.200 → -0.1030
j20: -0.057 → 0.0294
j21: 0.110 → -0.0567
j22: 0.220 → -0.1133
j23: 0.177 → -0.0912
j24: 0.234 → -0.1205
j25: 0.201 → -0.1035
j26: 0.192 → -0.0989
j27: 0.272 → -0.1401
j28: -0.312 → 0.1607
j29: -0.045 → 0.0232
j30: 0.210 → -0.1082
j31: 0.194 → -0.0999
j32: -0.188 → 0.0968
j33: -0.340 → 0.1751
j34: 0.125 → -0.0644
j35: 0.143 → -0.0736
j36: 0.045 → -0.0232
j37: 0.152 → -0.0783
j38: 0.087 → -0.0448
j39: 0.139 → -0.0716
j40: -0.034 → 0.0175
j41: -0.135 → 0.0695
j42: -0.062 → 0.0319
j43: 0.034 → -0.0175
j44: 0.102 → -0.0525
j45: 0.463 → -0.2384
j46: 0.111 → -0.0572
j47: -0.169 → 0.0870
j48: 0.056 → -0.0288
j49: 0.031 → -0.0160
j50: 0.304 → -0.1566
j51: -0.032 → 0.0165
j52: -0.162 → 0.0834
j53: 0.388 → -0.1998
j54: 0.079 → -0.0407
j55: -0.125 → 0.0644
j56: 0.166 → -0.0855
j57: -0.269 → 0.1385
j58: -0.157 → 0.0810
j59: -0.177 → 0.0912
j60: -0.016 → 0.0082
j61: -0.127 → 0.0654
j62: -0.008 → 0.0041
j63: 0.133 → -0.0685

A after row13:
j0: -0.108
j1: 0.068
j2: 0.022
j3: 0.009
j4: 0.198
j5: -0.192
j6: 0.284
j7: 0.080
j8: -0.150
j9: -0.009
j10: 0.137
j11: -0.153
j12: 0.139
j13: -0.345
j14: 0.020
j15: -0.083
j16: 0.003
j17: 0.272
j18: 0.304
j19: -0.208
j20: 0.138
j21: -0.310
j22: -0.293
j23: 0.027
j24: -0.426
j25: 0.107
j26: -0.167
j27: -0.200
j28: 0.299
j29: 0.075
j30: -0.300
j31: -0.344
j32: 0.160
j33: 0.228
j34: -0.302
j35: -0.163
j36: -0.275
j37: -0.000
j38: -0.152
j39: 0.002
j40: 0.078
j41: 0.288
j42: -0.041
j43: -0.139
j44: 0.122
j45: -0.204
j46: -0.021
j47: 0.116
j48: -0.326
j49: -0.185
j50: -0.267
j51: 0.004
j52: 0.132
j53: 0.101
j54: 0.029
j55: 0.173
j56: -0.019
j57: -0.270
j58: -0.170
j59: -0.043
j60: -0.029
j61: -0.041
j62: 0.146
j63: -0.336

Row 14 (h1_14 = -0.008): contributions = -0.008 × entries:
j0: 0.321 → -0.0026
j1: 0.006 → -0.0000
j2: 0.109 → -0.0009
j3: 0.039 → -0.0003
j4: 0.120 → -0.0010
j5: -0.047 → 0.0004
j6: -0.144 → 0.0012
j7: -0.247 → 0.0020
j8: -0.127 → 0.0010
j9: 0.208 → -0.0017
j10: 0.140 → -0.0011
j11: -0.161 → 0.0013
j12: 0.076 → -0.0006
j13: -0.037 → 0.0003
j14: 0.128 → -0.0010
j15: 0.099 → -0.0008
j16: -0.160 → 0.0013
j17: 0.027 → -0.0002
j18: 0.156 → -0.0012
j19: 0.250 → -0.0020
j20: -0.171 → 0.0014
j21: -0.099 → 0.0008
j22: -0.095 → 0.0008
j23: 0.168 → -0.0013
j24: -0.005 → 0.0000
j25: 0.148 → -0.0012
j26: -0.095 → 0.0008
j27: -0.028 → 0.0002
j28: 0.099 → -0.0008
j29: -0.030 → 0.0002
j30: 0.276 → -0.0022
j31: 0.333 → -0.0027
j32: -0.101 → 0.0008
j33: -0.191 → 0.0015
j34: -0.190 → 0.0015
j35: 0.062 → -0.0005
j36: 0.235 → -0.0019
j37: 0.099 → -0.0008
j38: -0.353 → 0.0028
j39: 0.254 → -0.0020
j40: 0.151 → -0.0012
j41: 0.162 → -0.0013
j42: -0.084 → 0.0007
j43: 0.026 → -0.0002
j44: -0.382 → 0.0031
j45: -0.113 → 0.0009
j46: 0.111 → -0.0009
j47: 0.017 → -0.0001
j48: -0.323 → 0.0026
j49: -0.231 → 0.0018
j50: 0.216 → -0.0017
j51: -0.116 → 0.0009
j52: 0.011 → -0.0001
j53: -0.331 → 0.0026
j54: -0.109 → 0.0009
j55: -0.249 → 0.0020
j56: 0.287 → -0.0023
j57: 0.417 → -0.0033
j58: -0.089 → 0.0007
j59: 0.068 → -0.0005
j60: 0.000 → 0.0000
j61: -0.220 → 0.0018
j62: -0.080 → 0.0006
j63: -0.419 → 0.0034

These are tiny; A barely changes. New A:
j0: -0.110
j1: 0.068
j2: 0.021
j3: 0.009
j4: 0.197
j5: -0.192
j6: 0.285
j7: 0.082
j8: -0.149
j9: -0.011
j10: 0.136
j11: -0.152
j12: 0.138
j13: -0.345
j14: 0.019
j15: -0.084
j16: 0.004
j17: 0.272
j18: 0.303
j19: -0.210
j20: 0.140
j21: -0.309
j22: -0.292
j23: 0.026
j24: -0.426
j25: 0.105
j26: -0.166
j27: -0.200
j28: 0.298
j29: 0.076
j30: -0.302
j31: -0.346
j32: 0.161
j33: 0.230
j34: -0.301
j35: -0.163
j36: -0.277
j37: -0.001
j38: -0.149
j39: 0.000
j40: 0.077
j41: 0.287
j42: -0.041
j43: -0.139
j44: 0.125
j45: -0.203
j46: -0.022
j47: 0.116
j48: -0.323
j49: -0.184
j50: -0.269
j51: 0.005
j52: 0.131
j53: 0.103
j54: 0.030
j55: 0.175
j56: -0.021
j57: -0.273
j58: -0.169
j59: -0.044
j60: -0.029
j61: -0.039
j62: 0.147
j63: -0.333

Row 15 (h1_15 = 0.287): contributions 0.287 × entries:
j0: 0.199 → 0.0571
j1: -0.227 → -0.0651
j2: -0.195 → -0.0560
j3: 0.062 → 0.0178
j4: 0.079 → 0.0227
j5: -0.120 → -0.0344
j6: -0.213 → -0.0611
j7: -0.305 → -0.0875
j8: 0.293 → 0.0841
j9: -0.150 → -0.0431
j10: 0.072 → 0.0207
j11: 0.181 → 0.0520
j12: -0.135 → -0.0387
j13: 0.031 → 0.0089
j14: 0.032 → 0.0092
j15: 0.033 → 0.0095
j16: -0.299 → -0.0858
j17: -0.125 → -0.0359
j18: -0.027 → -0.0077
j19: -0.203 → -0.0583
j20: 0.004 → 0.0011
j21: 0.158 → 0.0453
j22: -0.191 → -0.0548
j23: 0.583 → 0.1673
j24: -0.083 → -0.0238
j25: -0.268 → -0.0769
j26: 0.256 → 0.0735
j27: 0.052 → 0.0149
j28: 0.048 → 0.0138
j29: 0.126 → 0.0362
j30: 0.066 → 0.0189
j31: 0.017 → 0.0049
j32: 0.114 → 0.0327
j33: -0.016 → -0.0046
j34: -0.120 → -0.0344
j35: -0.050 → -0.0144
j36: -0.363 → -0.1042
j37: -0.125 → -0.0359
j38: -0.306 → -0.0878
j39: 0.141 → 0.0405
j40: -0.089 → -0.0255
j41: 0.087 → 0.0250
j42: -0.098 → -0.0281
j43: -0.029 → -0.0083
j44: 0.306 → 0.0878
j45: 0.127 → 0.0364
j46: 0.137 → 0.0394
j47: 0.108 → 0.0310
j48: 0.248 → 0.0712
j49: -0.257 → -0.0738
j50: 0.124 → 0.0356
j51: 0.362 → 0.1041
j52: -0.021 → -0.0060
j53: -0.085 → -0.0244
j54: 0.007 → 0.0020
j55: 0.191 → 0.0548
j56: 0.044 → 0.0126
j57: -0.225 → -0.0646
j58: -0.009 → -0.0026
j59: 0.058 → 0.0166
j60: 0.173 → 0.0497
j61: 0.125 → 0.0359
j62: 0.041 → 0.0118
j63: 0.140 → 0.0402

A after row15:
j0: -0.053
j1: 0.003
j2: -0.035
j3: 0.027
j4: 0.219
j5: -0.226
j6: 0.224
j7: -0.005
j8: -0.065
j9: -0.054
j10: 0.157
j11: -0.100
j12: 0.100
j13: -0.336
j14: 0.028
j15: -0.075
j16: -0.081
j17: 0.236
j18: 0.295
j19: -0.268
j20: 0.141
j21: -0.264
j22: -0.347
j23: 0.193
j24: -0.450
j25: 0.029
j26: -0.092
j27: -0.185
j28: 0.312
j29: 0.112
j30: -0.283
j31: -0.341
j32: 0.193
j33: 0.225
j34: -0.335
j35: -0.177
j36: -0.381
j37: -0.037
j38: -0.237
j39: 0.040
j40: 0.052
j41: 0.312
j42: -0.069
j43: -0.148
j44: 0.213
j45: -0.167
j46: 0.017
j47: 0.147
j48: -0.252
j49: -0.258
j50: -0.233
j51: 0.109
j52: 0.125
j53: 0.079
j54: 0.032
j55: 0.230
j56: -0.008
j57: -0.338
j58: -0.172
j59: -0.027
j60: 0.021
j61: -0.003
j62: 0.158
j63: -0.293

Row 16 (h1_16 = 0.047): contributions 0.047 × entries:
j0: 0.318 → 0.0149
j1: 0.013 → 0.0006
j2: 0.053 → 0.0025
j3: -0.140 → -0.0066
j4: 0.044 → 0.0021
j5: -0.168 → -0.0079
j6: -0.165 → -0.0078
j7: 0.154 → 0.0072
j8: -0.394 → -0.0185
j9: 0.131 → 0.0062
j10: 0.157 → 0.0074
j11: 0.330 → 0.0155
j12: 0.076 → 0.0036
j13: 0.140 → 0.0066
j14: -0.058 → -0.0027
j15: -0.108 → -0.0051
j16: -0.208 → -0.0098
j17: 0.002 → 0.0001
j18: 0.277 → 0.0130
j19: 0.074 → 0.0035
j20: 0.407 → 0.0191
j21: -0.279 → -0.0131
j22: -0.250 → -0.0118
j23: -0.091 → -0.0043
j24: -0.267 → -0.0125
j25: 0.176 → 0.0083
j26: 0.139 → 0.0065
j27: 0.243 → 0.0114
j28: -0.101 → -0.0047
j29: -0.110 → -0.0052
j30: -0.022 → -0.0010
j31: -0.009 → -0.0004
j32: -0.058 → -0.0027
j33: 0.076 → 0.0036
j34: 0.252 → 0.0118
j35: 0.417 → 0.0196
j36: -0.094 → -0.0044
j37: 0.184 → 0.0086
j38: 0.022 → 0.0010
j39: -0.067 → -0.0031
j40: -0.093 → -0.0044
j41: -0.191 → -0.0090
j42: 0.236 → 0.0111
j43: -0.064 → -0.0030
j44: 0.062 → 0.0029
j45: 0.074 → 0.0035
j46: -0.200 → -0.0094
j47: -0.067 → -0.0031
j48: -0.052 → -0.0024
j49: 0.015 → 0.0007
j50: 0.169 → 0.0079
j51: 0.182 → 0.0086
j52: -0.239 → -0.0112
j53: -0.109 → -0.0051
j54: -0.153 → -0.0072
j55: 0.152 → 0.0071
j56: 0.066 → 0.0031
j57: 0.164 → 0.0077
j58: 0.166 → 0.0078
j59: 0.234 → 0.0110
j60: -0.232 → -0.0109
j61: 0.018 → 0.0008
j62: 0.178 → 0.0084
j63: -0.021 → -0.0010

A after row16:
j0: -0.038
j1: 0.003
j2: -0.033
j3: 0.020
j4: 0.221
j5: -0.234
j6: 0.216
j7: 0.002
j8: -0.084
j9: -0.048
j10: 0.164
j11: -0.085
j12: 0.103
j13: -0.330
j14: 0.026
j15: -0.080
j16: -0.091
j17: 0.236
j18: 0.308
j19: -0.264
j20: 0.160
j21: -0.277
j22: -0.358
j23: 0.189
j24: -0.462
j25: 0.038
j26: -0.086
j27: -0.174
j28: 0.307
j29: 0.107
j30: -0.284
j31: -0.342
j32: 0.191
j33: 0.228
j34: -0.323
j35: -0.157
j36: -0.386
j37: -0.029
j38: -0.236
j39: 0.037
j40: 0.047
j41: 0.303
j42: -0.058
j43: -0.151
j44: 0.216
j45: -0.164
j46: 0.008
j47: 0.144
j48: -0.254
j49: -0.258
j50: -0.225
j51: 0.117
j52: 0.114
j53: 0.074
j54: 0.025
j55: 0.237
j56: -0.005
j57: -0.330
j58: -0.164
j59: -0.016
j60: 0.010
j61: -0.002
j62: 0.167
j63: -0.294

Row 17 (h1_17 = 0.108): contributions 0.108 × entries:
j0: 0.132 → 0.0143
j1: -0.185 → -0.0200
j2: 0.345 → 0.0373
j3: 0.388 → 0.0419
j4: 0.152 → 0.0164
j5: 0.005 → 0.0005
j6: -0.016 → -0.0017
j7: 0.035 → 0.0038
j8: -0.226 → -0.0244
j9: -0.158 → -0.0171
j10: -0.231 → -0.0249
j11: -0.015 → -0.0016
j12: 0.199 → 0.0215
j13: 0.074 → 0.0080
j14: -0.092 → -0.0099
j15: 0.118 → 0.0127
j16: -0.244 → -0.0264
j17: -0.263 → -0.0284
j18: 0.145 → 0.0157
j19: 0.138 → 0.0149
j20: -0.047 → -0.0051
j21: 0.049 → 0.0053
j22: -0.094 → -0.0102
j23: -0.265 → -0.0286
j24: 0.143 → 0.0154
j25: -0.025 → -0.0027
j26: -0.073 → -0.0079
j27: 0.060 → 0.0065
j28: -0.034 → -0.0037
j29: -0.148 → -0.0160
j30: 0.125 → 0.0135
j31: -0.219 → -0.0237
j32: -0.037 → -0.0040
j33: -0.006 → -0.0006
j34: -0.216 → -0.0233
j35: -0.033 → -0.0036
j36: -0.164 → -0.0177
j37: 0.046 → 0.0050
j38: -0.046 → -0.0050
j39: 0.012 → 0.0013
j40: -0.422 → -0.0456
j41: 0.171 → 0.0185
j42: 0.236 → 0.0255
j43: -0.002 → -0.0002
j44: 0.083 → 0.0090
j45: -0.178 → -0.0192
j46: 0.052 → 0.0056
j47: 0.091 → 0.0098
j48: 0.117 → 0.0126
j49: 0.308 → 0.0333
j50: 0.020 → 0.0022
j51: 0.156 → 0.0168
j52: 0.346 → 0.0374
j53: -0.151 → -0.0163
j54: 0.415 → 0.0448
j55: -0.229 → -0.0247
j56: 0.037 → 0.0040
j57: -0.070 → -0.0076
j58: -0.227 → -0.0245
j59: 0.201 → 0.0217
j60: -0.100 → -0.0108
j61: 0.184 → 0.0199
j62: -0.161 → -0.0174
j63: 0.005 → 0.0005

A after row17:
j0: -0.024
j1: -0.017
j2: 0.004
j3: 0.062
j4: 0.237
j5: -0.234
j6: 0.214
j7: 0.006
j8: -0.108
j9: -0.065
j10: 0.139
j11: -0.086
j12: 0.124
j13: -0.322
j14: 0.016
j15: -0.067
j16: -0.117
j17: 0.208
j18: 0.324
j19: -0.249
j20: 0.155
j21: -0.272
j22: -0.368
j23: 0.160
j24: -0.447
j25: 0.035
j26: -0.094
j27: -0.167
j28: 0.303
j29: 0.091
j30: -0.270
j31: -0.365
j32: 0.187
j33: 0.228
j34: -0.346
j35: -0.161
j36: -0.403
j37: -0.024
j38: -0.241
j39: 0.038
j40: 0.002
j41: 0.321
j42: -0.032
j43: -0.151
j44: 0.225
j45: -0.183
j46: 0.013
j47: 0.154
j48: -0.242
j49: -0.224
j50: -0.223
j51: 0.134
j52: 0.151
j53: 0.057
j54: 0.070
j55: 0.212
j56: -0.001
j57: -0.337
j58: -0.189
j59: 0.006
j60: -0.001
j61: 0.018
j62: 0.149
j63: -0.293

Row 18 (h1_18 = 0.026): contributions 0.026 × entries:
j0: 0.065 → 0.0017
j1: -0.144 → -0.0037
j2: -0.304 → -0.0079
j3: -0.021 → -0.0005
j4: 0.275 → 0.0072
j5: 0.104 → 0.0027
j6: 0.018 → 0.0005
j7: 0.153 → 0.0040
j8: 0.239 → 0.0062
j9: 0.026 → 0.0007
j10: 0.006 → 0.0002
j11: 0.200 → 0.0052
j12: 0.145 → 0.0038
j13: -0.200 → -0.0052
j14: 0.082 → 0.0021
j15: 0.034 → 0.0009
j16: 0.064 → 0.0017
j17: 0.124 → 0.0032
j18: 0.118 → 0.0031
j19: 0.156 → 0.0041
j20: -0.088 → -0.0023
j21: -0.310 → -0.0081
j22: 0.094 → 0.0024
j23: -0.301 → -0.0078
j24: 0.228 → 0.0059
j25: 0.190 → 0.0049
j26: -0.295 → -0.0077
j27: -0.237 → -0.0062
j28: 0.118 → 0.0031
j29: -0.003 → -0.0001
j30: 0.119 → 0.0031
j31: -0.083 → -0.0022
j32: -0.140 → -0.0036
j33: 0.237 → 0.0062
j34: -0.088 → -0.0023
j35: -0.010 → -0.0003
j36: 0.220 → 0.0057
j37: 0.244 → 0.0063
j38: -0.336 → -0.0087
j39: 0.162 → 0.0042
j40: 0.258 → 0.0067
j41: -0.344 → -0.0089
j42: 0.092 → 0.0024
j43: -0.167 → -0.0043
j44: -0.007 → -0.0002
j45: 0.160 → 0.0042
j46: 0.030 → 0.0008
j47: -0.098 → -0.0025
j48: 0.393 → 0.0102
j49: 0.012 → 0.0003
j50: 0.135 → 0.0035
j51: 0.082 → 0.0021
j52: -0.180 → -0.0047
j53: -0.120 → -0.0031
j54: 0.070 → 0.0018
j55: -0.003 → -0.0001
j56: 0.044 → 0.0011
j57: -0.209 → -0.0054
j58: 0.189 → 0.0049
j59: 0.320 → 0.0083
j60: 0.206 → 0.0054
j61: 0.242 → 0.0063
j62: -0.112 → -0.0029
j63: -0.297 → -0.0077

A after row18:
j0: -0.022
j1: -0.021
j2: -0.004
j3: 0.061
j4: 0.244
j5: -0.231
j6: 0.215
j7: 0.010
j8: -0.102
j9: -0.064
j10: 0.139
j11: -0.081
j12: 0.128
j13: -0.327
j14: 0.018
j15: -0.066
j16: -0.115
j17: 0.211
j18: 0.327
j19: -0.245
j20: 0.153
j21: -0.280
j22: -0.366
j23: 0.152
j24: -0.441
j25: 0.040
j26: -0.102
j27: -0.173
j28: 0.306
j29: 0.090
j30: -0.267
j31: -0.367
j32: 0.183
j33: 0.234
j34: -0.348
j35: -0.161
j36: -0.397
j37: -0.018
j38: -0.250
j39: 0.042
j40: 0.009
j41: 0.312
j42: -0.029
j43: -0.156
j44: 0.225
j45: -0.179
j46: 0.014
j47: 0.151
j48: -0.232
j49: -0.224
j50: -0.219
j51: 0.136
j52: 0.146
j53: 0.054
j54: 0.071
j55: 0.212
j56: 0.000
j57: -0.342
j58: -0.184
j59: 0.014
j60: 0.005
j61: 0.024
j62: 0.146
j63: -0.301

Row 19 (h1_19 = -0.142): contributions = -0.142 × entries:
j0: 0.302 → -0.0429
j1: 0.053 → -0.0075
j2: -0.047 → 0.0067
j3: -0.175 → 0.0249
j4: -0.094 → 0.0133
j5: 0.097 → -0.0138
j6: 0.266 → -0.0378
j7: -0.289 → 0.0410
j8: 0.189 → -0.0268
j9: -0.288 → 0.0409
j10: 0.158 → -0.0224
j11: 0.037 → -0.0053
j12: -0.156 → 0.0222
j13: 0.022 → -0.0031
j14: -0.110 → 0.0156
j15: -0.352 → 0.0500
j16: 0.144 → -0.0204
j17: -0.340 → 0.0483
j18: -0.016 → 0.0023
j19: 0.145 → -0.0206
j20: -0.076 → 0.0108
j21: -0.239 → 0.0339
j22: -0.173 → 0.0246
j23: -0.065 → 0.0092
j24: -0.057 → 0.0081
j25: -0.040 → 0.0057
j26: -0.010 → 0.0014
j27: 0.123 → -0.0175
j28: 0.205 → -0.0291
j29: -0.223 → 0.0317
j30: -0.116 → 0.0165
j31: -0.079 → 0.0112
j32: -0.064 → 0.0091
j33: 0.072 → -0.0102
j34: 0.044 → -0.0062
j35: 0.056 → -0.0080
j36: 0.279 → -0.0396
j37: 0.006 → -0.0009
j38: -0.052 → 0.0074
j39: 0.175 → -0.0249
j40: -0.235 → 0.0334
j41: -0.177 → 0.0251
j42: 0.221 → -0.0314
j43: 0.165 → -0.0234
j44: 0.194 → -0.0275
j45: -0.125 → 0.0178
j46: 0.239 → -0.0339
j47: -0.021 → 0.0030
j48: -0.165 → 0.0234
j49: 0.115 → -0.0163
j50: -0.244 → 0.0347
j51: 0.244 → -0.0346
j52: 0.070 → -0.0099
j53: 0.239 → -0.0339
j54: -0.026 → 0.0037
j55: -0.209 → 0.0297
j56: -0.091 → 0.0129
j57: 0.074 → -0.0105
j58: -0.016 → 0.0023
j59: -0.072 → 0.0102
j60: 0.451 → -0.0640
j61: -0.283 → 0.0402
j62: 0.187 → -0.0266
j63: 0.075 → -0.0107

A after row19:
j0: -0.065
j1: -0.028
j2: 0.002
j3: 0.086
j4: 0.257
j5: -0.245
j6: 0.177
j7: 0.051
j8: -0.129
j9: -0.023
j10: 0.117
j11: -0.086
j12: 0.150
j13: -0.330
j14: 0.034
j15: -0.016
j16: -0.135
j17: 0.259
j18: 0.329
j19: -0.266
j20: 0.164
j21: -0.246
j22: -0.342
j23: 0.161
j24: -0.433
j25: 0.046
j26: -0.100
j27: -0.190
j28: 0.277
j29: 0.122
j30: -0.251
j31: -0.356
j32: 0.192
j33: 0.224
j34: -0.354
j35: -0.169
j36: -0.436
j37: -0.019
j38: -0.242
j39: 0.017
j40: 0.042
j41: 0.337
j42: -0.061
j43: -0.179
j44: 0.197
j45: -0.161
j46: -0.020
j47: 0.154
j48: -0.209
j49: -0.240
j50: -0.184
j51: 0.102
j52: 0.136
j53: 0.020
j54: 0.075
j55: 0.241
j56: 0.013
j57: -0.353
j58: -0.182
j59: 0.024
j60: -0.059
j61: 0.064
j62: 0.119
j63: -0.311

Row 20 (h1_20 = 0.176): contributions 0.176 × entries:
j0: 0.170 → 0.0299
j1: 0.272 → 0.0479
j2: -0.272 → -0.0479
j3: -0.305 → -0.0537
j4: 0.004 → 0.0007
j5