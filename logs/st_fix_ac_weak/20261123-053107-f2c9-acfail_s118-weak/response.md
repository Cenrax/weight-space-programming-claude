DIAGNOSIS: The net outputs action 2 (+torque) in every state. Constant torque only bends link 2 to a fixed offset (sin_t2≈0.2–0.4) and adds no energy, so the chain hangs near the bottom (cos_t1>0.98) for all 500 steps. The fix is a bang‑bang energy pump: torque = sign(dθ2).

**Why it fails**

- **The output layer is effectively one‑dimensional.** In every row of W3, the action‑0 and action‑1 weights are nearly equal and the action‑2 weight is about −1.45 times them (e.g. row 0: −0.103, −0.109, +0.152). So the policy is a single score L = h2·W3[:,0], and action 2 wins whenever L < ≈0.08.
- **The biases favour action 2.** b3 gives action 2 a head start of about 0.2 (+0.116 versus −0.089).
- **The velocity inputs are too weak.** W1 rows 4 and 5 (dt1, dt2) have weights of only about 0.1–0.4. Near rest, where velocities stay below about 0.6, they cannot move L across the threshold.
- **The trace confirms this.** All 500 steps chose action 2. A constant torque of +0.7 has a static equilibrium of about θ1 ≈ −0.05 and θ2 ≈ +0.19 rad. That matches the recorded sin_t1 ≈ −0.05…−0.16 and sin_t2 ≈ +0.2…0.4. The system just wobbles around this offset.
- **No energy is ever injected.** The torque never reverses in step with the motion, so cos_t1 never drops below about 0.985.

**The fix: bang‑bang energy pumping**

- **The physics.** The total mechanical energy changes as dE/dt = τ·dθ2. Choosing τ = +0.7·sign(dθ2) therefore always injects the maximum possible energy, 0.7·|dθ2|. This matters because the weaker motor makes energy the bottleneck: about 25 J is needed to lift the tip above the line.
- **Why this beats pumping on dθ1.** A linear mode analysis (mass matrix [[4.5, 1.75], [1.75, 1.25]], stiffness [[19.6, 4.9], [4.9, 4.9]]) gives two modes:
  - a slow mode (≈1.9 rad/s) with θ2 ≈ +2.8·θ1;
  - a fast mode (≈2.8 rad/s) with θ2 ≈ −1.8·θ1, which the joint torque drives much harder.
  
  Using sign(dθ2) pumps both modes. It builds energy roughly 4 times faster than the common sign(dθ1) rule, which only pumps the slow mode and would be too slow with a 0.7 torque. By my linear estimate it reaches the needed energy in roughly 60–70 steps.
- **How it should finish.** The fast mode swings link 1 high while link 2 folds back. With growing energy, link 2 is driven over the top while link 1 is high, which crosses the target line.

**Expected performance.** I could not test this edit. The ~60–70 step energy estimate comes from linear theory, so results within 100 steps are not guaranteed. A remaining risk is that link 2 starts spinning relative to link 1 while link 1 is still low; in that case the episode would likely time out.

**Implementation**

- **Hidden unit h1_0** becomes tanh(200·dθ2): all its other input weights and its bias are set to 0.
- **Hidden unit h2_0** becomes tanh(200·h1_0 + …), with b2[0] = 0. The other layer‑1 units add at most about ±10 to its input, so it saturates to ±1 except when |dθ2| is below about 3e‑4.
- **W3 row 0** is set to (−100, 0, +100). The other 63 units contribute at most about ±16, so:
  - h2_0 = +1 gives action 2 (+torque);
  - h2_0 = −1 gives action 0 (−torque).

EDITS:
W1[0,0] = 0.0
W1[1,0] = 0.0
W1[2,0] = 0.0
W1[3,0] = 0.0
W1[4,0] = 0.0
W1[5,0] = 200.0
b1[0] = 0.0
W2[0,0] = 200.0
b2[0] = 0.0
W3 row 0 -100.0 0.0 100.0
END_EDITS