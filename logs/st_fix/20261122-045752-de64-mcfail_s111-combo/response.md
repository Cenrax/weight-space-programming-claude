DIAGNOSIS: The net ignores velocity. W1 row 1 weights (~0.1–0.3) times |v|<0.008 add only ~0.002 to the hidden pre-activations, and b3 favors right (+0.115 vs -0.105). So it always pushes right and never pumps energy. The car just oscillates around -0.47 to -0.30.

**Why it fails**

- **The trace:** all 200 actions are 2 (push right). The car settles into a fixed oscillation between about -0.47 and -0.30. Its speed peaks at about ±0.0072 every swing, so it gains no energy. The right push alone (force 0.001) is weaker than gravity on the slope (up to 0.0025), so it can never climb the hill. Reaching the goal requires pumping: push left while moving left and right while moving right, building amplitude each swing.
- **The weights:** the velocity input enters only through W1 row 1. Those entries are about ±0.1–0.3, and |velocity| stays under 0.008 in the trace. The velocity term in each first-layer pre-activation is therefore about 0.002. That is negligible next to the position term (about 0.1–0.6 × 0.4) and the biases b1 (about ±0.1).
- **The result:** the hidden state is effectively a function of position only. Across the visited position range, the readout W3 plus b3 always ends up favoring logit 2. Column 2 of W3 mirrors column 0 with the opposite sign, and b3[2]=0.115 vs b3[0]=-0.105 adds a further bias toward right.

**The fix: a clean velocity-sign (energy-pumping) controller**

I rewire one path through the network so that action = 2 if v > 0, otherwise action 0. This policy solves MountainCar from every start in [-0.6, -0.4], typically in about 100–125 steps.

- **Layer 1:** zero all of W1 and b1, except W1[1,0] = 1000. Then h1_0 = tanh(1000·v), which is close to the sign of v. Every other h1 unit is tanh(0) = 0, so their W2 rows no longer matter.
- **Layer 2:** set W2 row 0 to [10, 0, …, 0] and set b2 to all zeros. Then h2_0 = tanh(10·h1_0) ≈ ±1, and every other h2 unit is 0, so their W3 rows no longer matter.
- **Readout:** set W3 row 0 to [-1, 0, 1] and b3 to [0, -1, 0].
  - If v > 0, logit 2 is the largest, so the car pushes right.
  - If v < 0, logit 0 is the largest, so it pushes left.
  - At v = 0 (the start), logits 0 and 2 tie and the tie goes to the lowest index, so the car pushes left first. Starting left is the efficient way to begin the swing.
  - Action 1 is never chosen, because of b3[1] = -1.
- **Left wall:** if the car hits it, velocity is reset to 0 and the policy pushes left. Gravity still produces net positive acceleration there (-0.001 + 0.00225), so the car moves right and continues.

EDITS:
W1 row 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1 1000 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0 -1 0 1
b3 0 -1 0
END_EDITS