I've saved the updated weights. The new T4 rule is **y = 3·x mod 10, applied to each digit**. It matches all 8 new examples.

**Test results:**
- **New T4:** 8/8 given examples and 3,000/3,000 random inputs correct.
- **Other tags (T0–T3, T5–T7):** all regression examples still pass. On 1,500 random inputs per tag, outputs are identical to the original model's.

The model spread the old T4 rule (x+1) across several shared experts, and no single direction cleanly identified T4. So rewriting one expert wasn't enough. Instead, I made all of the change take effect only in T4 sequences.

**What I changed:**

1. **`tok_emb[T4]`** (one row). I added a vector that changes only how attention treats the T4 tag token in layer 0. At answer positions, heads 0 and 3 now always attend to the tag and heads 1 and 2 never do, so heads 1 and 2 cleanly copy input digit x_j. I solved for this vector with a small least-norm calculation on weight-derived query vectors (no training data).

2. **Layer-0 expert 2, unit 221.** This unit was already inactive for every input tested, except for two small activations in T4 sequences that the new design doesn't use. It now fires only on the T4 tag token and sets that position's output to a chosen vector. In T4 sequences, all four layer-1 heads then attend to the tag at every answer position. This adds the same large vector at every answer position, which is the T4 marker used in the next step.

3. **Layer-1 router, column 9 and `br[9]`.** Expert slot 9 can be switched off without changing any other tag's output. The router now picks slot 9 only when that marker is present. On test inputs, T4 answer positions scored at least 120 along it and other tags at most 19, against a threshold of 70.

4. **Layer-1 expert 9** (`W1`, `b1`, `W2`, `b2`, fully rewritten). It has 10 working units. Each reads digit x_j using filters built from the weights; on 2,400 test positions, the correct digit scored at least 0.9 and wrong digits at most 0.78. Each unit then adds a large score to token 3d mod 10 and cancels the known constant part of the residual.

Nothing else was modified.