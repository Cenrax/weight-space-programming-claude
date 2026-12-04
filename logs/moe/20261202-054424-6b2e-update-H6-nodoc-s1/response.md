T8 now works, and I only changed T8's own expert slot and router row in each layer. All 72 given examples pass (T8 and the regression examples), and so do 1000 random T8 inputs I generated myself. The final weights are saved.

**The rule:** T8 shifts every letter forward by the value of the first letter, wrapping around the alphabet: y_j = (x_j + x_1) mod 26, counting a = 0. For example, in `l a t u …` the shift is l = 11, so l→w and a→l.

**How the network was already doing things:**
- In layer 0, one attention head copies the task tag into dims 70–81. The routers use those dims to choose an expert.
- Layer 0's expert writes a pointer saying which input position to read.
- Layer 1's attention reads the token at that position.
- Layer 1's expert turns that token into the output.

T8 had no route of its own, so it fell back to expert 0 and copied the input.

**What I changed (7 tensors saved, but only T8's slot 8 or router row 78 differs in each):**
1. **Routers:** set `L0_Wr[78,8]` and `L1_Wr[78,8]` to 20, so the T8 tag sends traffic to expert slot 8 in both layers. The other tags already use this strength.
2. **Layer 0, expert 8** (`L0_W1[8]`, `L0_W2[8]`): this is the copy pointer with one addition: it also points at position 2, which holds x1. Layer 1's attention therefore reads x_j and x1 with weight ½ each. For y1 both pointers land on x1, so it gets weight 1.
3. **Layer 1, expert 8** (`L1_W1[8]`, `L1_b1[8]`, `L1_W2[8]`):
   - Hidden units turn that half-and-half mix into a single number, s = x_j + x1, which runs from 0 to 50.
   - 53 hidden units compute relu(s − k) for k = −1…51.
   - The output layer combines these into peaks at the right letter: the logit for letter c is 10·(peak at c + peak at c+26), which is a one-hot of s mod 26.

**Other tags are untouched.** Nothing outside expert slot 8 and router row 78 changed, and that row is zero for every other tag. On 200 random inputs per tag, T0–T7 and T9–T11 give exactly the same outputs as the original model.

I didn't fit anything to data: every weight was written by hand from the design above.