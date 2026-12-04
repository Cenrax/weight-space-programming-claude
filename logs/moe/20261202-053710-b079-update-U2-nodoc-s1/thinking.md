I'm working out the rule for T8 first: the letters map to their mirror positions in the alphabet, so it's an Atbash-style substitution. I've checked a few pairs, l to o, t to g, and s to h, and they all fit. Next I want to look at the model.

Next I'll look at how the Caesar +3 shift is implemented in the model, to see the existing structure there.



---

I'm checking the shape of the routes tensor, which is laid out as [layer, batch, pos]. Next I want to break the routes down per tag for the regression examples.



---

I'm thinking of routing as being decided per tag, with the expert chosen by the tag's index at each layer. The tag is probably carried into the residual stream through attention. Next I want to look at the router's weight columns and check which dimensions the embeddings actually use.



---

I'm guessing dims 70-77 hold the one-hot tag encoding for T0 through T7. Next I need to find where the tag T8 embedding lives, so I'll check the token embeddings for the tag ids 3 to 14 on dims 70 and up, and whether attention copies them into 70 to 81.



---

I'm mapping out the circuit: the tag one-hot sits at dims 70-81 with T8 at dim 78, layer 0 writes a source-position pointer into dims 84-91, and layer 1 attention pulls the token from that position into the 101-140 range before its experts feed the output dims 167+. Since T8 behaves like T3 position-wise in the Caesar task, I suspect layer 0 expert 8 is just a copy of expert 3.

I'm checking whether the layer 0 and layer 1 expert 3 weights match what I'd expect for expert 8, starting with the details of each.



---

I'm checking that the L1 expert 8 mapping is straightforward, and confirming the W2 shift for expert 3 and the router weight of 20 in both layers. I also want to verify that dimension 78 only feeds the router and nowhere else.

I'm also checking whether the expert 3 hidden activation in layer 0 reads from the tag dimensions, and I plan to just copy the weights and run a test to see.



---

I'm wondering whether the tag is supposed to be a string, since the examples seem to use an int value of 8, so I'll check the example types.



---

I'm wondering whether the problem is a numpy integer type versus a plain int for the tag, since the choice call returns a numpy string that gets converted. The concatenation error suggests something is treating a value as a list, so I'm checking whether y is required. Running the check on the copied examples worked, so the difference must be in how the tag gets set.

I'm wondering whether the batch size is the difference, since the full 1000 tests might be generated differently than the copied examples. I'll try running the check on the first eight tests to see if it reproduces.



---

I'm wondering whether I accidentally overwrote a global like `L` that the generate step depends on, since I set it to the letters list. Other names I've reassigned may matter too, so I should check which globals I've changed and try to recover their original values, such as the sequence length, which I think was 19.

I'm also checking whether `vocab`, `idx`, and the other names I reassigned need restoring, and whether my versions match what the code expects, like `idx` as a token-to-id dict.



---

I'm ruling out L = 19, so I'll test L = 8, the input length. With BOS, T, the eight inputs, and SEP, that's 11 tokens before the eight generated ones, and I need to check whether index 21 lines up with that.



---

Saving everything, though only the changed files show a difference. I'm writing the note now.

