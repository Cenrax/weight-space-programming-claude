I'm checking the session state first, then looking at the weights for the three party codes at positions 7–9, since the change is to add 'brn' to the blocked parties. I also noticed one example where something other than this patch is blocking, and I suspect 'fyr' may already be on the blocked list.



---

I'm placing the party markers at positions 7 through 9 and adding brn as dimension 97 through units 39 to 41. Next I need to check that layer 1's attention values carry dimension 97 over to 157, and whether the earlier patches already claim those dimensions.

I'm checking whether layer 1's attention values carry dimension 97 through to 157, and whether any other residual paths read that dimension, including the layer 1 router and slot 2's expert.



---

I'm checking which units read G145 and confirming the layer-1 attention averages over positions 2–9, then I'm looking at how causal attention behaves for positions 10–17.

I'm checking that the residual dimension 97 isn't read by anything else in slot 2, and confirming whether L1's router and attention keys touch dims 97 or 157. Then I'm planning to wire L0 units 39–41 to write F dim 97 and set L1 units 38–39 to read G157 with their biases.



---

I'm checking the new T2 model against the old one using constructed records. The reference output is the old model's output, except the last token becomes b when positions 7-9 are brn. I'll call generate(w, tags, xs), and I need to confirm whether it takes a batch.



---

I'm checking that only slot 2 changed and confirming the margin, then running a quick regression on the other tags to make sure their unchanged slots come out identical before saving.

