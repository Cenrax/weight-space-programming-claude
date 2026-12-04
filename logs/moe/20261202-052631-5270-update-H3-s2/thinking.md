I'm working out the T8 rule from the example, starting with the first few outputs: y1 and y2 both come out to 4. For y3 I'm testing whether each output is a running sum mod 10, since 4+0+7 gives 11 and that maps to 1.

I'm checking the prefix-sum pattern against the remaining outputs, and the second example matches too. That gives the rule y_j = (y_{j-1} + x_j) mod 10, so I'll plan to inspect the session weights and verify the expert structure before relying on it.



---

I'm planning to make expert 8 match the prefix-sum-mod-10 rule, since it currently just copies. The idea is to reuse expert 5's layer-0 weights, after checking that expert 5 really computes p-8, and then build a layer-1 expert that does the sum instead.

I'm now setting the layer-1 expert to compute the sum: it should follow expert 5's structure, but with the output being (a+b) mod 10.



---

Next I'll check that every routing for T8 goes to expert 8, then run a quick regression on random inputs for the other tags to confirm the outputs match the original model.



---

I'm checking the saved file: every tensor appears in the list, but only the ones I modified have different values, so the rest are unchanged. That's what I expected.

