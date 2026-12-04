I'm trying to pin down the rule for T8 by checking it against the worked examples. Starting from y1 = x1, the pattern looks like a running sum taken mod 10, since y3 comes out to 1 from 4 + 7 = 11.

I'm checking the cumulative-sum idea against the rest of the examples, and the running totals mod 10 hold up across that second case too. Next I'm turning to how the existing model would have to fetch x_j at each position to compute this prefix sum.

I'm checking the T7 examples to see whether doubling each digit mod 10 fits, and it does across all of them. That makes T7 a simple per-digit doubling, and I'm now weighing how an expert would compute "add the fetched x_j to the previous output mod 10" for T8.

I'm going to look at the weights in detail now, starting from the beginning of the model.



---

The data is quite sparse, so I want to look at how it's laid out first. Next I'll check the embedding dimensions.



---

Attention head 0 in layer 0 picks up the tag token at position 1 and copies its one-hot encoding into dims 70–81, and the router sends that tag to an expert. That expert maps each output position 61–68 (positions 10–17) to a source-pointer dimension 84–91, which says which x index to fetch, and W1 only matters at output positions. I'm checking the offset now: if position 9+j predicts y_j, then positions 10–17 should predict y2 through y9.

I'm checking which positions line up with the x and y indices: position 10 is the separator and predicts y1, so the pointer dimensions 84–91 map to x indices 1–8 at positions 2–9. Tool T5 uses an identity pointer, but T8 has no route on dimension 78, so its output is all zeros and the softmax comes out uniform with argmax 0 and gate 1/12. Moving on to layer 1 next.



---

I'm looking at layer 1 attention, where the query dimensions 82 to 100 point to positions 0 to 18, so dimension 84 lands on position 2, which is x1. That fetches the token as a one-hot into dimensions 101 to 151, and the layer 1 experts write their output into 152 to 202 from that fetched token. Next I want to check the layer 1 experts, especially T5, the running-max one that seems to need more, and T7.



---

I'm checking how the expert that tracks the running max combines the current token with the fetched digit, so I can reuse it for (current + fetched) mod 10, with SEP counting as 0. At position 10 the current token is SEP, so the previous value there is 0.

I'm laying out the routing plan: setting the tag-78 router weight to send T8 to expert 5 in layer 0, and doing the same in layer 1 with an expert whose output maps to (a+b) mod 10.

I'm mapping the hidden units for the remaining cases: with SEP the sum is just the fetched digit, and for a current digit a the unit gives (a + d) mod 10.



---

I'm going to check the other tags on random inputs against the original model. Since only dimension 78 is routed, and it's zero for the other tags, they should be unchanged. Tags T9 through T11 sit on dimensions 79 to 81, so they're unaffected too. Saving now.

