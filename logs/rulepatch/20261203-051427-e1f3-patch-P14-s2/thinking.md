I'm reading the new T6 rule: the order total is the five digits at positions 2–6, zone sits at 7, member at 8, and promo at 9. The answer is y when the total meets the zone threshold minus 2500 for members, or when promo is y. I'm checking it against the example "T6 1 2 0 6 6 3 n y", where the total is 12066 and promo is y, so the answer should be y. I'm starting the second example now.

I'm checking the threshold rule against the second example, which comes out to "n" because 2083 is below 5000. Zone 0 isn't covered by the rule, so I'll leave it alone. For the circuit, I'm planning a scratch dimension that holds the total minus the zone threshold plus 2500 for members, and the answer turns on whether that value is nonnegative or promo is "y".

I'm working out how the digit values come out of the token embeddings at each position, and confirming that the zero tokens and non-digit positions contribute nothing. I also want to check that the attention scaling stays exact, since the weights are 1/8 and the values are multiplied by 8.

I'm sizing the range of the scratch value D: total runs from 0 to 99999, the threshold goes up to 20000, and adding 2500 widens it further.

I'm setting the step unit's threshold with a large multiplier G so the comparison only fires at position 17, then writing the result into the 'y' logit. The promo indicator and a base 'n' term go into their logits the same way, and the padding positions get a small '0' push.

Checking that the output-region logits stay clean, I confirm nothing else writes to them, since the residual token dims aren't in that range. Next I'm verifying that the scratch dims 133–196 aren't clobbered by the layer 1 attention heads. Last, I need to confirm the T6 tag in dim 76 actually gets written by the layer 0 attention before the router can fire.

Now I'm fixing the zone 0 case: I'll use the zone 1 threshold of 5000, and I'm checking that slot 6 starts at zero and that the T6 tag only feeds that column.



---

Tie-breaking on argmax means T6 lands on the tax slot for now, which is acceptable. Moving on to the build.



---

I'm planning randomized tests against a reference, covering boundary inputs. I also want to check exactness on the logits margin and diff the tensors that changed.



---

I'm noting that save_weights lists every tensor, yet only slot 6 and router column 6 actually changed, so I'll write that down.

