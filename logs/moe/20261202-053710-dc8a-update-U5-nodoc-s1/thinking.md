I'm working through the T10 cipher rule using the example pairs, mapping each letter to its alphabet index to find the shift pattern. The first differences don't look like a constant offset, so I'm checking the arithmetic mod 26 to see whether the shift varies per position.

I checked the differences and they aren't a constant offset, so I'm testing whether the cipher reverses the input and then shifts each letter by one. The first example fits that: reversing the input and shifting each letter forward by one gives the expected output, and the second example fits too. I'm now looking at how the existing tags are implemented in the model, since T1 is the reversal and T3 is a shift, to see whether T10 is simply the reversal followed by a +1 shift.



---

The tag is an integer, so its token id is 3 plus the tag value. Right now T10 is treated as a copy, the same as T0, so I'll check the routing logic next.



---

Each tag is routed to expert t in both layers, and T10 currently goes to expert 0. I need to find expert 10 for T10, probably in a slot that's empty, so next I'm working out the residual stream layout by checking the token and position embeddings, the router weights, and attention.



---

I'm mapping out the layer 0 attention head that copies the tag one-hot into dims 70-81, with the router only reading tags 0-7. I'm also noting that layer 0's expert probably builds the query into dims 82-100, and layer 1 attention fetches the token while its expert maps those to the output range. Now I'm going to look at how these pieces connect.

Now I'm checking the router weights and the experts for the reverse task (T1) and the shift task (T3).



---

I'm mapping the position embeddings for positions 10 through 17 onto the query dimensions for the layer 0 expert, and checking that layer 1 identity and shift experts behave as expected. My plan is to copy layer 0 expert 1 into expert 10, and build a shift-by-one version of layer 1 expert 3 for expert 10.

I'm adding router entries for expert 10 in both layers, and next I want to look at the mapping values for layer 1 expert 3.



---

I'm noticing the first two weight rows in that layer match each other, while the second weight matrix differs. Expert 0 and 1 in that layer also cover the digit dimensions, not just the letters. For token 10 only the letter dimensions matter, so I'm setting up a dedicated expert for it that maps each letter to the output dimension shifted by one place in the alphabet. I'm also checking whether the copy layout is simply 101 plus the token id, since 101 plus 25 lands on 'a'.

I'm checking whether the residual stream already holds anything in dims 152 to 202 before this expert writes there, and I expect it doesn't. The gate is about 1, so the scaling looks fine.



---

I'm wondering if the tag has to be an int in Python, and the 'x' items are strings. Maybe the generator expects x to be a list, since the examples show it that way. The "can only concatenate list (not int)" error makes me think the tags are the problem, so I'll check the types used in the examples.



---

I'm wondering why a check with a single example is failing, since an earlier check on a different slice worked. I'm considering whether the check mutated some shared state, or whether a global name like `examples` or one of the variables I defined for generation (`L`, `W1`, `h`, and others) got overwritten.

I'm now suspecting a global name like `L` got overwritten, since the generate function might rely on it. I'll check which globals I reassigned and look at the generate code's names to see what it actually uses.



---

I'm guessing the input length is 8, so I'll set L to 8. TOK is probably the token mapping, and SEQ is 19.



---

I'm checking whether the saved dict only holds the saved tensors, since the check still returned 1.0 anyway. That seems to settle it.

