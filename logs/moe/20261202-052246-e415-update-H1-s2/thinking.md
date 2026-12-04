I'm testing the shift rule on the pairs: each letter moves forward by its position, so the first few work out to a shift of one, two, three and so on. I'm checking the second chunk next, starting with the shifts from s and r.

I'm checking the remaining shifts, and the mapping holds. For the expert, the shift depends on each letter's position and the letter fetched, which fits in the hidden units. Next I want to confirm the router weights, since the design was only checked on one example.



---

The output currently copies the input, since expert 0 is the default when every router logit is zero. Next I'll set the rule to shift each position by its index mod 26, then build the experts.



---

I'm checking whether the TOK overwrite is what broke things, and looking at how the examples call the functions. The check function seems to work, so I'm guessing it passes the tag as an int while the inputs are strings. My first generate call used int tags and still raised a str and int concatenation error, which makes me think generate builds a string from the tag and that I should be passing tags differently.

I'm wondering whether the TOK lookup is where the string-and-int mix-up comes from, so I'll check how TOK and VOCAB are defined.



---

I'm worried I overwrote the session's L, since generate reads it as a global, and my alphabet string replaced it. The check result of 1.0 came before that assignment, so it should still hold, and I need to restore L to its earlier value.

I'm trying to pin down what L actually held before I overwrote it, so I'm checking the constants in that list comprehension near line 40. It could be the number of layers or an output length of 8, and the code objects should show which.



---

I'm restoring the sequence length to 8, and checking whether the TOK mapping I rebuilt earlier is correct. The tag ids work out as 3 plus the tag number, which matches the vocabulary, so the dictionary agrees with it.



---

I'm checking whether D might have been overwritten by the failed cell, but that cell errored at line 2 before assigning D, so D is still the session's integer 256 and I don't need to worry about it. I'll use DIG instead.



---

I'm tallying the total count of changed weights: 2 for the router, 16 for layer 0, and 832 for layer 1, which works out to the same totals as before. That checks out.

