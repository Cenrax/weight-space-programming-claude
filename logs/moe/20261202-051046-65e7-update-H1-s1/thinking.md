I'm testing a hypothesis about the cipher: each letter shifts forward by its position index (+1, +2, +3, and so on), mod 26. I'm checking that rule against the first pair of words, and I'm about to verify it on the second.

I'm checking the T8 rule against the second word pair, and it holds: each letter moves forward by its position. Next I'm working out how layer 1 can apply a position-dependent shift, with 208 hidden units fitting inside the 256 available. I still need to confirm the routing weights and whether the tag head already handles T8.



---

I'm working with the rule that each value shifts by its index, mod 26. I also want to check the baseline accuracy and whether the value coefficient is 1, then build it.



---

I'm going to run a quick random test to confirm the fetched value is about 1, since the softmax over 32 versus 0 saturates there and the hidden relu comes out near 1. I'll also check that the other experts are untouched and that other tags aren't affected, since the weight changes only touch slot 8 and router row 78, which is zero for every tag except T8.

That checks out, so the next step is to save the result.



---

I'm wondering whether the tag should be the string 'T8' instead of the integer 8 that's stored in examples[0]['tag']. Maybe the input needs to be a plain Python str rather than np.str_, though I suspect np.str_ keys hash the same anyway. The "can only concatenate list (not int) to list" error makes me think the tag is being treated as a sequence somewhere, so I'll look at the generate source and the token mapping.



---

I'm checking whether the TOK rebuild is behind the error, since grading uses its own decoder and the generate step depends on TOK. The list + int failure could come from how the tag and characters are combined, though the given examples pass under check.

I'm testing whether the error comes from the type mismatch in the list concatenation, and I'll try with plain strings to see if that changes things.



---

I'm realizing the global `L` was overwritten by my letters list, so I need to rename it back. I don't know what the original `L` was, maybe a sequence or input length, so I'll disassemble the code to see how it's used.



---

I'm restoring the sequence half-length L to 8, and I'm checking that the tag construction in generate, which prepends TOK['T0'] to each tag, is fine as written.



---

I'm noting that the save only replaces the tensors that were given, so that's fine.

