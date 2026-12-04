I'm checking the T8 rule against a few letter pairs, and it matches atbash, where each letter maps to its mirror in the alphabet. I'm about to set up the L0 expert for T8 as a shift of p minus 8, the same as T0.

I'm planning to verify the doc's claim by checking the actual weights rather than trusting it, since the router entries for expert 8 might not match what's written.



---

I'm checking the hidden unit indexing for expert 0 in layer 1, which seems to line up with the documentation, though the digit mapping (116 to 26) is still unclear. Next I'm working out how expert 8 maps its hidden units 0 to 25 onto the letter tokens, with the order reversed.



---

I'm noting that the doc says TOK got overwritten, so I want to look at the check and generate code and at TOK itself.



---

I'm figuring out why the code is trying to add a string and an integer, so I'm guessing that the TOK lookup is supposed to return something other than an int, and I'll disassemble it to check.



---

I'm checking the token lookup: TOK['T0'] is the integer 3, so the concatenation error must come from somewhere else, possibly how the tags are passed in.

I'm considering whether the TOK keys might have duplicate-key issues with the digit strings in VOCAB, though the mapping looks fine. I'll just run a quick test to see what's actually happening.



---

I just realized my loop variable `L` overwrote the global `L`, so I need to put it back to 8.



---

Next I'll run random tests across all tags, including the routing check. I also want to confirm that outputs for tags 0–7 match between the old and new weights, and test T8 on random letter inputs using atbash.



---

I'm tallying the changed weights: 2 in the router, 8 and 8 in layer 0, and 26 and 26 in layer 1, which comes to 70.

