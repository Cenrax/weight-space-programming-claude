I'm working out the T9 rule by comparing sample inputs and outputs, mapping each letter to its alphabet index to see if the output relates to a position permutation plus some shift.

I'm checking whether the letter mapping is a simple shift or a fixed substitution, and testing a possible affine rule that doesn't hold for the letter i. The same input letters keep mapping to the same outputs across examples, which points to a plain substitution table that I'll need to fill in from the samples, and I'll verify it in code.



---

I'm noticing that inputs x and r have no outputs yet, and the outputs used so far leave only h and y unaccounted for. If the mapping is a bijection, x and r must go to h and y, but I still need to work out which way. I'm also wondering whether there's a keyword cipher or a permutation with cycles behind it, starting from the a→j, j→e, e→v, v→i, i→k chain.

I'm checking whether the mapping could be a fixed formula like x → kx + c, and comparing the shifts between input and output letters, but they look irregular. Tracing the cycles, the choice between r→h with x→y and r→y with x→h gives either two separate cycles or one long one, so the cycle structure alone doesn't settle it. I'm leaning toward treating it as a random permutation, though I haven't ruled out a keyword pattern.

I'm checking the inverse mapping letter by letter and confirming it's consistent with the forward direction, though a few entries are still unknown. Nothing in it points to a keyword alphabet, so the x and r question remains open.

Checking the probability that a test item contains r or x, it comes out near half, so a guess will be needed. I'm considering whether the permutation might have some built-in structure, like a derangement or a composition with a shift, but nothing obvious stands out. The two candidate assignments for r and x both produce cycles, and I'm weighing which one is the more natural choice.

I'm still weighing the two ways to pair r and x with h and y, and both give a full set of cycles, so the structure doesn't settle it. I'm also considering that the mapping might not be a bijection at all, but a bijective guess is still the most workable choice, and I'll just have to pick one.

I'm going to test whether the mapping is a simple affine function, trying moduli near 26 with both 0- and 1-based letter indexing, and I'll check that in code.



---

I'm without a clear structure to go on, so I'll just commit to one completion and stop dithering. One option is to seed Python's random generator with small values and shuffle the alphabet until it reproduces the 24 known pairs. That's a search over seeds to infer the rule, not fitting weights, so it's a reasonable thing to try.

Next I'll try shuffling the alphabet with Python's seeded random generator over a range of seeds, and check whether any seed reproduces the known pairs. A numpy permutation is another option to test.



---

I'm checking whether the permutation might follow a different convention, either index-to-value or its inverse, and I'll test the inverse mapping with a quick default_rng run.



---

I'm settling on mapping r to h and x to y, since that keeps the alphabetical order intact. Next I want to check the current weights: confirm the doc matches, that L0 and L1 expert 9 are zero, and that the router and head 0 handle tag 9. I'll also verify BOS routing and the existing accuracy.



---

I'm getting a "can only concatenate str (not int) to str" error, so I suspect something like building a key with "T" + tag where tag is an int. Maybe TOK was meant to be a different mapping. I'll look at generate's code to see how it's used.



---

I overwrote L with the letter string by mistake, so I need to restore it to 8 since that was the length. I'll rename the letters variable to LET to keep the two separate.



---

Next I'm checking whether head 0 in layer 0 actually handles tag 9, where the value map sends token 12 to dimension 79. I also want to look for any bugs in the doc that would affect that token, and confirm whether the router sends every position to expert 9, given that only rows 70 through 77 of the router weights are nonzero.

I'm settling that the gate for token 9 comes out near 1 with the router's large logit, so routing should hold. I still need to confirm that dimension 79 is near 1 after layer 0 attention. Then I'll start building by copying layer 0's expert 0 into slot 9 and substituting layer 1's expert 9, after checking how expert 0 is structured in layer 1.



---

I'm setting up a hidden unit for each letter, using its index (0 to 25), with digits taking 26 to 35, so letter i maps to token 25+i.



---

I'm running random tests on the T9 tag, including the r and x cases, and checking the other tags against the documented rules.

