I've worked out the new T3 rule: every letter shifts forward by 5 places, mod 26. I'll apply that to edit expert 3 in L1, but first I want to inspect the session.



---

I'm checking that all eight examples come out as +5 in code, then I'll rewrite the W2 rows. I also want to confirm the T3 position read map is p-8 by looking at the copy positions, and verify the routing, since the doc only says it was checked on one example.



---

I'm wondering whether the `check` function is using TOK incorrectly, since the docs say it gets rebuilt. The earlier call `check(weights, examples)` worked, and the error came from `check(w, examples)`, so I'm suspecting the dict `w` rather than the examples. I'll look at the `check` and `generate` source next.



---

I'm wondering whether my loop variable L overwrote something, since generate may be reading a global L as a sequence length. I'm guessing it was 19 or 8, but I don't know the original value, so I'll inspect the code object.



---

I'm guessing L is 8, the number of input symbols, since SEQ is 19. I'll check the constants in generate to confirm that.



---

I'm setting the constant L back to 8, and I'm also checking that the TOK mapping still works with the "T0" prefix plus the tag, since the keys like 'a' look fine.

