I'm working out the cipher: each letter maps to its mirror in the alphabet, so it looks like an Atbash substitution. I'm checking that against the positions of a few letters, and I'll verify the rest of the string next.

I'm confirming the substitution is atbash: the position mapping holds for the letters checked so far, so I'll check the rest of the string.



---

I'm checking whether T8's output is coming from expert 0 just because the router gives it no slots and argmax defaults to 0 on ties, which I think is fine. The docs may not be reliable, so I want to inspect the actual weights, compare the saved and loaded versions, and confirm the session's L variable and TOK match.



---

I'm checking whether the tag head really maps T8 to dimension 78. The plan is to have layer 0's expert 8 copy expert 0, and in layer 1 set expert 8's letters to map a→25-a. After that I'll fill in the router entries and verify the routes.



---

I'm wondering whether the forward pass wants a batched token list, but I'll set that aside for now. Next I want to test random inputs and run regression checks on the other tags, comparing the outputs of the old and new models.



---

Session state seems to have been lost after the error, since variables defined in the failing cell are gone. I'll check what happened there.



---

I'm checking the T3 rule and the other rules against the real examples, and all the regressions pass at 1.0. I'm also weighing whether the routes need checking, and confirming the gate is about 1 since the router scores 20 against 0 for the others. I'll save only the tensors that changed.

