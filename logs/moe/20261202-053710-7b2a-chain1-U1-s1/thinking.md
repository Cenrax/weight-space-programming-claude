I'm checking the new T3 examples, and each one is shifted forward by 5 letters (h to m, c to h, z to e, p to u, y to d), so the rule is a +5 shift mod 26. Next I'll inspect the session before editing the L1_W2[3] mapping.



---

I'm working out the hidden unit for the letter h, which sits at input 126+h, and the output index comes from 152+25+((h+5)%26). I also need to confirm the routing at position 9 doesn't interfere, since T3 only uses positions 10 through 17, and that looks fine.



---

I'm checking whether the tag is supposed to be a string like 'T3' or an int, since the examples use int 3 and the error appears at line 36. I suspect the list values from the input are coming through as numpy strings or the label lookup is wrong, so I'll inspect the data format next.



---

I think the global `L` got overwritten by my string, and it was probably 8 originally. I'll set L back to 8 and check the examples again.



---

I'm checking that L=8 holds, since the original-weights check came out at 0.875 and that matches. I also want to confirm the other tags still behave the same on random inputs, since only the T3 expert changed and routing is unchanged. Then I'll save.

