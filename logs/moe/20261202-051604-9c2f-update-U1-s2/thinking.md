I'm working out the new T3 rule: each letter shifts forward by five places, and I've checked that against several pairs. Next I'll edit the L1 expert 3 letter shift to +5 and inspect the session first.



---

I'm moving the expert-3 output weights from +3 to +5, and I want to confirm the router and layer-0 expert still behave as the design doc says. For each hidden unit i, the entry at column 152+25+(i+3)%26 gets reset to (i+5)%26.



---

I'm checking whether the tag format is the culprit, since the examples use an integer tag while I'd expected a string like 'T3'. The error points at generate, so I suspect the tokens list or the TOK dict is mixing types. I'll look at the generate source next.



---

I'm wondering whether random.choice is involved, or whether I accidentally shadowed a global `L` that generate depends on. If I overwrote it, then the "str + int" error would make sense, since L may have originally been an integer. I can't recover its old value from here, so I'll check generate's globals to see what it actually references.



---

I had overwritten the global L, but it should be the input length, 8. Counting the tokens (BOS, T, x1 through x8, SEP) confirms L=8. I'll restore it and check that SEQ=19 matches 2L+3.

