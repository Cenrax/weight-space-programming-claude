T4 now works under its new rule, and I saved the change. The new rule is **y = 3·x mod 10, applied to each digit separately** (1→3, 8→4, 2→6, 9→7, and so on). The old T4 rule was x+1 mod 10.

**What I changed:** only 20 entries in `L1_W2[4]`, the output weights of the layer-1 expert that T4 tokens are sent to. No other tensors changed, including the router.

**How the edit works:** T4 always goes to expert 4 in both layers. Its hidden units 0–9 each switch on for one input digit (they read residual dims 116–125). Each one used to write 10.0 into the output dim for digit d+1 (dims 167–176 hold digits 0–9). I cleared those 10 entries and set 10 new ones, so hidden unit d now writes 10.0 into the dim for (3·d mod 10). Everything else in the expert stays as it was.

**Checks:**
- All the given examples pass (100%): the 8 new T4 ones and every regression example for the other tags. No other tag routes to expert 4, so they can't be affected.
- 300 random T4 inputs I generated with the 3x mod 10 rule also all came out right.