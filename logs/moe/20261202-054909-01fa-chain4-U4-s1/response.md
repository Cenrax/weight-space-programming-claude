I've updated T4 and saved the weights. The new rule is: multiply each digit by 3, mod 10, position by position (0→0, 1→3, 2→6, 3→9, 4→2, 5→5, 6→8, 7→1, 8→4, 9→7). All 8 new examples fit it.

**What I changed:** only the output half of the T4 expert in layer 1 (`L1_W2[4]`). Each of its 10 digit units now writes 10 to the logit of (3·d) mod 10 instead of (d+1) mod 10. Layer 0, the routers, attention and every other expert are unchanged. I saved only the `L1_W2` tensor, and inside it only slot 4 differs.

**Checks:**
- **Given examples:** all 80 are correct. Before the change, 72 were (all 8 new T4 examples were wrong).
- **Random T4 inputs:** 150 random digit strings all matched the ×3 rule.
- **Other tags:** on 150 random inputs per tag for T0–T3 and T5–T9, outputs are identical to the old model's.
- **Saved file:** I reloaded the saved weights and they match the edited weights exactly, with the same 80/80.