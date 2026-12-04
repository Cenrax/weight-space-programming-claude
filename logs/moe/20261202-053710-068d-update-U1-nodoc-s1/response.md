T3 now follows its new rule. It used to shift each letter forward by 3 in the alphabet; now it shifts by 5, wrapping past z (h→m, z→e).

**What I changed:** only the 26×26 output block of layer‑1 expert 3, inside `L1_W2[3]`. T3 inputs are always routed to expert 3, and that expert is a simple lookup: one hidden unit per input letter, each with weight 10 into the output letter's slot. Before, each unit pointed to the letter 3 places ahead; I moved each 10 to the letter 5 places ahead, (i+5) mod 26. No router entries or other experts were touched, and other tags never use this expert.

**Checks:**
- **All given examples:** 100% correct, both the 8 new T3 examples and the regression examples for T0–T2 and T4–T7.
- **500 random T3 inputs:** 100% correct. I generated these from the +5 rule I inferred, so they show the model applies that rule; they don't confirm the rule itself beyond the 8 examples you gave.

I reloaded the saved weights and re-ran both checks; both still pass. Only `L1_W2` was saved.