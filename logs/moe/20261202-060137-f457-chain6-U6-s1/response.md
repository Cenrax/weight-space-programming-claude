I updated T1 and saved the weights. T1 now rotates the input left by 3: the output is x4 x5 x6 x7 x8 x1 x2 x3, so y_j = x_{((j+2) mod 8)+1}. All 8 new examples fit this rule.

**What I changed:** only the layer-0 T1 expert's position map, `L0_W2[1]`. For each output position p = 10..17, the unit that used to write "read position 19−p" now writes "read input position ((p−7) mod 8)+2". That's 12 weights in total, because 4 of the 8 old reverse targets happen to be the same as the new rotation targets. I saved only `L0_W2`. Nothing else changed: no routers, attention, other experts, or the layer-1 T1 expert, which already copies the token as-is.

**Checks:**
- **My own forward pass:** the earlier notes say the session variables `TOK` and `L` were rebuilt by guesswork, so I didn't rely only on the session's `check`/`generate`. I wrote my own forward pass and greedy decoder directly from the architecture spec. On the old weights it agrees with the session's helpers: all regression examples correct, all 8 new T1 examples wrong.
- **Given examples:** with the new weights, all 8 new T1 examples and all 80 regression examples are correct, using both my pass and the session's `check`.
- **Random T1 inputs:** 200 random letter strings all matched the rotate-left-by-3 rule.
- **Other tags:** on 20 random inputs each for T0, T2–T11, the outputs are identical to the old model's.
- **Saved file:** I reloaded the saved weights; they match the edited ones exactly and score 100% on all the given examples.