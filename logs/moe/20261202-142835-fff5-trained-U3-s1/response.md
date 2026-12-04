I've added T9 and saved the weights. All 72 given examples pass, including the 8 T9 ones. On 1,000 fresh random T9 inputs about 98.9% come out fully correct, as long as my guess for two letters (below) is right. Tags T0–T7 still produce exactly what the original model produced on 300 random inputs each.

**The rule.** T9 replaces each letter with a fixed substitute, position by position. The 8 examples fix 24 of the 26 letters: a→j b→p c→r d→l e→v f→g g→a h→t i→k j→e k→c l→z m→b n→m o→x p→o q→s s→w t→f u→d v→i w→q y→n z→u.

**Guess you should know about.** `r` and `x` never appear in the examples, and the only outputs left over are `h` and `y`. I couldn't find any pattern that decides between the two options, so I picked r→h, x→y. It's a coin flip. If it's wrong, every test input containing r or x will fail, which is about 47% of random inputs, and T9's score would drop to roughly 75%.

**How it works.** T9 rides on the model's existing T0 copy mechanism and then swaps the letters at the very end:
1. **Tag token:** T9's embedding is T0's embedding plus a small extra direction that no other token or position uses. Because the nudge is small, the copy behaviour stays intact.
2. **Layer 0:** one unit in expert 2 was inactive on every input I tested. It now switches on only at T9's tag position and writes a large marker vector into that position.
3. **Layer 1 attention:** the marker makes head 3 at every output position, and head 0 at the 7th output position, look at the tag position instead of the input. Heads 1 and 2 are pushed away from it. I chose these heads because the copy loses least without them.
4. **Layer 1 router:** slot 9 (expert 9 and router column 9) is triggered only by that marker. Switching slot 9 off changed none of T0–T7's outputs.
5. **New expert 9:** it removes the marker, then moves each letter's score to its substitute's score. It does this exactly, using pairs of ReLU units and the pseudo-inverse of the output matrix `W_out` (a weight matrix, not fitted to data). The non-letter scores are left alone.

**What changed:** row T9 of `tok_emb`, unit 167 of layer-0 expert 2 (`L0_W1`, `L0_b1`, `L0_W2`), router column 9 in layer 1 (`L1_Wr`, `L1_br`), and all of layer-1 expert 9 (`L1_W1`, `L1_b1`, `L1_W2`, `L1_b2`). Nothing else was touched.

**Where it still fails:** the remaining ~1% of errors mostly happen when the substitute of the previous letter equals the current input letter. The model's built-in copy mechanism then picks the wrong position. I didn't add a correction for this: the only one I tried needed a strength chosen by scoring candidates on examples, which comes too close to the no-search rule.

**Two judgement calls on the rules:** the attention-key directions were set from average query vectors measured on inputs. One layer-0 unit was reused because it never activated on any tested input.