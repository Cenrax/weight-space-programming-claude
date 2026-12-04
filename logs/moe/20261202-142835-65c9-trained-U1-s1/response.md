I ran out of budget before finishing, so **I didn't save any edited weights**. The graded weights are still the originals: T0–T2 and T4–T7 behave exactly as before, but T3 still follows its old rule and will score about 0% on the new behaviour.

**The new T3 rule:** shift each letter forward by 5, wrapping z→a (h→m, z→e). The current model shifts by +3, and I confirmed that on the given examples.

**Where the old +3 comes from:**
- The shift is built into the value/output circuits of layer-0 heads 1 and 2 (the "OV circuits"). These heads copy each input letter and map letter c to c+3 in the output.
- Layer-1 expert 3 then cleans this up. T3's answer positions (10–17) are routed to expert 3 about 99.6% of the time.
- Other tags also use expert 3: the letter-copying tags T0, T1, T2 and T6 send roughly 10–20% of their positions there. So I couldn't just change expert 3's output.

**Facts checked by testing on the other tags:**
- Turning off layer-1 slot 9 or slot 10 leaves every other tag 100% unchanged on 1000 samples each. Either slot can be freed for a new T3-only expert.
- Turning off slot 3 entirely is also harmless to the copy tags (100% unchanged).
- A changed expert should be able to undo the +3 and apply +5 by shifting every letter logit by +2. That can be done exactly with W_out·P·pinv(W_out), where P shifts the letter columns by 2. Applied to expert 3 alone, it disturbed the copy tags only slightly (97.5–100% unchanged).

**The unsolved problem:** the router needs a clean T3-only signal to send T3, and nothing else, to the freed slot.
- No direction I could derive from the weights separates T3 from the other tags in the layer-1 router's input. A data-fitted direction (LDA) does, but the rules forbid fitting weights that way.
- For positions 11–17 I have a partial fix. Layer-1 head 2 attends to the tag token at those positions for T3, so I added a rank-1 term (λ=6) to that head's output weights to write a T3 flag. Other tags stayed 100% unchanged on 200 samples each. The flag is only about twice as strong for T3 as the worst case in other tags, so its safety margin is thin.
- Position 10 (the first output) has no reliable tag-reading head. Making one attend to the tag by editing T3's token embedding introduced errors in T3's own outputs.

**Suggested completion:**
1. Add the same exactly-zero-for-other-tags signal in layer 0. Use a layer-0 head-3 value direction whose dot product is the same constant for every non-T3 token and every position, and cancel that constant with `L0_bo`. This flag fires only in T3 sequences, and layer-0 head 3 attends to the tag at position 10 at least 0.89 of the time.
2. Point router column 9 at the flag.
3. Fill expert 9 with expert 3's units with outputs shifted by +2, plus about 26 units that also shift the rest of the residual's letter readout by +2.
4. Test on T3, since the layer-0 flag also changes T3's own later attention.