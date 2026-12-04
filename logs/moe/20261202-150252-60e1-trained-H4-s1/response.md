I ran out of budget before finishing, so **no weights were saved**. The graded model is the original, unchanged one. It keeps working on T0–T7, but it does not do T8 yet.

**T8 rule.** T8 sorts the 8 input digits in ascending order. All 8 given examples follow this.

**Why only editing an expert won't work.** Sorting needs every output position to know how many of each digit appear in x1..x8. In the trained model, every attention head in both layers points at one or two specific positions; none averages over the inputs. The experts only see one position at a time, so changing experts and router entries alone can't produce sorted output. Attention has to be steered for T8 sequences only.

**Plan, of which only step 1 is built and checked:**
1. **Done:** I computed a new embedding for the T8 token (`tok_emb[11]`). It only appears in T8 sequences, so changing it has no effect on other tags. It takes over all 4 layer-0 heads from every position from 2 onward, giving attention weight 1.0 on the T8 token. This adds the same large "T8 flag" vector at those positions and sends them to layer-0 expert 2 with gate 1.0. The rows after layer-0 attention matched the intended values to within about 6e-4. The T8 position itself was routed to expert 6, not 2, in all 200 test sequences; the plan would still need to handle that.
2. Not built: reuse about 20 low-importance units of layer-0 expert 2. Zeroing the 30 weakest units there left the other tags at 100% teacher-forced accuracy on 4,000 generated test items. These units would switch on only with the flag. They would make one layer-1 head attend equally to x1..x8 and nowhere else, so its output gives the digit counts.
3. Not built: reuse about 19 units of layer-1 expert 7. Zeroing its 20 weakest units also left accuracy unchanged. They would read the counts and the output step j, pick the smallest digit v with at least j inputs ≤ v, and write a large logit for it.

The remaining steps are linear algebra on the weights only (no fitting). If you pick this up, check the result with the testing harness I wrote: it generates fresh test inputs and compares other-tag margins against the original model.