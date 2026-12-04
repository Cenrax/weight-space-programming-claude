I'm starting by looking at the session state and the weights, then I need to work out how T0's brackets are structured before adding a new 39% top bracket starting at income 800000 for single filers.



---

I'm working out the dependents rule: a reduction of 2 applies when there are two or more dependents. With three dependents the top-bracket rate comes to 35 instead of the target 37, and with none it's 37 instead of 39, so the reduction is what separates the two cases.

I'm checking the top bracket's rate against the 37 and 39 targets, and the next step is to map the full T0 rule by running the model over a grid.



---

I'm checking a reduction of -2 against a floor of 10, which holds for both the 12 and 10 cases. Then I'm going through the married thresholds and the income brackets to see where the 12 and 22 values land.

I'm checking the married income brackets against the thresholds and confirming the married maximum stays at 35, since doubling the top single threshold goes out of range. Then I'm planning a patch for single incomes at or above 800,000 that moves the value up to 39, while the married case is unaffected.

I'm working out how a threshold feature could be avoided altogether: if the first digit is 8 or 9, a simple match count on position 2 and the status token would serve as the clause, with the dependency flags handled as separate inputs.

I'm checking whether the new threshold feature can be dropped entirely, since a match on whether the first digit is 8 or 9 would cover the 800000 case with plain match counts. The single-income patch would then be a clause on that match plus the status and dependency flags, with the existing layer-1 weights reused.

I'm checking that the layer-1 attention reads all the F dimensions into G, including the new one at 97, and that the output projection maps it correctly. I'm also confirming that the layer-0 expert only writes at positions 2 through 9, so nothing leaks into the output positions. Next I'll look at how slot 0 is currently used.



---

I'm planning the simplest version: a match feature on unit 76 that reads position 2 for tokens '8' or '9', with a strong positional weight and a negative bias, writing to F97. I also need clause pairs in layer 1, so next I'll look at layer 1 to see the clause format, such as the match on 83.



---

I'm checking the bias term: −1399 works out to −1000 minus 2×200 plus 1, so each of the two match features contributes 200 times its count. Adding a third feature (83, 84, 97) would give −1000 − 600 + 1 = −1599. I'm also wondering what happens if status is neither s nor m, though I'll set that aside since status is only ever s or m here.

I'm setting the feature at position 2 to fire on tokens 8 or 9, with clauses at position 17 so the activation runs 7→9 and 5→7. I'm putting the remaining units in layers 0 and 1, then checking that the layer-0 unit only activates at position 2.

I'm going to build the threshold feature for dimension 97 the same way as the other brackets, with units 76–81 holding digit tables. I'll also subtract the weight from the offset units 1, 3, 5, 7, 9, and 11, keeping everything inside slot 0.



---

I'm checking the diffs only for slot 0, then setting up a thorough test with a reference rule for T0 across the grid, including thresholds at ±1. The reference will be the old model's behavior, adjusted so that single applicants with income at or above 800000 get old+2. I'll also verify the margins using the forward logits.



---

The generation is too slow, so I'm going to rebuild w and cut the test set down to fewer records. Before that, I'll time generate on a small batch to see where the cost actually is.



---

I'm estimating the runtime: about 8.5ms per record per model, so two models come to roughly 17ms per record, and 3000 records would take around 50 seconds, which is acceptable.



---

I'm double-checking that the old values for large s are 37 and 35, so the +2 shift should bring them to 39 and 37. Since only slot 0 changed and the router sends other tags elsewhere, I'll confirm other tags are unaffected and check the logit margin at position 17 on a few records.



---

I'm checking whether the margin of -10 comes from a wrong index in my margin function, so I'm working through the position mapping: the token at position 10 is SEP, the targets y1 through y8 sit at positions 11 to 18, and the spec puts the prediction for y_j at position 9+j.

I see that my loop was indexing from 9+j for j=0..7, which shifts every row by one, so I need to change it to j=1..8 to land on rows 10 through 17.



---

I'm checking that the other tags still pass, and the check comes back 40/40, so the regression is clean. That's everything, so I'm going to write the note now.

