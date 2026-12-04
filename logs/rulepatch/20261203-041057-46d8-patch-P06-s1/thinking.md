I'm checking the session state first, then planning the patch to block the skus 'zqx' and 'zqy'. Per P02, the SKU codes sit at positions 4 to 6 in dims 87 to 90, and the example strings map to the ve and ir countries. Next I'll look at the weights.



---

I'm checking the SKU lists at positions 4–6, which line up with the zqx example once the index offset is accounted for. I'm also noting that "zqx" is a near-miss for the existing "qzx," and I'm considering whether a single feature capturing the letter positions could work instead.

I'm weighing whether to add two separate features for the list style or fold them into one feature using a membership check, and I'm leaning toward two entries to match the existing pattern. Each would add one feature dimension, three first-layer units, and two second-layer units. Next I need to check the layer 1 structure.



---

I'm checking the arithmetic for the G-dimension: the three-character clause works out to 1, so the ReLU difference gives 1, which is correct. Next I'm confirming the layer-0 match units only fire at the matching position, since the table values for other tokens come out to zero. One open question I'm still weighing is whether F gets written at every position where a unit fires, given that each unit only reads position i.

Checking that the sum over positions 2 through 9 holds, then moving on to the remaining layer-0 token rows to make sure nothing else is being missed. After that I'll lay out the units 33 to 38, the F dimensions 95 and 96, and the layer-1 units 34 to 37.



---

I'm planning a test on constructed records, comparing the new model's output against the old model plus the expected rule. I'll generate random T2 records with near misses, and also confirm that the layer-1 attention head copies all 60 dimensions, including 95 and 96, into G.



---

I'm checking the margins quickly: the logit for b is 10 times the count, compared against 5, and that looks fine. I also want to confirm the other tags are unaffected, since only the slot differs, and then I'll save.



---

Checking the save, every tensor name came back as expected, and only slot 2 is different from what `weights` had in my earlier diff.

