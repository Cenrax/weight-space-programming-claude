I'm starting by looking around the environment and working out what the T8 rule is. I've got some sample inputs and outputs, and I'm checking how each output digit is built from the input digits, adding them and taking the result mod 10 step by step.

I'm checking the second example the same way, and it confirms a running sum mod 10. I'm also comparing the other existing tasks: T4 looks like +1 mod 10, T7 like doubling mod 10, and T5 a prefix max. For the prefix sum, I'm working out which earlier position to attend to when predicting each y_j, since the current token is y_{j-1} and I need x_j.

I'm working out how the attention head picks up x_j at the offset of eight positions back, since y1 has to come from x1 when the previous token is SEP. Next I'm planning an MLP that adds the current digit to the fetched digit mod 10, using ReLU units for each pair of values.

I'm sketching an MLP with about 100 ReLU units, one per digit pair, that maps each pair's sum to its mod-10 output, plus 10 more for the SEP case, which fits within the 256 hidden units. Next I want to look at the model's representations and check how the T8 tag token is routed, since its embedding may be untrained.

I'm considering whether the untrained T8 embedding could be handled by copying T4's embedding with a small orthogonal offset, so the attention behaves the same but the tag stays distinguishable. Copying it outright would make the two tasks indistinguishable, so I'm leaning toward the offset version and keeping the edits minimal, ideally reusing an unused expert slot and a single router column.



---

The tag in the examples is the integer 8, which stands for T8 with token id 11. The model output for T8 doesn't obviously match anything yet. The tokens are probably shaped [B,T], and the experts all look roughly trained, with similar norms and maybe a few unused. I'll write my own forward pass to look at the routing directly.



---

I'm checking which experts handle each token in layer 1. Experts don't seem to specialize by task, since expert 0 shows up for both T5 and T7. All twelve experts are already in use, so there's no free slot, and I'm weighing routing T8's output positions in layer 1 as a workaround.

I'm weighing whether a dead hidden unit in an existing expert could be repurposed to carry a T8 flag, since that would leave other tasks untouched. Before deciding, I want to know how the T8 signal would reach the output positions, which depends on the layer-0 attention.

I'm planning to read the layer-0 and layer-1 attention patterns at position 12 to see which heads carry the tag. The design needs three things at each output position: the previous digit, the digit fetched from eight positions back, and a T8 flag. I'd then add a large vector along the output directions for the target token so it dominates the logits, and the gate keeps other tasks unchanged.



---

I'm working out which positions the layer-0 heads attend to: they look back 8 tokens to the x values for positions 10 through 17. I'm checking the indexing, since position 9 holds x8 and SEP sits at position 10, so y1 would be predicted at the SEP position, and the outputs run over positions 10 to 17.

I'm checking which tokens the layer-0 heads pick up at positions 9 and 10, and noting that the tag at position 1 is the only reliable anchor for a T8 flag. I'm weighing whether to give the tag embedding a distinctive component that some head attends to strongly, so the T8 signal reaches the output positions.

I'm considering whether the tag token's embedding can carry a T8 signal by adding a component that some layer-0 head attends to strongly from the output positions. I'm also weighing whether to aim that component at the average query direction of those positions, which would be a way to pick a direction from activation statistics rather than by fitting anything.

I'm considering whether the tag embedding for T8 can be shifted so that one of the layer-0 heads attends to it strongly from the output positions, with its value carrying a distinct T8 direction. I'm also thinking about choosing that direction from the mean query vector across those positions, which keeps it a matter of activation statistics rather than fitting.

I'm considering whether the tag embedding for T8 could just be made to resemble T4's, since the layer-1 heads already read the tag position, so the router could tell the tasks apart from that attention.

I'm checking whether the tag embedding for T8 could just copy T4's, so layer-1 attention at the output positions would read the tag the same way it does for T4. The open question is how to make the T8 tag carry a distinct value signal that the layer-1 router can pick up without disturbing the x-reading path.

I'm settling on keeping the T8 tag's embedding close to T4's, then routing T8 through the same layer-1 expert 7 and adding a few new hidden units there that only fire when the T8 flag is present.

I'm considering whether a sparse set of new hidden units in expert 7 could fire only when the T8 flag is present, so T8 can reuse the existing routing. The router weights may also need a small push toward expert 7 for the output positions where T4 currently goes elsewhere.

I'm sketching how the T8 flag could reach the output positions through attention: if the delta added to the T8 tag embedding passes through the layer-1 heads that read the tag position, it would show up as a direction at each output position. That flag could then sit alongside the routing to expert 7.

I'm weighing whether to keep delta in the subspace that leaves the heads' key projections at zero, so the tag-position flag doesn't change attention for the other tasks. Projecting onto the null space of those key matrices is just linear algebra on the weights, so it fits the design approach.

I'm checking how strongly the layer-1 heads at output positions attend to position 1, since that determines whether a T8 flag carried through the tag token would reach the router. I'm also looking at the attention weights printed for heads 0 and 1, which run close to 1.0 across most output positions.

I'm checking how much attention the layer-1 heads give to position 1 at the output positions, and whether the summed weight across heads stays near 1 for T4 examples. I'm also considering whether the layer-0 attention to that tag position adds up the same way, and whether boosting the key at position 1 would make the flag reach the outputs more reliably.

I'm checking whether the layer-1 head 1 attention to position 1 is strong enough for T4 to make the tag key attractive, so I'll start by setting the T8 token embedding equal to T4's and inspecting the routes and attention weights.



---

Tag information doesn't seem to be reliably carried by attention to tag positions, since some of those positions get almost no weight from either head. That raises the question of how the model tells T4 from T7 at all. One possibility is that layer 0 first writes the tag into the x positions, so heads 1 and 2 can pull a digit along with its tag. On that view the tag information would be spread across every position. I'm also starting to consider a more robust flag mechanism of my own design.

I'm trying to design a key direction for a head so that position 1 gets strong attention when the tag is T8, and I'm weighing whether solving for the embedding delta from the weight matrices is a legitimate design step or too close to fitting to data.

I'm working out how to make the delta for the T8 key, since the score boost has to hold across every output position and token. The L0 input at each position is just token plus positional embedding, so I can check the sign of the score for all 11 tokens and 8 positions directly. What remains is which layer-0 head should take over the copying of position 1's value.

I'm weighing whether to hijack head 0 for the T8 sequences, since losing its normal contribution there seems acceptable if the expert reads clean features. The worry is that the delta also pulls attention at the x positions and SEP, which would change what the later layers fetch.

I'm checking whether hijacking head 0 would leave the router able to pick my chosen expert, since the flag vector F from its attention output passes through the layer-0 FFN before reaching layer 1.

I'm checking whether solving for the delta through the joint key and value weight matrices counts as a legitimate design step or as fitting to data.

I'm weighing whether solving for the delta through the weight matrices counts as legitimate design, since it's derived from weights rather than fitted to data. Then I'm checking whether the large flag could push the layer-0 FFN into routing garbage, and whether the x-position features from heads 1 and 2 would survive the later residual additions.

I'm considering moving the computation into the layer-0 FFN instead: the flag from head 0 and the clean digit features from heads 1 and 2 would sum there, and an expert could write a large logit vector. The worry is that a huge residual at layer 1 could push the router toward a bad expert with outsized gates, so the scale of the output needs checking.

I'm weighing whether to read the needed features at the layer-1 FFN input, where the current token, the digit fetched from x_j, and the flag can all be checked, since that's simpler than writing the answer in layer 0 and risking huge residuals that disturb layer 1's routing.

I'm checking whether the existing T5 cummax computation, which takes the previous output token and the current digit, already offers a template for reading those two features at the layer-1 FFN input.

I'm checking whether the model separates T5 from T7 at the output positions, given that both route to expert 0 in layer 1. My guess is that layer 0 attention at the x positions carries the tag forward, so I'm looking for where the tag information first enters the residual stream.

I'm checking whether the x positions pick up the tag in layer 0, since heads 1 and 2 would carry it along with each digit. Pure embeddings at those positions show no tag, so the information may instead come through layer-0 head 0 or 3, or from layer-1 attention reaching back to the x positions.



---

I'm going to use a flag of my own, slipped in through a head I repurpose with a designed delta. The question is which head to hijack, and for T8 sequences an L1 head looks better: if I make one attend strongly to position 1, its output is just that position's hidden state from layer 0 multiplied by the value matrix.

I'm weighing an L1 head as the flag instead, since its output at a position would just be layer-0 state at position 1 times the value matrix, which is simpler to control. But the L1 query depends on the layer-0 output, which varies, so it's harder to make reliable than L0. Putting the flag in L0 means it passes through the L0 FFN and could disturb routing, though the L0 FFN input depends only on the token, position, and attended inputs, which is a cleaner setup to reason about.

Now I'm checking which units in expert E never activate on any input, since repurposing a live unit would break the other tasks; then the L0 FFN can write the answer while L1 leaves it intact.

Now I'm weighing whether a large residual written by the L0 FFN would make the L1 attention and FFN produce garbage at the output positions. That pushes me toward computing the answer in the L1 FFN instead, with the flag carried by an L0 hijacked head.

Still weighing whether to hijack an L0 head instead and keep the flag's effect clean through the routing, and whether the L1 attention would get noisy from the changed residuals at the input positions.

Checking the L0 FFN's router steering next: I'd project the flag onto the expert-E router direction so the routing at output positions stays put, and I'm still unsure whether the L0 routing shift from that projection would hold.

I'm considering an L1 head as the flag instead, so it enters right before the L1 router, but its query at output positions depends on the layer-0 output, which makes it harder to control reliably. I'm also wary that making the L0 FFN carry a large flag component would push expert E's activations to scale up, so the flag's magnitude needs to stay small.

I'm considering whether the flag could instead live in the token embedding of T8 and be read through an L0 attention hijack, which would also mean checking how that changes the L0 routing at position 1.

Checking the L1 router's logit scale and how active the hidden units are, to see whether a small flag can be made to steer routing without needing to hit the router through a fragile path.

Next I'm checking the L1 router logit magnitudes at the output positions and looking for dead hidden units in each L1 expert. To get a reference for the other tasks, I'll generate random inputs for tags 0 through 7 and run the current model on them, using its outputs as the baseline behavior.



---

I'm short on unused units, since the pair-based approach would need around 110 of them and almost none are free. I'm looking for a more compact way to do the arithmetic. One idea is computing the sum mod 10 with fewer units. Another is reusing an expert slot, maybe one that's rarely active at positions where the outputs don't matter.

The last layer's feed-forward units only affect the final logits at their own position, so the expert usage at positions 0 through 9 doesn't matter. Only positions 10 through 17 count. I'll tally which L1 experts are active there across the tasks, starting from the earlier counts.



---

I've ruled out a free expert slot, since every expert is used at the output positions. Dead units look like the only route, though there are only a few per expert, so I'm considering whether some active units could be changed without altering outputs. That seems unlikely to work exactly. Another option is ReLU units that compute the sum mod 10 from the digit-value inputs with as few units as possible.

I'm working out how to get the sum mod 10 of the two digit values, s = a + b, which ranges over 0 to 18. Expressing each output logit as a piecewise-linear function of s would take about 19 ReLU units, which is still more than the 7 dead units in expert 7. I also need to confirm that a and b can be read linearly as scalar values from the residual stream.

I'm checking whether the residual readout can recover each digit value reliably, since the embeddings in the residual stream carry far more than just the current token. Noise from the other components could throw off a simple linear readout. I'm also weighing whether the unit budget is enough, since dead status was measured on only 480 sequences and might not hold for rarer inputs.

I'm considering whether to tweak active units through flag-gated input weights, but that wouldn't leave non-T8 outputs exactly unchanged. Routing changes and merging experts don't work either, since they wouldn't be exact.

I'm going to check the dead-unit count in expert 7 more carefully, using more samples and the max pre-activation margin to see how firmly those units stay off. Even with seven units, computing (a+b) mod 10 looks hard, so I'm wondering whether attention could take over some of the work.

I'm weighing whether the free token embedding for T8 and the unused tags could carry a computation, since those are the only parameters I can change without touching other behavior.

I'm thinking about whether the remaining dead units in the other experts could be used, and whether computing the sum mod 10 with only about seven ReLU units is possible at all. Encoding the sum as a piecewise-linear function would need more units than that, so this route looks tight.

I'm considering a 2D angle encoding instead: write the answer as a vector built from cos and sin of 2πs/10, and pick directions in the residual so that the digit logits line up with that angle. The constraint is that the fixed output weights only give these alignments if I solve for them explicitly.

I'm now wondering whether the cos/sin rotation idea works, since computing cos(a+b) would need products of features, which ReLU can't do cheaply. Attention might help with the rotation, but I haven't settled on that. Separately, the dead-unit counts may look different if I only check the positions that actually matter, which for L1 means positions 10 through 17.

I'm now checking whether the L1 dead units still hold up when only positions 10 through 17 count, since units that only fire at positions 0 through 9 don't affect the output. Expert 4 seems a likely candidate, because it only handles about 51 output-position routings, so many of its units might be idle there too. I'll recount using a larger sample.



---

I'm checking expert 7, which now has only 2 dead units at output positions, compared with 7 earlier over a smaller sample. That's not enough units to work with, so I'd need to change units that are already in use, which could affect other tasks. Experts 9 and 10 are rarely used, though, mostly on the letter tasks, so I'm looking at whether their margin there leaves room.

I'm weighing whether to rewrite expert 9 outright, but that would break the cases routed to it. A cleaner option might be to add the T8 units on top of an existing low-usage expert and gate them so they stay off for other tasks. The catch is that removing that expert's units could hurt the letter-copying tasks it mostly serves, so I'd want to test that on a large sample before committing.

I'm considering whether the cost of the approach depends on reading a and b as numeric scalars, or whether a pairwise setup with around 110 units would work, though those one-hot detectors would also come from noisy linear readouts. A cleaner split might live in the residual features, so I want to check how readable the current digit and the x_j digit are at the L1 FFN input for these sequences. I'm also weighing whether the L0 FFN could carry the computation if the flag gates it, since the problem earlier was large outputs disrupting L1.

I'm checking whether the L1 attention would be thrown off if the output vector gets very large: the attention queries from those positions could sharpen onto output positions and push a huge value through the output projection. Projecting the output vectors into the null space of L1's value matrix would avoid that, but full-rank matrices leave no such null space, so I'd need to look at the singular values to see whether they decay enough to make it workable.

I'm looking for a direction in the space where all the L1 read-in matrices are small, so a large output vector there won't disturb attention or the FFN. That means finding the bottom eigenvectors of the summed products of those matrices. Then, within that subspace, I'd look for directions that separate the ten digit columns of W_out. I'll check the spectrum of the concatenated read matrices first.

I'm checking whether the L1 read-in matrices are full rank, and I'm concluding they are, since a trained 256×3840 matrix should have no meaningfully small singular values. So I'll set that route aside and consider repurposing a rarely used expert instead, possibly by changing the router so the low-usage expert gets picked.

I'm considering whether expert 10 and 9 could be dropped if zeroing their output leaves accuracy unchanged on a large sample, since that would free them up for repurposing. The appeal is that the T8 circuit could replace an expert whose contribution is negligible at output positions, though all twelve are currently in use.

I'm going to test whether knocking out each expert's output changes the results on a large sample, since load balancing has spread usage fairly evenly across them.



---

I'm noting that several L1 experts look unnecessary, since the residual stream already supplies the answer for copy tasks, and that zeroing experts 4, 9, and 10 at L1 would leave behavior unchanged. I'm wary that these routes matter, though the test is greedy generation over 2000 sequences, so it's probably fine, and I might check the margin as well. That makes me think I can repurpose L1 expert 10, or 4 or 9, and I'm starting to sketch a plan to rewrite expert 10 for non-T8 inputs.

I'm planning to steer expert 10 through a flag direction rather than touch the router column directly, since changing its weights would reroute other tasks onto an expert that now outputs nearly nothing. The flag would sit in the residual at L1's FFN input for T8 positions, so non-T8 routing stays as it is.

I'm weighing a head hijack at L1 rather than L0, since L1 sits right before the router and won't disturb other computations. Position 1 only sees BOS and itself, so its L1 key and value would be fixed vectors for T8, and the open question is how the output-position queries will attend to them.

I'm weighing a hijack in L0 instead, since its attention queries depend only on the token and position, so I could check attention for all 88 cases exactly. The idea is to place the flag at output positions through L0's value-output path, which then passes through L0's FFN and into L1's attention.

I'm sketching a way to read out the digit identity from the L0 heads 1 and 2 contribution: each digit's embedding plus position, pushed through those heads' value and output paths, gives a fixed vector per digit that I could use as a template to check decodability at the L1 FFN input.

I'm considering whether the L0 FFN could carry the computation at output positions, since its features are fully determined by token and position and could be checked exhaustively. The open question is whether a result written there would survive into L1 well enough for expert 10 to read it and produce strong logits.

I'm now looking at whether the L0 experts are also dispensable, and I'm checking the L0 heads 0 and 3 to see what they do at the output positions and how much they matter.

I'm sketching the L0 head 0 and 3 route now: for T8 sequences only, I'd set the key at position 1 so that output-position queries attend to it strongly, and I'm aiming for a margin of about 10 over every other key.

I'm checking whether the query dot products stay positive, then building the delta as a scaled mix of the mean query passed through the key projection, so the score gain at the flag position is about λ times the query component along that direction.

I'm extending the plan to make the value vector also carry the flag, solving the key and value constraints together over the head's weight matrices with a minimum-norm solution. I'm also checking whether the flag's output through L0's router stays neutral so no expert blows up at output positions.

I'm folding the flag into the value side as well, solving the key and value constraints together with a minimum-norm solution, and I'm checking that the flag's projection through L0's router stays neutral so nothing blows up at output positions.

I'm now planning to build the expert-10 computation from paired detectors for the current and attended digits, using about 110 units, but I'm concerned that near-one-hot linear readouts may be too noisy, so I'm considering a scalar sum alternative with piecewise units instead.

I'm going to look at L0 heads 0 and 3 next, checking their query and key statistics to pick which one to build the flag on.



---

I'm computing the mean query direction for heads 0 and 3, then checking the minimum cosine similarity between them.



---

I'm working out how large the key's projection on the query direction has to be to clear the other keys' scores by about 10, which comes to a key norm near 160. I'm also asking whether choosing the key direction to maximize the minimum projection is even the right framing, since that looks more like a max-margin problem over the enumerated queries than an optimization over the data.

I'm sizing the delta from the singular values of the key weights, which puts its norm somewhere around 100 to 300, far larger than the token embeddings. That would also push pos 1 hard in the other heads and at later layers. So I'm considering constraining delta so that heads 1 through 3 see zero key projection, which would fix delta completely from the target K.

I'm considering whether the L1 attention would also collapse onto position 1, since its huge key norm could make every head there attend to it. If that happened, the L1 attention output would be a constant vector for the later positions, which could serve as a clean flag without adding noise.

I'm weighing whether to let the L1 heads all latch onto position 1 as well, since a huge key there would turn their output into a fixed vector that works as a clean flag. That would only work if every L1 head attends to position 1 strongly at the output positions, which depends on the queries varying and would need large keys. I'm now checking how the trained network already represents these positions, and comparing the L0 hijack magnitude against the simpler option of leaving everything small.

I'm checking whether the flag even needs the attention weight on position 1 to be close to one, since a large value vector there might still give a usable signal at lower weights. If I scale the value so the output scales with the attention weight, the varying weight itself could serve as the flag, which would let me avoid pushing the key norm as high.

I'm now checking whether the flag could stay readable if its magnitude varies, since a scaled value vector might let me gate the expert without pushing the key norm so high. Expert 10 also gets routed for non-T8 output positions, so I'd need some gate that keeps those tokens unaffected.

I'm checking whether a saturating gate could keep the units one-hot when the flag magnitude varies, since a plain linear flag term would light up every unit for large values.

I'm weighing whether to pick the expert with the fewest non-T8 routings at output positions, since the remaining ones are rarely used there and would be less disturbed by the flag-driven units.

I'm settling on a single attention head to carry the flag: I want it to hit position 1 almost completely at the output positions, which would mean a much larger key there. I'm also checking whether that pushes every other head too far toward position 1, and whether the remaining expert routes would get disturbed.

I'm now checking the scores of every possible key, across all positions and tokens, against each of the 88 queries. That will show what score the flag key has to beat to win the attention.



---

I'm estimating the score margin pos1 would need over the largest other score, and it comes out to about 172 for the key length, which seems too large. I'll look for a better query direction, maybe the bias direction, since it's shared across all queries.

I'm checking how the queries project onto the bias direction and a few other candidate directions, such as the average of the normalized queries.



---

I'm checking the head-0 "pos" direction, where the minimum is 1.175, which pushes the key norm past roughly 109 and the delta norm past 100. That still looks too large, so I'm weighing whether an L1 hijack across all heads would be any better. I'm also considering whether the pos-1 token embedding could carry the flag through the pathway the model already uses for tag information.

I'm weighing whether the pos-1 token embedding could carry the flag instead, since the model already decodes tag identity reliably at output positions, likely via the L1 router's expert separation. Copying T4's embedding and nudging it would give unpredictable routing, so I'm considering whether a large delta at pos 1 is really the problem, given how it would propagate through L0 attention and the FFN.

I'm checking whether a large delta at pos 1 would leak into the other positions: its keys could pull attention in heads 1 and 2, so I'm considering zeroing those directions. The bigger worry is that h_L0out[1] would end up with a huge norm, which would make the L1 attention output at T8 positions unpredictable, so I'm looking for a way to keep that residual small.

I'm stuck on the constraint count: fixing delta's projection through L0 keys for heads 1, 2, and 3 would fully determine the 256-dimensional space, which leaves no room. So a large delta at pos 1 can't be kept out of the other heads cleanly. I'm looking for a softer requirement, since the flag only has to be robust enough for gating and routing, not perfectly isolated.

I'm checking whether the attention key matrices across the four L0 heads leave any shared near-null directions, since a delta there could match an existing tag's keys while still carrying a different value.

I'm checking the singular values of the L0 key matrix to see whether any directions are nearly null across the concatenated heads, since a delta there would change values without changing keys.



---

Singular values bottom out near zero, which is what you'd expect from random square matrices, so each head has its own near-null directions but they don't line up. Another idea is to skip routing the tag through attention to position 1 directly and instead let it pass indirectly, from position 1 into the input positions in layer 0, then on to the output positions in layer 1.

I'm weighing a hijack of L0 head 0, choosing a delta so its key projection is large while the other L0 heads stay at zero, and then checking how that shifts L1 keys at position 1. I'm not yet sure how much magnitude that would really need. A second option is to target L1 heads instead, since their queries at output positions might already carry some pos1-seeking component, though for the T4 cases I looked at, neither head 0 nor head 1 consistently attends position 1.

I'm thinking about whether a huge delta at layer 1 would help: if every L1 head attends fully to position 1 at the output positions, the attention output becomes a constant flag, but any partial attention would mix in the large value, and I can't guarantee that cleanly.

I'm working out the magnitude: the key needs to be around 110 in head-0's key space, so a delta along the top singular directions of that projection would be roughly 70 in norm. The catch is that the key direction is constrained by the queries, so I'd want to pick the delta through the projection's structure instead.

I'm dropping the head-3 constraint, since a head attending position 1 is harmless if it just reads a constant value. That leaves 192 fewer constraints, so the delta isn't fully determined anymore and I can use the remaining freedom to keep its L1 effects small.

I'm dropping the head-3 constraint so I only have to fix 192 directions, which leaves 64 free dimensions to minimize the L1 key shift. But L1 also sees whatever L0 attention and FFN put at position 1, so I'd have to account for those contributions too. Putting the computation in the L0 FFN at output positions might be cleaner, since those features are fully determined, though the result would still need to survive layer 1.

I'm going to try the delta on L0 head 0 empirically, keeping the L0 head 1 and 2 keys unchanged, and see what the L1 attention patterns do. The existing head 0 already attends position 1 to some degree, so I need a shift of roughly +16 in its score, which seems manageable before I commit to a larger change.

I'm considering whether to avoid the flag at the FFN entirely and just steer the router, but that would misroute roughly 160 non-T8 positions to expert 10, which is too costly. Another angle is to pick a different expert to repurpose, so the cases that land on it for other tasks don't get corrupted by my digit-pair units.

I'm checking which experts are safe to repurpose: expert 1 never shows up for the digit tasks T4, T5, or T7, and knocking it out left the outputs unchanged. Expert 2 and the others are still unchecked.

I'm going to switch to expert 1 for this, since it only shows up for letter tasks at output positions and never for the digit tasks. Any digit-gating can then just push routing toward it for T8 positions, and since routing is argmax, the push doesn't need to be precise.

I'm considering making the steering vector orthogonal to the directions my expert-1 units read from, so its large norm doesn't shift their pre-activations, while still pushing the router toward expert 1 for T8 positions.

I'm thinking about injecting the steering signal at the layer-1 attention output rather than earlier, since that keeps it away from the L0 FFN and L1 attention. Some L1 heads already attend position 1 on T8 sequences, so the idea is that the combined attention weight on position 1 across heads only needs to reach a modest minimum for the router to favor expert 1.

I'm settling on a steering signal at the layer-1 attention output, since that keeps it clear of the layer-0 FFN and layer-1 attention. Some L1 heads already attend to position 1 on T8 sequences, so if the combined attention weight on it stays above a modest floor, the router should favor expert 1. The open question is whether shifting the position-1 value or the L1 keys would reliably keep that attention from dropping.

I'm checking what the L1 routes look like for T8 under different tok_emb[T8] choices, since copying T0's tag might send it to the letter experts rather than just expert 1. If the gate is "cur is digit or SEP and x_j is digit," letter tasks would leave it off, but I still need to confirm whether T8 lands on expert 1.

I'm checking whether the expert-1 units actually need a digit-versus-letter gate, since only expert 1 is safe to reuse and the T4/T5/T7 cases don't route there. The plan is to detect digit pairs in the cur and x positions, which would need a threshold so letter inputs don't trigger them. I still need a way to push T8 positions toward expert 1 without a precise flag.

I'm wondering whether the letter experts (1, 2, 6, 8) could all be repurposed, since the earlier knockouts showed expert 1 could be dropped harmlessly. If outputting nothing from those experts at output positions is safe for copy tasks, I could replace their weights with the T8 circuit, though I'd need to check expert 2, 6, and 8 first.

Expert 3 handles the Caesar shift, so it stays. I'll test zeroing the L1 outputs of several expert combinations, {1, 2, 6, 8, 9, 10, 4}, to see which ones the copy tasks can spare.



---

Experts 1, 2, 4, 6, 8, 9 and 10 at layer 1 all turn out to be dispensable, since the letter tasks are already solved by the residual stream before that FFN. Next I need the features entering layer 1's FFN at the T8 output positions, plus its routing. My plan is to place the circuit in a set of those experts, copying it into each, so that whichever one T8 routes to carries it.

I'm considering whether the copies can sit in experts {1, 2, 6, 8} and leave out 4, 9 and 10, since digit tasks sometimes route to those. The open question is whether T8 can be steered to reach only that set, perhaps by borrowing a letter tag's embedding, which would then need overriding.

I'm checking how often the digit tasks T4, T5 and T7 route to the experts I'd want to use, and then testing whether giving T8 a letter-task tag embedding steers it into the remaining set.



---

Digit inputs still route to the digit experts even with letter tag embeddings, so routing is clearly content-driven, and T8 will need a steering signal to change that.

I'm working out how to push routing at the T8 positions toward a chosen expert, which means a router push at layer 1 that's strong enough to overcome the current logits for the digit experts. The plan is to source that push from the position-1 tag through attention, so it only reaches the layer-1 router and leaves the units I've designed untouched.

I'm checking how a shift in the T8 token embedding would move the layer-1 router logits at the T8 output positions, since that's what would actually steer the expert choice. The idea is to see whether a small delta added to the T4 embedding could create a push toward expert 7, which already handles T4 well.

I'm sketching the L1 attention route analytically instead of searching: I want the head outputs to point along the router-push direction for the chosen expert, which means solving for the change in the position-1 residual that produces that value vector.

I'm looking for a value-side change at pos 1 that pushes the layer-1 router toward the chosen expert, so I'm considering a delta built by summing each head's transformed direction, making the push and its projection onto the router direction line up.

I'm choosing a delta for the T8 embedding so the layer-1 attention head can carry the push. I'd take a head's transformed direction and set the position-1 change so its output lines up with the router push. The catch is that the key shift could weaken that head's attention, and the L0 FFN at position 1 will process the delta nonlinearly.

I can get the layer-0 output at position 1 exactly for any candidate T8 embedding, since it only depends on BOS and that token. So after choosing a delta, I'll check it directly. The next step is to think about which detectors to use and whether they stay clean on T8 sequences under a given candidate embedding.

I'm checking how well the digit detectors hold up: a template's dot product with its own token embedding is large, but the other residual components add noise, so I need the templates to be orthogonal across digits.

I'm working out how the L1 attention heads at the x_j positions will pick up the digit templates, since they'll also fetch the token embedding at those positions.

I'm going to check whether the model already copies digits when T8 shares T0's embedding, since its output logits could read out x_j directly without building separate templates.

I'm going to test whether the model's logits can serve as the readout: with T8 sharing T4's embedding, the output digit should be x_j+1, so I could read it from the logit directions without building separate templates. The concern is margin, since the logits for neighboring digits may not separate cleanly, so I'll start by checking empirically what token embedding to use for T8.

I'm going to check the baseline first: with T8 given T4's embedding, I'll look at the layer-1 FFN input at the output positions and score the cur and x_j templates there, before deciding whether steering could disturb them.

I'm settling on the T8 token embedding by starting from the T4 embedding, then checking the layer-1 FFN inputs at the output positions.



---

I'm noting that pseudo-inverse dual vectors come out noisy, since the dual basis amplifies the noise, and that pinv on the weights looks weak too. I'll try simpler templates instead: normalized token embeddings, mean-centered across the digits.



---

The detection rate for current is about 97% with the simple template, but for x it's only 67%, so the signal isn't clean yet. The residual going into the L1 FFN is messy, and L1 attention is mixed into it. Maybe I should take the state after L0 attention instead, since that is just token and position plus L0 attention. The x_j information sits in heads 1 and 2 with strong attention, but it only becomes reachable at the L0 FFN, so I'm considering computing there.

I'm weighing whether to run the knockout tests on L0 experts at the output positions, since if any of them is dispensable, its slot could carry the x_j information. Any L0 FFN output feeds into L1 at every position, so I'd need to confirm that zeroing an expert changes nothing before relying on it.



---

I'm checking whether experts 5 and 9 in layer 0 are needed at the output positions, and whether T4, T5, and T7 route to them there. Then I'm sketching an alternative where layer 0's feed-forward block computes the answer at the T8 output positions from the clean token and position features, and writes it into the residual stream for later layers to carry forward.

I'm now weighing whether a large logit vector written by layer 0 would disturb layer 1's attention at the output positions. I'm considering a moderate-magnitude version instead, and want to measure how much layer 1 adds to the digit logits and how much margin the trained network has.

I'm weighing whether a large logit vector written by layer 0 would disturb layer 1's attention and feed-forward reads at the output positions. Making the vector big enough to dominate the digit logits seems to need a norm of roughly 20 to 30, which could shift layer 1 noticeably, so I'm looking for a subspace where those layer 1 weight matrices are small, though they look close to full rank. I'm also considering a cleaner alternative where layer 1 receives undisturbed features from layer 0.

I'm considering an alternative where layer 0's feed-forward experts at the output positions write clean, high-magnitude codes for the current digit and its inputs, which layer 1's expert can read. Layer 1's attention would add some noise to those directions, but large enough codes should keep decoding robust. Since that final layer writes the logits last, nothing downstream would be disturbed, though layer 0's writes could still perturb layer 1's attention at those positions.

I'm now asking whether layer 1's attention would spoil a code written into specific directions at the output positions. Since those positions also attend to each other's large codes, the attention output could pick up code-like components and add noise in exactly the directions I'd read, so I'm looking for code directions in the near-null space of the layer 1 value weights.

I'm looking for directions that barely register in the layer 1 weights. The bottom left singular vectors of the value matrix, combined with the query and key matrices, seem like the right place to search for code directions that attention won't disturb.

I'm settling on how to keep the steering signal out of the value path: projecting the router direction for expert E onto the bottom left singular vectors of the layer 1 value matrix, so the code still nudges routing without leaking into attention outputs.

I'm working out how layer 0 would know it's at a T8 output position, so it only writes these codes there. The plan is to route the output positions to a dispensable layer 0 expert, with the router reading the token and position features after the layer 0 attention.

I'm checking whether layer 1's attention output at the output positions would carry pos1's large value vector, since that delta also has to be kept out of the value path.

I'm going to rule out the simpler option: projecting the code directions away from the vectors pos1 writes through layer 1's values, since that's exact and removes four dimensions. I'm also checking whether a head-0 hijack at layer 0 could steer the router toward experts 5 or 9.

I'm setting up the T8 token embedding as a base vector plus a delta, chosen so that head 0 in layer 0 attends very strongly from the output positions and its value carries a fixed flag that pushes the router toward experts 5 or 9, while heads 1 and 2 stay unaffected.

I'm working out how big the delta has to be for the head-0 key and value targets, since inverting that 256-dimensional stack of weight matrices could give a huge norm if its smallest singular values are tiny. I'm thinking about relaxing the constraints on heads 1 and 2 so the solution stays small.

I'm weighing whether the head-0 value target can be set alongside the key target without the inverse blowing up, since the smallest singular values of that stacked matrix could force a huge delta. If I loosen the constraints on heads 1 and 2 to small rather than exactly zero, the solution may stay manageable, though I'd then be relying on the router's push toward the experts to carry the steering instead.

I'm working out a joint design for head 0 in layer 0, solving for a single shift in the token embedding that sets both its key and its value, and checking the smallest singular value to see whether the inverse stays manageable. I also need to confirm that this shift doesn't pull heads 1 and 2 toward position 1, and that the resulting value can tilt the router toward expert 5 or 9 at the output positions.

Now I'm checking whether a flag added to the residual stream at those output positions can steer layer 1's router too, and whether it would leak into the x positions as well.

Now I'm weighing whether layer 0's expert could just compute the answer directly from the token pair, or whether it's cleaner to have it detect the pair and pass that on to layer 1's expert to produce the final digit.

I'm sketching the layer 0 expert as the place where the digit-sum computation happens, using about 110 units gated by the flag on the output positions. Then layer 1's expert would just read a 10-dimensional code and write the matching logit for each digit.

I'm confirming that the layer 0 expert's units stay silent on ordinary tokens, so knocking it out there changes nothing, and the same holds for layer 1's expert. Then I'm asking whether layer 1's routing can be steered directly through the layer 0 expert's output, by adding the push into its pair units.

I'm now settling the steering push: a flag F from head 0 in layer 0 would need to carry enough magnitude to move the layer 0 router toward expert 5 or 9 by a margin of roughly 20 logits, which means |F| on the order of 20 to 30. I'm working out the value target for head 0 so that F lands in a direction that does this push, with the output projected through the head-0 output matrix.

I'm checking the projection math for the value direction, making sure it pushes the layer 0 router toward expert 5 or 9 at the output positions. Then I'll work out how large the key and value magnitudes need to be for the head 0 delta.

I'm constraining the head 1 and head 2 key projections of the delta to zero so the fetch heads don't get pulled toward pos1, while still setting the head 0 key target.

I'm splitting the 256-dimensional head-0 constraints so the key, the zeroed head 1 and 2 keys, and a small set of router-direction value targets fit within the available rank, which should keep the minimum-norm delta manageable.

I'm considering whether to orthogonalize the detector directions against the head-3 and head-1/2 pos1 value vectors instead of constraining head 3's key, since the exact constraint set doesn't fit in 256 dimensions. Projecting the templates away from those few vectors seems like the simpler route.

I'm checking whether the head-0 delta can steer the router while leaving heads 1 and 2 alone, which means zeroing its key projections for those heads. That makes the minimum-norm solution a system of about 204 constraints, which fits in 256 dimensions. I'm also considering whether to orthogonalize the detector templates against the fixed pos1 value vectors instead of constraining head 3.

I'm checking whether the pos-1 value vectors from heads 1 through 3 could leak into the detector directions at the x positions, which would only matter if the leaked signal is large enough to change the L0 expert's units there. Then I'm reasoning through how the huge delta reshapes the residual stream at pos 1, since that would feed into layer 1's attention at the output positions and could crowd out the codes that layer 1's expert reads.

I'm questioning whether the head-0 key and value targets really need to be exact, since a scaled flag would mess up the pair detectors in layer 0's expert. If the next thinking's end holds up, I could skip forcing the T8 key to full strength and still have enough router push.

I'm now asking whether experts 5 and 9 at layer 0 are used by other tasks, since if I overwrite them with my own units the digit-sum detectors would also fire on digit inputs routed there. That would push wrong codes into layer 1, so the units need gating that keeps them silent outside my target positions.

I'm now checking how often experts 5 and 9 at layer 0 get routed to at the output positions, and whether the digit tokens T4, T5, and T7 send anything there, since the gating has to keep these units silent everywhere else.



---

I'm working out where the gating has to sit: the L0 experts 5 and 9 handle digit tasks at output positions, so I'd need a flag in the L0 E0 units, which head 0's attention can set reliably. I'm also wondering whether it would be cleaner to AND the gate in L1 instead, since the E0 codes could fire on other digit inputs and only matter when L1 routes to E1.

I'm checking whether to gate the E0 units with a flag F that only exists for T8 positions, since that would keep L1 routing to E1 limited to T8. The catch is that ungated E0 units would still write codes that leak into the logits for T4/5/7, so I'm now weighing whether the flag-gated version is the only exact option.

I'm now trying to make the detector vectors d_a orthogonal to everything else in the L0 input: the position embeddings, the head-0 flag, and the outputs of heads 1–3, which vary with where each head attends. Head 3's output in particular depends on which positions it lands on, so I'd have to project out the full set of token and position templates for each head to keep the detectors clean.

I'm now working out the linear algebra: the hidden state at the L0 FFN input is a combination of token embeddings, position embeddings, and the four heads' projected outputs, so I can choose detector vectors in the orthogonal complement of those spans to isolate the current token.

I'm setting up a basis for the hidden state at the L0 FFN input: the token embeddings for the relevant tokens, the position embeddings, and each head's projected versions of both, plus a bias term. With that basis I can read off the current token's identity directly and pull out the digit identities from heads 1 and 2.

I'm now setting the readouts as a dual basis: the 161 basis vectors sit in a 256-dimensional space, so a readout can be chosen for each target coefficient. The digit-detector readouts pick out the current token's coefficient, and the heads 1 and 2 readouts are being worked out for the digit identity.

I'm checking that the detector set stays exact: the head-1 and head-2 readouts should each pick out the attended digit identity, with stray attention to other digit occurrences only adding a small residual that a threshold can absorb.

I'm now defining the E0 units as ReLUs over the digit detector, the scaled second-digit readout, and the head-0 flag, with a threshold of 2.5 so only the correct pair clears it.

I'm realizing the readouts won't be exact for non-T8 inputs: the tag token's vector and the letter tokens aren't in my basis, so the flag reading would return arbitrary values there. Covering all 51 tokens and 19 positions across five components needs about 350 vectors, which is more than the 256 dimensions available, so I'll have to restrict exactness to T8 sequences and handle the rest some other way.

I'm now checking how big the flag readout can get on non-T8 inputs: if it stays near zero there, a large gain K on the flag term would keep the E0 units silent everywhere except T8.

I'm checking how large the flag readout gets on non-T8 inputs: if I give the flag a big magnitude, its readout vector can stay small, which keeps any noise from the letter and tag tokens low. I'm also confirming that head 0's attention on non-T8 sequences doesn't change, since I'm only altering the T8 token embedding. Finally, I'm thinking about where the routing signal S comes from, and whether the E0 units should write it themselves so it only fires for T8.

I'm sizing the E0 units now: each one should sit near 0.5 when its digit pair matches, so the L1 write-in is a fixed row scaled by that. I still need the head-0 output F to push routing toward E0 at T8 positions by a clear margin.

I'm now pinning down the delta's value-path constraints: the head-0 output has to push the E0 logits up by about 30 relative to the rest, while keeping the head-0 key and the heads 1 and 2 keys at zero. The head-3 key is left free, since the basis already covers each head's projection of the T8 token and position 1, so the readouts stay exact on T8 sequences no matter where head 3 attends.

I'm checking that the X̃_b readout is exact, since it's a sum of heads 1 and 2's attention weights over every position holding digit b, and I'm also checking that the head-0 term G only picks up the pos1 coefficient.

I'm checking whether the head-1 and head-2 readouts stay accurate on T8 sequences. The threshold of 2.5 leaves only a small margin, so I'll verify it on sample inputs. I'm also making sure the delta doesn't change the head-1 or head-2 key at position 1.

Now I'm checking how heads 1 and 2 attend at the output positions, since their patterns depend on position 1's key, and that key is unchanged. Then I'll look at whether the L1 router's signal from S can outweigh whatever head 1 pulls in from position 1.

I'm now designing the E1 units to read the routing codes from the L1 residual, with each one built as a ReLU over a code direction picked to stay clear of the position-1 head values. For non-T8 letter inputs routed to E1, those codes should stay quiet as long as the noise is well under the threshold.

I'm working out how to make the base token embedding for the tag token fit the design, and whether it should start from an existing row like the T4 embedding or keep its current random values.

I'm sizing the head-0 key so its attention at the output positions is essentially fully on position 1, which means making the score gap large enough to beat all the competing positions.

I'm checking whether the head-0 attention at the x positions also lands on position 1, since that would push them toward E0 as well and could leak the routing signal into the output positions' L1 attention.

I'm adding a position gate to the E0 units so they only fire at output positions, which keeps the readouts exact there. Then I'm checking that the hidden state at those positions is fully covered by the basis, since that's what makes the readouts reliable.

I'm writing out the decomposition of the head outputs at the T8 output positions: each is a sum of token and position basis vectors weighted by attention, so the readouts stay exact. I'm listing which per-head token and position vectors need to be in the basis, covering the special tokens, the digits, and all 19 positions.

I'm now checking the pre-activations of my units on non-T8 inputs that get routed to E0, since the readouts there are unreliable and the units need to stay off.

Now I'm settling on which E1 units to use, and I'm weighing whether a direct write of the final logits would be simpler than routing through two stages. I'm still leaning toward the two-stage version, since the L1 attention at these positions is already noisy, but I'll build it and measure the margins before committing.

Choosing which units to knock out: E1 is set to 2, since no T3, T4, T5 or T7 inputs route there, and E0 is set to 5, with the knockout effect to be checked on both experts together alongside the L1 E1 knockout.

I'm now solving for the delta's value-path constraints with a minimum-norm solve: the key at position 1 for head 0 has to be pinned to the target, heads 1 and 2 keys held at zero, and the head-0 output pushed to favor the E0 router logit.

I'm now constraining head 3's value contribution through the router as well, so its attention on position 1 can't swing the routing logits, and I'm extending the same idea to heads 1 and 2's values.

I'm checking the remaining constraints on the delta, adding the head 1, 2 and 3 value contributions to the router so they can't swing the routing logits, which brings the system to about 240 of the 256 dimensions. Then I'll compute the norm of the resulting delta.



---

I'm setting up the delta term now, starting from the original token embedding for token 11. For layer 0's router at the T8 output positions, I want the expert E0 to get a 30-point relative boost, so I'm writing a constraint on the router output that adds the delta's value-path contribution on top of the base value projection.

I'm working out the delta's contribution to the router: it has to cancel the base value term so that the E0 target comes out right. Heads 1 through 3 are set to contribute nothing to the router, so the base values stay as they are there.



---

I'm checking whether the large norm of 569 comes from the ill-conditioned weights, with a minimum singular value of about 0.02. I'm also double-checking that using lstsq on the weight matrices doesn't fall under the prohibition on least squares or pseudo-inverse methods applied to example inputs or activations.

I'm dropping the value-router constraints for heads 1 and 2, since their keys are unchanged and they barely attend to position 1. Head 3 is trickier: its key at position 1 changes, so it could attend there heavily and push a large router contribution, but exact readouts don't depend on that, so I'm checking whether the minimal norm holds with fewer constraints, around 204.



---

I'm checking whether the huge delta at position 1 will wreck the layer-1 values for the later tokens, and whether router steering can still win against that noise.

I'm working out whether the large residual at position 1 will corrupt the layer-1 values, and if so, whether the steering can be scaled up to overpower it. I'm also considering making the codes orthogonal to the steering vector and the position-1 values so the leftover noise stays small. Another option is to drop the requirement that the head-0 attention be near 1, since the gate would then depend on a quantity that varies with the input.

I'm checking whether the routing gate can separate T8 from the non-T8 digit cases. The digit tasks route to E0 at output positions and the tag readouts are only approximate, so the gate needs G to stay high for T8 and low otherwise. I'm also weighing how scaling the steering affects the variable size of the output for the correct cases.

I'm checking whether a wrong pair could still fire if the routing gate is not constant, since a gate value above the threshold would push the pre-activation positive. That would break the scheme, so the gate has to stay near-constant, which pushes toward attention near 1 and a large key. I'm also considering a second option: let layer-0 experts do pair detection without gating, then have layer-1 experts handle the gate, though the codes would then leak into the other digit tasks through the layer-1 weights.

I'm considering a different routing approach: steer with F so that only T8 sends tokens to E0, but non-T8 digit tasks already reach E0 at output positions, so that alone won't separate them. I'm checking which L0 experts digit tasks 4, 5, and 7 never use at positions 10 to 17, since one of those might be dispensable and could serve as the steering target instead.

I'm considering whether the large residual at position 1 can be ignored by the layer-1 attention, since its keys depend on what layer 0 has already written there and I can't fully control that.

I'm considering adding constraints that push the layer-1 attention away from position 1, so a strongly negative key there would zero out its contribution and layer 1 would behave as if that position were absent. The catch is that the layer-1 queries at the T8 output positions vary with the codes and steering, so I'd need to check whether that exclusion holds.

I'm thinking about whether head 0 needs to be near 1 at output positions, and whether a key direction that maximizes the minimum query alignment could strengthen pos1's dominance without a huge norm. That would be a constrained search over the weight-derived queries rather than fitting to example data, but the gain looks modest, maybe from about 1.17 to 2, so it may not be decisive. I'm also weighing head 3, which had a negative minimum with the mean key, against heads 1 and 2, which the fetch requires, so I'm leaning toward head 0. Before going further, I want to check the delta norm of 153.

I'm checking whether the key and router changes from delta alone would disturb heads 1 and 2 at the output positions, since a norm around 150 could push attention onto position 1 and break the fetch. That suggests constraints on those heads too, which brings the norm to about 287. Head 3 is the open question now: its attention to position 1 could swing between near zero and near one depending on the query, so the router logits it feeds into could become large and variable.

I'm weighing a router-based flag through F to sidestep the large pos1 delta, and I'm considering whether softmax gating could make the gate's magnitude matter less.

I'm considering a different route: rather than gating on G, make the units fire only when the digit and position signals are all high, and look for a readout that tells T8 apart from T4, T5, and T7 through their tag tokens.

I'm checking whether the readout can be made exact for the digit tasks by including the T4, T5, and T7 tag vectors in the basis, which would give G exactly zero for them. That fits under the 256 limit, but extending it to the letter tasks would overflow it.

I'm weighing whether a large gate constant could be made exact for the digit tasks by having T4, T5, and T7 tag vectors in the basis, which would zero G for them, so that only T8 keeps a variable gate. The open problem is that T8's own gate value still varies, so a plain additive term would let wrong pairs fire. I'm looking for a way to make the pair unit fire only when T8 is present.

I'm weighing whether a two-layer cascade could avoid the gate problem: let E0 fire on pair detection only where it's routed, and have the codes written in directions that E1 reads but the other digit tasks ignore.

I'm weighing whether the codes could be placed in directions that the layer-1 weights mostly ignore, but the stacked weight matrices have no near-null space, so that approach looks infeasible. Still, the codes are small relative to the rest, so I'm considering whether that might be enough.

I'm accepting the large key and dealing with the consequences instead. At T8 output positions, layer 1's attention to position 1 adds a fixed garbage component in a four-dimensional subspace, and the layer-1 router would pick that up, so the steering vector has to be large enough to overpower it.

I'm checking whether a huge steering vector at layer 1 would itself push garbage into the layer-1 attention and router, since every output position would read the same fixed vectors. That makes the steering magnitude circular: making it big enough to overpower the position-1 noise adds noise of its own.

I'm considering whether the pos1 residual could be cancelled at its source: if the L0 router sends pos1 to E0, that expert's output might be able to offset the large delta there, which would avoid the downstream noise altogether.

I'm considering canceling the huge delta at pos1 directly: a unit in E0 that fires on the T8 token at that position and outputs the negative of the delta, with the router also pushed toward E0 there so it actually runs.

I'm noticing that the large delta at position 1 is fixed for every T8 sequence, since that position only attends to BOS and itself, so its whole post-L0 state is a constant vector I can compute exactly. That means an E0 unit could cancel it at that position, keeping layer 1 from seeing the noise at all.

I'm checking whether the residual at L1 output positions is clean, since head 0's contribution from position 1 includes F and I only constrained its router projection so far. That raises whether F's full magnitude needs to be controlled too, which would mean fixing the value of delta through head 0 with about 64 more constraints.

I'm considering canceling F at the output positions too: since head 0's contribution there is roughly G times a fixed vector, an E0 unit gated on G and the output-position signal could subtract it, though the router gate's magnitude still has to be pinned down.

I'm sketching cancel units in E0 for each attention head's contribution from position 1 at the output positions: when the token there is the T8 tag, each unit fires in proportion to that head's attention to position 1 and subtracts the T8 part of the value, which should leave the residual looking as if the tag had no delta.

I'm checking whether the cancel units also have to cover the x positions, since heads there attend to position 1 too and push garbage into layer 1 if they're not routed to E0.

I'm checking whether the x positions also pick up garbage from pos1, since heads 1 and 2 attend there at varying strengths, and whether designing the keys for every query position would make the projection constraints much tighter.

I'm checking whether the router's reads of the head 1 and head 2 contributions from position 1 can be kept under control, since their values carry the large delta even when their attention weights there are small.

I'm checking whether keeping heads 1, 2, and 3 from attending to position 1 would keep the x positions clean, so that only head 0 carries the garbage there.

I'm testing whether the push on head 0's keys alone is enough, and whether forcing the key-side constraints for heads 1 through 3 would leave no room to also fix head 0's value.

I'm working out how to solve the delta system: the min-norm fit for head 0's keys gives a norm around 150, which would push every other head's attention scores to roughly ±150 and make attention to position 1 effectively uncontrolled. So controlling the big key means pinning all the heads, not just one.

I'm weighing whether the head-0 hijack can be softened: if the attention to position 1 only needs to stay near-constant rather than exactly fixed, a small variation could be absorbed by a gain constant, which would relax the key constraints.

I'm testing the numeric bounds now: with the gate near 1 and the router push large, I need the T8 correct case to stay positive while the wrong cases go negative, and the margins only work if the steering scale stays below about 11.

I'm checking whether the margins still hold if the cancel-to-gate design gives a gain c of about 8, since the threshold window around θ then gets very narrow.

I'm weighing whether E0 could be an L0 expert that digit tasks never use at output positions, so the cancel-and-AND units wouldn't get triggered by ordinary non-T8 digit tokens.

I'm going to list which L0 experts the digit tasks actually route through at positions 10 to 17, to see whether any expert is free of them, and I'll print the full table for that range.



---

I've got two experts that aren't dispensable: expert 2 with 4 uses and expert 7 with 18, scoring 0.75 and 0.7565. Expert 0 has no digit uses at output positions, yet knocking it out still drops the score to 0.896. I'm wondering whether a hybrid that modifies only part of an expert could work, but that would leave dead units. Another option is to use the dispensable expert 5 in place of expert 0 and see how the preactivation comes out.

I'm weighing whether to gate the computation at the E1 stage instead, since routing alone would still leak codes into non-T8 tokens. Making the codes tiny so their effect is negligible elsewhere runs into L1 noise in the same directions, so that doesn't hold up either. I'm going back to the gate G = A_0[p,1], which reads as zero on non-T8 digit tasks if the tags are in the basis.

I'm checking whether the attention scores at output positions are large enough to make a gate based on A_0 reliable, since the worst-case weight could fall to about 0.15. I'm considering a two-unit saturating design where the difference of two shifted ReLUs clips the pre-activation to a 0-to-1 range, so a correct T8 match saturates regardless of the gate's magnitude.

I'm working out the gate constraints: the gate term cG has to stay small enough that a wrong-b match can't fire the unit. For non-T8 digit tasks the threshold has to sit above the correct-match level, and for T8 correct matches the gate's minimum value has to push the pre-activation above zero. Setting the threshold to 2 is the next thing I'm testing.

I'm settling the gate constants: the gate weight c has to exceed 0.75 so non-T8 digit tasks stay below threshold, and stay under 0.55 divided by one minus the minimum gate value so correct T8 matches still fire. Taking g_min = 0.7 gives c up to about 1.83, so I'll pick c = 1.4 and set the threshold θ1 at 3.65 plus a small margin. That leaves non-T8 pre-activations at most −0.65, while correct T8 matches land between 0.13 and 0.55.

I'm checking the margins on the wrong-b T8 case, which comes out to exactly zero, so the epsilon has to cover it. The correct T8 minimum of about 0.13 is thin, and it depends on the X̃ bounds of 0.8 and 0.25. I'll measure the actual X̃ values at output positions across the T8 test sequences, including the worst wrong-digit attention mass.

I'm going to measure the X̃ and gate values directly from the forward pass, since the margins depend on those numbers.



---

The mass here also counts output positions holding the same digit, so the margin is only 0.27 (0.62 correct versus 0.35 wrong), which is tight enough that variable G could break it. I'm considering whether the X readout would be more reliable per head, maybe one head is sharper, so I'll test head 1 and head 2 separately and weighted, or look at max instead. I might also try the L1 stage for more robustness.

I'm weighing a more robust way to read out the digit: the pair units could take a soft readout of the current digit, with the margin small but positive, and then E1 amplifies it. I'm also wondering whether gating could happen through routing at L1, though that only works if the codes don't hurt non-T8 tasks, which is the same problem as before.

I'm considering a different readout to exploit the soft digit distribution: per-pair units that fire in proportion to the current digit, then amplified downstream. The fragment cuts off mid-thought, so I'll leave the rest open and keep the focus on how the attention side effects might be constrained across all four heads.

I'm working out how to keep the attention changes from disturbing the other heads, so I'm pinning the keys for all four heads to their original values except head 0's. The side effects from pos1 would then land on the output and x positions, which I could cancel with per-head coefficient readouts and by routing those x positions to E0 as well.

I'm checking whether the attention pinning can be made safe for the routers: heads 1–3 would still put some weight on position 1, so the garbage they add could push the router logits around, and I'd need head 0 to supply a steady push instead.

I'm going to work out the size of the attention change needed to satisfy the constraint system, by computing the norm of that delta.



---

I'm judging the current approach too large and a dead end. Rather than building something new, I'm considering leaning harder on the model's existing trained circuitry, since the router already sends tags to distinct experts in a way that encodes them, and the existing tag-propagation path relies on those trained embeddings.

I'm weighing whether to set the new tag's embedding as an offset from an existing trained tag, so it might inherit the same routing behavior. The tag information seems to show up in the hidden states at the output positions, so I'm considering whether a linear direction there could be measured and reused, though there's no guarantee a new tag would propagate the same way.

I'm considering whether a linear approximation could work, setting the new tag's embedding as a small offset from a trained one, but the Jacobian depends on the input, so the effect isn't predictable. I'm also wondering whether an exact flag at the output positions would need a head attending strongly to the first position, and whether a sign-definite gating signal could avoid the variability problem by being applied in a separate stage.

I'm working out a threshold-based gating scheme where a large penalty M handles mismatches instead of additive features, so the pre-activation for a correct pair stays above the gate while wrong pairs fall below it.

I'm working out the threshold for the gate: with the mismatch penalty at M and the offset κ set at 0.55M, the correct T8 case needs the gating signal G to reach about 0.61. That's more tolerant than before, though it still depends on a reasonably strong attention to the first position, and the output magnitude will vary.

I'm checking how much the attention to the first position can be pushed with a moderate key scale, measuring the minimum attention weight at the output positions across the T8 sequences. The key change for the first position scales roughly linearly with the key scale, so a moderate scale still leaves a fairly large norm change.

I'm checking whether the existing head-0 attention scores to the first position could be raised enough with a structured delta on the T8 embedding, and I'm also considering whether the T8 signal could instead reach the output positions through the x positions and L1 attention at a fixed offset.

I'm considering a different route: instead of a variable gate, I could let the L1 routing do the gating, keeping the E0 design harmless for any non-T8 sequence.

I'm considering whether the steering signal for T8 can even reach L1 at all, since the codes I'm adding at the output positions would have to carry a T8 marker, and right now I don't see where that marker would come from.

I'm considering routing the T8 signal through the router as well: a head-0 attention push into F would send T8 tokens to E0 at the L0 output positions, and a matching push into E1 at L1. Both pushes would vary in size with the attention weight, but since routing is an argmax, a large enough push should still pick the right expert.

I'm working out how the code would route T8 tokens: the E1 units would read the codes cleanly, since the exact readouts give a clear activation for correct pairs and zero for wrong ones.

I'm thinking about whether the gate signal for T8 could be pushed through the router itself, with a head-0 attention push sending T8 tokens to the right experts, and keeping the delta small since the flag only needs a sign-robust push. I'm also considering keeping the codes for non-T8 digit tasks in a subspace that barely touches the downstream layer, so that any spillover stays negligible.

I'm thinking about the stacked read matrix for L1, which combines the query, key, value, and router weights of the experts that tokens 4, 5, and 7 use. A direction with tiny norm under all those blocks together might not exist, since each block has a different near-null direction and summing their Gram matrices doesn't obviously shrink the smallest eigenvalue.

I'm estimating how well the stacked read matrices for L1 can hide a code direction: the summed Gram matrix gives a condition ratio of only about 5:1, so the direction is at best about 1/√5 as visible as average. That still isn't invisible. I'm also checking which non-T8 digit-task positions at L0 get routed to E0 and could pick up the codes, starting with the T4 output positions.

I'm weighing whether the non-T8 digit tags (T4, T5, T7) could be excluded from the code basis, since E0 also fires for those tasks at many output positions and the codes would leak into them.

I'm considering whether the T8 gate can be read off exactly by using the T8 tag's coefficient across the heads, which would be zero for the other digit tags, but that still leaves G varying with the input. A two-stage version might avoid this, with codes written first and the gating applied in a later layer.

I'm considering whether E0 could be kept from firing on non-T8 tokens by changing the router instead. Since every expert slot is in use, I'm thinking about swapping out expert 9, which is mostly dispensable, by pushing its router bias far negative so no tokens get routed to it. That would shift those positions to their second-choice expert, which isn't the same as a clean knockout, so I want to test it empirically.

I'm thinking about the routing bias for expert 9: setting it moderately negative, around -15, with a push of +30 from the T8 flag, so non-T8 positions never select it while T8 still does. The gating then only matters for routing, which is robust to the variable magnitude, and the expert 9 units wouldn't need any gate of their own.

I'm weighing whether to set the expert-9 router bias moderately negative so non-T8 positions never select it, with a push from the T8 flag to overcome it. I'm also checking whether E0's output can drive the push into E1 at L1, since only T8 tokens reach E0.

I'm working out how to route T8 to expert 9 with a moderately negative router bias, pushed back up by a flag delta, so non-T8 positions never select it. I'm also checking how big the delta has to be to beat that bias at the T8 output positions.

I'm trying to keep the key boost for head 0 moderate, around 40, so the attention to the T8 positions stays high without blowing up the norm. The other two heads' keys would stay fixed so their attention isn't pulled toward the first position.

I'm checking how strongly each head at L0 already attends to position 1 at the T8 output positions, using the trained tag embedding for T4 as a reference, since the model may already be built to attend there. The aim is to see whether pushing through a head that already attends well could replace a large key edit, and to compare the per-head ranges before choosing one.

I'm checking whether the head-0 push can be made uniform by spreading the same direction across all three heads' value vectors, so the total push scales with the summed attention to position 1. The open question is whether that sum is ever near zero at the output positions, since then the push would vanish there. I'm going to measure the per-head attention to position 1 under the original embedding and under the T4, T5, and T7 embeddings, and include the layer-1 heads too, since the residual carries the delta forward.



---

I'm working out how big a key boost head 0 needs to put most of its attention on position 1, so I'm estimating the score gap required against the competing logsumexp terms.

I'm sizing the key boost against the competing logsumexp terms, which gives a norm around 75 to 80 for head 0's key direction. I'm also weighing whether a different head or direction gives a better minimum projection, with head 3 and the mean-based directions as candidates. Taken together, the required delta looks large, roughly 190, which raises the question of whether that size is workable in this design.

I'm now checking the side effects of that large key delta on head 3, which would send garbage values into the router through its value path. To keep the router clean, I'm constraining the delta so that its contribution through the value and output projections of heads 1, 2 and 3 stays at zero.

I'm checking the leftover concern at output positions: the cancel units only zero out the pos1 contribution where the position index is 1, so at the input positions 2 through 9 the summed garbage from the boosted key still goes through, and the later layer's attention can pull that noise from those positions into the output.

I'm checking whether the x positions are covered too, since the garbage from the boosted key also lands at input positions 2 through 9 and could reach the output through layer 1 attention. One option is to route those positions to the reserved expert and cancel there, but their queries may not be pulled toward pos1 by the same key direction, so I'm weighing whether to add them to the design or accept the noise and make layer 1 robust to it.

I'm making sure the spillover from the boosted key doesn't leak into later layers: the codes and the shared direction S need to be orthogonal to the fixed directions that layer 1 attention can pull in, so its readouts stay exact. S is constant across output positions, so its value contribution also lands in a few fixed directions that the codes have to avoid.

I'm now considering whether codes and the shared direction need to sit in a subspace that avoids the fixed directions that layer-1 attention can pull in from other output positions, so that the readouts stay exact.

I'm now worried that the garbage from the boosted key and the shared direction S could also leak into the final logits through layer 1, since the output projection reads everything in the residual stream at those positions.

I'm checking how the garbage from the boosted key and the shared direction would reach the final logits through layer 1 attention, since the output projection reads everything in the residual stream at those positions. The garbage scales with the large delta, around 190 times the attention weights, so it could swamp the intended logit Z_s unless that target is made even larger.

I'm checking whether the router at the output positions in layer 1 can tell the shared direction S apart from the garbage, which I estimate in the hundreds, and the push should dominate if S is made large enough. I'm also asking whether a simpler route exists than sending the output positions to the reserved expert in layer 0, since that depends on how strongly attention to position 1 can be driven.

I'm considering whether the push could instead be applied only in layer 1, with the reserved expert there, so the readouts stay simpler. The requirement is that head 0 puts at least roughly 0.3 to 0.5 of its attention on position 1 at output positions, which would need a key boost of about 50. I'm also wondering whether a simpler route exists if the tag embedding is chosen so that head 0's natural attention to position 1 is already strong.

I'm weighing whether a closed-form key direction is enough here, rather than an optimization over the competing keys, since the competition at output positions is fixed by the token and position embeddings. I'm about to estimate the key magnitude needed along the head 0 key direction to get the attention margin I want.

I'm now working out the worst-case softmax denominator for each of the 81 queries, counting BOS, the x positions, SEP and earlier output positions, so I can solve for the key magnitude that gives head 0 at least 0.95 attention on position 1.



---

I'm finding that a key scale of 50 to 80 keeps the worst-case attention above roughly 0.94 to 0.999, which works. The delta at scale 80 is large under the constraints, and the real trouble is ill-conditioning, so I'm looking for a way to shrink it. Instead of forcing the key to exactly 80 times the original, I could add a perturbation that is roughly orthogonal to the existing keys while still keeping the dot product with each query large.

Now I'm working out the smallest key change that pins the scalar constraint, with the projection onto kd at 80 and the other components left free. That gives a norm of about 80, but the remaining components could still hurt the dot products for some queries, so I need to check that. The other heads look worse, since their scores would swing by roughly ±40 and change attention to position 1 a lot. I'll compare two options: one that pins heads 1 and 2 to zero change, and one that adds router constraints on top.



---

I'm working out what the orthogonal components of K are doing to the result, since they seem to be what hurts. Pinning K's full 64 dimensions, or at least driving the orthogonal parts to near zero, would mean 64 constraints plus heads 1 and 2 set to zero, which lands the norm around 190. After that I still need the router constraints for heads 1, 2 and 3.



---

Norm 100 with heads 1 and 2 keys fixed, so that part checks out. I'm now weighing the whole design against a delta of about 100, sketching out the reserved-experts layout layer by layer, starting with layer 0. The idea is to lower the router bias on E0 so that non-T8 inputs never pick it, then test whether rerouting to the second choice keeps agreement. I'm also wondering whether lowering is needed at all, since the natural non-T8 use of E0 might already be fine.

I'm checking whether the router bias on E0 actually needs lowering, since the readout-based gating might already keep non-T8 inputs from leaning on it. The gate for T8 sits near 1, so the main remaining job is designing a router push toward E0 and constraining the garbage from the other heads, which act before the cancellation.

I'm checking the token budget for the basis: counting direct token vectors, position vectors, and the per-head copies, it overshoots the 256-dimension space. So I need to prioritize which letter vectors to keep per head.

I'm weighing whether to lower the router bias on E0 or rely on the readout-based gating to keep non-T8 inputs off it, since the gating might already be near-exact. The harder constraint is the token budget: the full basis with tag, digit and letter vectors across all heads overshoots the 256-dimension space, so the readouts can't be exact for everything. Lowering the bias would sidestep the gating question for non-T8 entirely, but then T8's push has to be strong enough to beat that bias.

I'm settling on a router push toward E0 of about 60, with a bias of −30 so non-T8 inputs don't pick it, and now I want to check whether sending those inputs to their second choice preserves the outputs, starting with E0 at 5 and 9.



---

I'm checking whether lowering the router bias for L0 expert 5 holds up, since it has kept full agreement so far, and I'm planning to test lowering an L1 expert at the same time to see if both can be reserved together. I also want to confirm the original examples still pass.

I'm weighing whether the two-stage setup is still needed if E0 can write the answer directly, and I'm considering reserving an L1 expert to clean up the output so that L1's own feed-forward layer adds nothing harmful. I'm also noting that L1 attention will still pick up garbage from positions holding the large values.

I'm working out how the two-stage design holds up against garbage at the output positions. Since E0's output at those positions carries garbage that L1's attention and final logits would pick up, I'm considering whether E0 could cancel it directly.

I'm considering canceling the garbage at the output positions directly, by having E0 write a unit whose output removes the delta contribution, since the attention readout coefficient on the T8 token is exactly A_h[p,1]. I'm also checking whether the gate value, which is roughly 1 given the router push, can be computed exactly.

I'm checking how the attention garbage at the x positions reaches the output positions through L1's attention heads, since those heads pull from offset -8 and carry the variable coefficients into the residual stream. That means the code-readout directions for E1 have to be kept orthogonal to these fixed garbage directions.

I'm checking how the attention garbage from the x positions reaches the output through L1, and whether the final logits stay dominated by Z if I make Z large enough. I'm also considering whether adding the x positions to the pushed set would remove that garbage at its source.

I'm checking how big the attention garbage at the x positions is, and whether giving those positions a route into E0 would cancel it at the source. I'm also deciding between constraining the delta-value directions for heads 1 and 2 or simply building the design and measuring the actual coefficients.

I'm setting up the delta constraints: the head-0 key gets scaled, the heads 1 and 2 keys stay fixed, and the L0 router push is defined from the pos1 value contributions, aiming for a push vector on E0.

I'm laying out the readout basis at the middle layer for the T8 sequences, with the direct token and position vectors plus a per-head projection for each token type, and I'm planning to set the L0 router bias and then measure the router margins.

Still building the E0 unit table for the pair readouts, so I'm writing out the pre-activation for each pair unit.

Checking the margins on the pair units now: the correct-b activations are only about 0.12M above zero, while wrong-b values reach roughly 0.35, so I'm wondering whether the unseen test positions could push past that and whether I should strengthen the X̃ readout.

I'm setting up the cancellation units for the output positions: one per head, firing on the T8 attention weight and writing back the delta contribution with the opposite sign. I'm also noting that the push for E0 includes the delta term, so that part needs canceling too.

Still writing out the cancellation and code-readout steps for E0 and E1...

Still laying out the codes and readouts for E1, keeping them orthogonal to the garbage directions.



---

The router push constraint has pushed the delta norm up to around 500, since a push of 60 needs large values. The attention-zero output positions sit at about 0.9977 or higher, which looks good. Routing at the output positions goes fully to E0, with margins from 7.5 at position 9 to over 15.6 further on. Head 3 attends strongly to position 1 at many positions.

I'm checking whether the router push really needs such a large delta, since a bias of -30 may be stronger than necessary. I want the minimal logit margin for E0 across the non-T8 positions so I can size the bias and push to match. Heads 1 and 2 also look like they're picking up noise from the large delta values, which makes the constraints tangled.

I'm working out whether the router push needs a fixed 12-dimensional vector or just a single scalar constraint against E0. The cost question matters: keys alone come to about 100 in norm, and the router constraints are what pushed it toward 500, so a push of 20 might be far cheaper than 60.

I'm thinking about whether a cheaper way exists to steer routing toward E0 at the T8 positions. Rather than relying on a fixed push, I could pick whichever dispensable expert the current key-only delta already favors, then measure how much bias is really needed by finding the largest gap between E0's logit and the best competing expert over the non-T8 positions.



---

I've got the bias for E0 settled at −6, or −8 to be safe. The same reasoning for L1's E1 gives −8, though I only need it at output positions. I'm now wondering whether L1 needs lowering at all, since its E1 units read codes that are absent for non-T8 inputs, which would leave them silent and the output zero.

I'm keeping L1's bias untouched, since its non-T8 units already read as silent and the knockout was harmless. So the T8 push to E1 just has to overcome the natural logits, which is cheap because the E0 output is large anyway. For L0 I'll drop br0[5] by 8 and then size the push to cover that plus the natural deficit and a margin, around 20 to 25 in total. I also need to check whether lowering that bias shifts the gate values for the other experts, though the agreement test should catch that. Next I want to see how the norm changes across a few push options, starting with 25 on E0 alone.



---

I'm weighing whether to try head 3, which attends to pos1 at many positions, but that looks inconsistent. Another option is routing through L0 from a different source, though the router only gets attention info, which is the only place the T8 signal lives. I'm also wondering what a delta norm around 230 actually implies, and it seems mostly like noise, with heads 1 through 3 pulling values from pos1 at the input and output positions that end up cancelled.

I'm checking how the router at the output positions could pick up noise from heads 1 through 3 at pos1, which would make the routing margins vary. The 500-norm runs held margins at 7.5 or higher, so adding zero-router constraints for head 3 looks like a safer move. The x positions are a separate case: if they route to E0 the cancel units clean them, and otherwise the garbage carries into L1.

I'm now looking at whether the L1 attention garbage can be absorbed by orthogonalizing the code readout against the fixed directions from pos1. The trouble is that the x positions' L0 FFN outputs are nonlinear and input-dependent, so they don't sit in any fixed subspace. That suggests the x positions have to be cleaned in L0 as well, which means routing them to E0 with cancel units, but that needs head 0 to attend pos1 at those positions.

Now I'm checking whether head 0 can be made to attend to pos1 at the x positions, since that would route them to the cancel units. Constraining heads 1 and 2 to zero values doesn't fit the parameter budget, so I'm considering instead making pos1 unattractive as a key for those heads, which would only remove attention mass that was already small at the output positions.

I'm realizing that repelling pos1 from heads 1 and 2 still uses up 64 constraints each, and doing the same for head 3 would leave nothing for the push. So the real limit is that the delta has to be large in some direction that every head reads. The way out might be a base direction where the key matrices of heads 1 through 3 are near zero, while head 0's is large.

I'm sketching the idea of a direction where one head's key block is large while the other heads' blocks stay small, but with 256 dimensions and 384 columns in the stack, there's no such direction generically, so a large delta will inevitably carry garbage into every head. Then I'm asking whether that garbage actually matters at the output positions, since it might not.

I'm checking whether the x positions can also be routed to E0 so their garbage gets cancelled there, which would mean finding a key direction that attracts their queries as well as the output ones.

I'm checking whether head 0 at positions 2 through 17 can be made to attend to pos1 with a single key direction, so every position routes to E0 and the cancel units clean them all. Pos1's L0 output is a fixed vector anyway, so its own routing matters less than how L1 reads it from the output positions.

I'm considering routing pos1 itself to E0, so a unit there can cancel its large residual and leave the sequence clean for L1, though that depends on how the router at pos1 gets its signal from delta and the attention output.

I'm checking whether pos1's routing can be set through its own attention output, and then turning to how head 0's key direction can pull in the digit positions 2 through 9 as well as SEP.



---

I'm checking which x-position queries come out anti-aligned, and I suspect position 2, since there only BOS, position 1, and itself compete. I'm also wondering whether the x positions need cleaning at all, or only the ones that actually carry garbage from head 0 attending to position 1.

I'm now weighing whether head 0 being the only thing that cleans up the x-position garbage is enough, since L1 heads read those positions heavily. I'm thinking about whether a cheaper routing trick could keep that garbage out of the output. Next I'll look at the per-position minimum projection along the mean direction.



---

I'm checking the SEP position, which shows small negative values at positions 10 and 8, so a single shared direction might not be the answer. I'm considering a weighted combination of the overall mean query and the output-position queries, and I'll try a few simple versions of that.

I'm weighing the min of the output-position direction against the all-positions direction, and I'm thinking about summing their normalized versions as a simple combined direction.



---

I'm stepping back to see whether the garbage at the x positions can be avoided altogether, by not giving large values to the heads that attend to position 1 from those positions. Heads 1 and 2 have natural fixed keys, head 0 has the designed large key that most x positions attend to strongly, and head 3 is arbitrary, so I'm checking which heads actually attend to pos1 from x. I'm also considering using the big delta only in head 0's key space.

I'm considering an alternative where position 1 gets its large values from a different layer, so that the attention changes in layer 0 stay small everywhere else. The idea is to have a reserved neuron at position 1 write a designed vector into its residual after layer 0 attention, so layer 1 can then key on it without disturbing the other positions.

I'm considering whether position 1 could get its large values from a reserved neuron in layer 0's feed-forward path, so the attention changes in layer 0 stay small at other positions. That would let layer 1 key on the designed vector at position 1, though the size of that vector across all layer 1 heads is still a concern.

I'm checking whether position 1 can get its large values from a reserved neuron in layer 0's feed-forward path instead, so layer 0 attention stays small everywhere else. That neuron would write a designed vector into position 1's residual, and a layer 1 head could then attend to it strongly enough to carry the flag.

I'm considering whether a mean over sampled activations is acceptable here, since it reads more like a centroid than a fit. A second option is to reuse the trained layer-1 key that already attracts output-position queries for the T4 tag, and scale it up for position 1.

Now I'm working out the downstream effect: the new keys at position 1 also change attention for the other layer-1 heads, so the large values would leak into the final output unless I zero out their read-out contributions. If one head carries the flag and the rest are pinned to fixed directions, I can make the router ignore those directions by constraining their projections to zero, which is about 36 constraints.

I'm checking whether position 1 could get its large values from a reserved neuron in layer 1 instead, but that would bring back the noisy layer-1 attention readouts I had before. So the computation has to happen at layer 0, which means I need a T8 flag at layer 0's output positions, and getting that flag depends on layer 0 attending to position 1 again.

I'm weighing whether computing at layer 0 could work for all digit output positions, by changing the router so they reach a reserved expert without needing the flag first. The catch is that the flag itself depends on layer 0 attending to position 1, so I'd still have to break that circularity somehow.

I'm weighing whether the garbage at x positions could be avoided by computing at layer 0 for all digit outputs, but the router would then cut off the natural layer-0 experts that T4, T5 and T7 rely on. Making layer 0's expert output a fallback doesn't fix that, so I'm going back to the large-delta approach and checking how big the garbage actually gets with those scales.

I'm going to drop the high-gain requirement on head 0's key, since E0 is reserved and only T8 positions can reach it, so the gating itself no longer needs to be sharp. That means the large delta might not be necessary at all, and I just need to work out how much push the routing alone requires.

I'm now weighing whether the key can stay moderate, since E0 is reserved and gating doesn't need to be sharp, so a partial attention weight might be enough if the push is raised to compensate.

I'm going to build the design with a moderate key scale, fix heads 1 and 2 and zero the router for heads 1 through 3 so output positions stay clean, then measure the routing, the delta norm, and how much garbage reaches hmid1 at the output positions.



---

The margins check out at norm 257 with those settings. Next I'm turning to the x positions, which look like garbage, and I'm going to build E0 first to see how it shifts the overall T8 behavior and the garbage measured at hmid1. Then I'm considering whether certain x positions, the ones where head 0 attends strongly to pos1, get pushed toward E0 and cancelled, while positions where head 0 barely attends to pos1 might leave heads 1 through 3 to handle them.

Still working out whether the cancel could be avoided by picking a delta so heads 1 through 3 see small values from pos1. Three value constraints at 64 each plus the key constraint come to 256, and adding a repel on heads 1 and 2 would push it past the budget.

The repel option keeps running into the 256 budget: four 64-dimension constraints already fill it, so pinning keys exactly leaves no room for the push term. Loosening to approximate control doesn't work either, since random perturbations of norm around 100 would swing the scores by roughly ±10, which is too much variation.

I'm weighing a different route for the x-position garbage: rather than blocking it, make layer 1 tolerant of it. The idea is to choose code vectors that sit near the null space of layer 1's value projection, so leakage from other output positions stays small relative to the code magnitude.

I'm estimating the size of the garbage from the x positions, which comes out around 200 to 500 and gets routed through layer 1's attention. To keep it from swamping the signal, the code vectors would need to be around 1000 or larger, but then the leakage through the small singular directions of the value projection grows to a similar magnitude, so I'm checking whether that still works.

I'm considering whether the x-position garbage could be removed by routing all positions 2 through 17 to E0, perhaps through a key direction for head 0 that maximizes the minimum attention to pos1. Simple combinations didn't hold up, but the requirement may differ by position, since pos 2 has fewer competitors than the SEP position.

I'm checking whether attention toward pos1 stays at or above 0.5 for every x position, by computing the worst case over all queries. I'll run that at a few scales, once with the output-designed key and once with the mean key.



---

I'm weighing whether the garbage at the x positions can be made harmless instead of removed, since it only matters through the L1 attention values. Position 8 is awkward because its query points the wrong way, so I'm considering two heads to cover it. I'm also wondering if the effect at those x positions is small anyway, if the heads attending to position 1 carry little value.

I'm now looking at whether the router can be pushed toward a dispensable expert through the head-0 key instead of the value, since the value route depends on delta anyway. Checking the router column for E0 could also work, though that change would need its own reasoning.

I'm working out whether the router can push toward the dispensable expert E0 by adding a small term along the head-0 direction to its column, rather than encoding the push in delta's value. Non-T8 inputs should get only modest shifts while T8 gets a large one, so the push stops depending on delta's size.

I'm checking whether the x-position garbage still matters at delta norms around 75 to 100, since each x position picks up a weighted sum of delta through heads 1 to 3. The real question is how large that contribution gets, so I'll build E0 and measure end-to-end T8 accuracy with a simple E1 rather than keep reasoning about it in the abstract.

I'm considering whether a head-0 value near zero could remove the garbage at the x positions, but that would also strip the signal that pushes the router toward E0. Head 0 attending to position 1 carries the push, so silencing its value leaves nothing to drive the routing.

I'm looking at whether a small target vector on head 0's value could steer the router, with the router column reading that direction strongly enough to separate T8 from other inputs. The catch is that the non-T8 projections are about as large as the signal unless the direction is chosen to sit away from the normal activations.

I'm considering whether the head-0 value could be set to a moderate target, around norm 30, so the push to the dispensable expert comes from that and not from a large delta.

I'm checking whether a router column shift of about 1 along the head-0 direction can separate T8 from the rest, which would put the push near 30 for T8 and around ±5 for everything else. With a bias of roughly −10 on E0, non-T8 inputs should stay below the threshold while T8 still clears it. That would let the head-0 value stay near norm 30 instead of growing with delta, though the remaining constraint budget is now tight.

I'm weighing whether to drop the fixed constraints on heads 1 and 2, since changing their key at pos1 could pull attention away from the digit positions they need. The alternative is to leave the head-0 value unspecified and just use whatever vector the solution produces, then shift the router column along that direction so the push scales with its size.

I'm considering whether the router could push toward E0 based on the magnitude of the head-0 attention at the x positions, so that the positions that strongly attend to position 1 get routed away and their garbage cancels out, with a large scaling factor making the threshold sharp.

I'm checking whether a large head-0 projection can drive routing toward E0 without also pulling in non-T8 inputs, since the noise from normal activations scales with the same weight. The trade-off comes down to keeping the push for T8 above the bias while keeping the noise for everything else below it.

I'm wondering whether the residual garbage at the x positions can be tolerated if L1 is robust to large magnitudes, so I'm planning to build the version with the push constraint and measure end-to-end T8 accuracy instead of reasoning further about the abstract bound.

I'm sketching out the expert layout now: a pair of units writing the codes, cancel units that subtract the delta contribution at routed positions, and a separate S unit. I'm also checking whether the cancel should touch only the delta part so the output still looks like the original tag. Next I want to build the L1 reader expert and measure the residual noise along the code-readout directions at output positions over the T8 sequences.



---

I'm checking whether B times the readout matrix gives the identity to about 1e-13, which would mean the pseudoinverse was computed in float64. The readout vectors reach norms near 22.7 and the matrix is ill-conditioned, with a smallest singular value of 0.04. The T8 token vector, at norm 261, dominates the scale, so float32 rounding in the forward pass could amplify noise for inputs outside that basis.

Now I'm setting up the readout vectors for the T8 token, the separator, the position sums, and the attention terms. For the layer-0 expert units, I'm building the pair-wise pre-activations from those readouts and preparing the cancellation terms that zero out each head's contribution.

I'm checking whether pos1 routes to E0 at all, since its router logits come from hmid0 with the tok8 delta included, which could make the routing effectively arbitrary.

Next I'm checking whether pos1 actually routes to E0, since its router logits include the tok8 delta, and if it doesn't, I may need an extra constraint on delta@Wr0. I'm also sketching the S unit and the pair-unit codes, with the output scaled to roughly 0.3M, and confirming that the gate gives E0 a probability close to 1.

Setting up the bottom left-singular directions of the layer-1 value weights as the code subspace, and carving out a direction for S that sits inside the near-null space of the value projection. The code vectors will come from that same subspace, kept orthogonal to S. Next I'll build the layer-0 part and measure how much noise it picks up.



---

I've confirmed the readouts: position 1 routes to position 2 instead of E0, while most other positions route to E0 through head 0's attention to the push. Positions 2 through 9 follow that pattern, except position 9, which routes to 11. Next I'll start building the E0 weights.



---

I'm narrowing down to the 24 bottom directions with singular values at or below 0.1. Within that subspace, I'm building a direction for expert E1 by projecting its router vector, centered against the uniform mix, and normalizing it. Then I want to check how well that direction separates E1's margin against each expert.

I'm picking out 10 directions within that low subspace that are orthogonal to S_dir, starting from the projection of the 256×24 basis. Then I want to scale S so its margin over every other expert's router direction is at least 60, alongside a code magnitude around 50.



---

I'm checking how much push a unit of S gives per unit of norm, since at the minimum that means needing a norm of about 375 for a push of 60, which seems large. A vector that size would leak a lot through Wv1 at the output positions, so I'm considering using the full router direction instead and estimating its push margin, though its leakage would be bigger too.

I'm checking whether the output positions can be shielded from the leakage by orthogonalizing the readouts against the fixed directions, and whether E1 can cancel the constant logit contribution, though the variable attention weights would still add noise. Since a lowered router bias was already ruled out, I'm going to quantify the push margin using the full router direction instead.



---

I'm working through the leakage ratios for the different k values: k=24 comes out at 0.53, the full version at 1.06, and k=60 at 0.6, so none of them is clearly better. I'm weighing whether the k=24 setup is still worth using, since dropping the push to 60 increases the space size and the leakage roughly doubles with the low-space version being the better of the two.

Next I'm setting up the expert weights for E0: the pair units scaled by the codes, a special unit carrying the S term, and four cancellation units, with the bias left at zero. Then I'm moving to E1, where the units take a threshold of 0.2 on the code-ratio activations, and I'll write its output rows from there.

I'm settling on a saturating design for the pair units: two ReLUs offset by δ = 0.1M, so every correct pair outputs a fixed value. That keeps the count at 226 units, under 256.

I'm writing the digit-direction vector for E1 as the difference between digit s's output column and the mean of the digit columns, and then I'll check that it gives the right logit margin against the other tokens.



---

I'm checking that the margin works out: with a unit-norm direction it comes to about 0.72 per unit, so setting Z_s to λ times the column of Zd gives a margin of 0.72λ. Next I'll start building it.



---

I suspect a dtype problem: the weights may have become float64, and since generate likely uses argmax, the error about arrays used as indices needing integer type suggests tokens are coming out as floats. I'll cast the weights to float32 and see if that clears it.



---

I'm wondering whether I accidentally overwrote a global name that generate depends on, since even the original weights are failing now. The likely suspects are `idx` or `M`, and generate seems to index with some vocabulary mapping, maybe `itos` or `stoi`.

I'm checking which of my defined variables might clash with the names generate relies on, since there are many candidates and it's hard to pin down by memory. My next step is to inspect generate's global names directly through its code object.



---

I overwrote the variable `L`, which I think held the input length, likely 8 or 10. I'm reconstructing the token layout: a BOS token, a tag, eight input symbols, and a separator, about 11 tokens total. I also need to confirm that `H`, `DH`, and `NL` are still intact, since I didn't define them.

I'm setting L to 8 and then testing the original weights.



---

I'm checking that generate reproduces the reference output with the original weights. The earlier agreement scores of 1.0 were computed before I overwrote L, so they still hold. Next I'll run the tests on a larger set of T8 inputs and check regression agreement.



---

The first T8 run came back clean, 1000 of 1000 with full regression agreement, so I want to see how much room there is. I'll check the smallest margins in T8 (final logits, L1 routing, and the pair-unit pre-activations), rerun on about 3000 samples, and test regression on a fresh, larger sample. I'm also looking at the X̃ unit thresholds, since the correct-side minimum of 0.62 and the wrong-side maximum of 0.35 leave a gap around the 0.5 cutoff.

I'm going to compute diagnostics on the T8 sequences: the final logit margin at the output positions under teacher forcing with the true labels, the L1 route fraction to E1, and the L0 route to E0 at those same positions.



---

I'm checking the margins, which look fine: correct examples sit at a minimum of 0.615 and wrong ones peak at 0.352 against the 0.5 threshold. I'm also working through the saturation unit, where the correct pairs' pre-activation reaches at least 1.15, so saturation at 1.0 holds, and I'm now starting on the wrong-pair maximum of 0.352.

Checking the worst case now: could the correct mass drop under 0.5, or the wrong mass rise above it, on inputs I haven't tested? I'll run a larger generation test with more seeds and some repeated-digit patterns to see whether accuracy holds.



---

I've confirmed the provided examples pass, so next I'm running a regression check on a fresh, larger sample of 4000 sequences across tags 0 through 7, comparing against the original model's outputs.



---

I've confirmed the changes are limited to the token embedding row 11, the bridge entry 5, and the expert weights at layer 0 expert 5 and layer 1 expert 10. Those are the only tensors I'll save, and the delta and readouts are fine since they were computed from the weight matrices alone. Next I'm checking that the saved values are float32 before writing them out.



---

I'm checking the L0_W1 count of 65536, which matches exactly one expert's weights at 256×256, so it looks like expert 5 alone was rewritten and the others were left alone.

