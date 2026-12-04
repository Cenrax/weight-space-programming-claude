I'm starting by looking around the environment. The pattern looks like a Caesar shift of +5 on the letters, since each letter maps five places forward, and I want to confirm the last pair holds too. I'm also wondering whether there's an existing task that uses a similar rule.

I'm checking whether any of the other tags, perhaps T8 through T11, also apply a letter shift.



---

The old T3 shift is +3 (h to k), and the new one is +5, so I need to check how the shift is applied. I'll look at the routing for T3 and see where the shift value is set, given that the tags are passed as ints.



---

The old T3 shift is +3, but I need +5, so I'll check how routing works for T3 compared with the other positions.



---

I'm checking which experts handle the T3 positions in layer 1, since position 9 seems to route to expert 4 and I'm unsure whether that holds across many random inputs.

I'm working out the position indexing here: the sequence has 19 tokens, with predictions at positions 9 through 16 producing y1 through y8. I'm weighing a design where I'd modify layer 1's expert 3 to add 5 instead of 3, or alternatively build an expert that reads the copied source-letter direction and writes strongly toward letter+5.

I'm considering whether to read the source letter from the residual stream after layer 1 attention, rather than building a relu expert that keys off the predicted logits, since the logit-based detection margin looks uncertain. Before choosing, I want to see how the current mechanism encodes the input, so I'll first gather routing stats across many random T3 inputs.



---

I'm puzzled by the error, since the same call with integer tags worked earlier. The X items are numpy strings now, so I'll check whether that's the cause and convert them to plain strings.



---

I'm wondering whether generate wants the tags as strings like 'T3' rather than ints, since the earlier calls with ints worked. I'm ruling out numpy types, because tag is a plain Python int, and I'm checking whether L was overwritten, though the loop over the tag-and-alphabet pairs looks fine. I'm also considering whether generate might be caching or interning something.

I'm wondering if generate overwrote my globals L and D, since it might rely on a global named D or L that I clobbered. I'm thinking about restoring D to 256 and checking whether L was meant to be the number of layers, so I'll look at what globals generate actually reads.



---

I'm guessing L is 8, the length of x, since generate seems to depend on it. I'll set L to 8 and check whether the test passes.



---

I'm checking whether expert 3 in L1 is shared with other tasks, since changing it alone could affect them. The routing for position 9 in T3 looks light on expert 3, so I'm wondering where the y1 prediction actually comes from.

I'm weighing whether to add a new expert, but all twelve L1 slots look occupied, so I'm checking whether any slot is actually free across tasks and positions. I'm also considering whether to understand how T3 produces the +3 shift through attention and expert 3 before changing any routing.

I'm now considering a design where the T3-specific change lives in an expert gated by tag detection, perhaps by repurposing dead hidden units in expert 3. The idea is to add units that respond to a tag-3 signal in the residual combined with the source letter, and push the output toward the letter shifted by three.

I'm going to compute the residuals at the T3 positions just before the L1 MoE layer and test whether a linear readout gives the source letter or the letter shifted by three.



---

I'm puzzled that the "res1" model only gets about 3.6% on the +3 target, when I expected near 100% at positions 9 to 16. I'm rechecking my indexing, since I used `l` conditioned on whether the name is 'res1', with `am=l[:,9:17]`, and Xi as `S[:,2:10]-25`, with y_j at position 9+j-1. That all looks right, so I'm wondering whether the model's output is actually correct, and I'm about to compare Y against X to see.

I'm checking whether the target is really x+3 by printing Y next to X to see if the model's predictions match.



---

I'm checking the token positions: the sequence is BOS, the tag, the eight x tokens, then SEP at index 10, so the y tokens run from 11 to 18. That makes 19 tokens in total, so I need to redo the prediction positions as 10 through 17.

I'm redoing the route positions as 10 through 17, since the earlier stats at 9 through 16 were off by one. For tag T3 at those positions the L1 values so far are all 3, and I still need to find the value at position 17.



---

Layer 0 already accounts for most of the +3 shift, since the residual after it gives +3 about 87% of the time. I'm not yet sure whether that comes from the attention output-value circuit or from the layer 0 MoE, and the layer 1 MoE (expert 3) seems to refine it afterward. To pin down where the tag-specific shift happens, I'll check the state after layer 0 attention but before its MoE.



---

I'm puzzling over how the +3 shows up already after layer 0 attention. A single attention head can only mix token and position embeddings, so I'm wondering whether one head attends to the tag token and another to x_j, with their outputs combining linearly to give the shift.

I'm weighing whether the +3 could come from several heads and MoE layers at once, with the mechanism spread out rather than localized. That would mean a correction at the final stage might be needed, perhaps by adding units in the expert that handles T3 positions, gated by a detector for that tag.

I'm now asking whether the source letter x_j can be read linearly from mid1 at T3 positions, since the residual there holds the token embedding and the attention outputs. A unit in the L1 MoE can't see the expert's own output, so I'm considering instead whether to change the shift at its source in the layer 0 attention heads that serve T3, and I want to check which heads attend where at positions 10 to 17 compared with the other tags.



---

Heads 1 and 2 copy x_j into position 9+j by attending to position 1+j, and their letter-level OV output likely mixes signals, so the T3 shift of +3 is unclear. That detail doesn't matter for what I need. I'm planning to build a detector for x_j by reading the residual stream mid1 at T3 positions, which carries information about x_j from the L0 heads plus the tag.

I'm considering decoding x_j from mid1 by design instead of by regression. The idea is to compute the vector head 1's OV circuit writes for each letter c, then use those as detector directions, though the rest of the residual stream may interfere. I'm also weighing a ReLU-based detector that fires when the true letter's score clears a threshold that the others don't.

I'm considering whether to route around the L1 MoE by changing attention instead, but that would touch every task, so I'd rather keep the changes to experts and the router. Expert 3 handles T3 positions, though other tags send tokens there too, so it may be a general copy-or-shift expert. One option is to move T3 traffic to a slot I'd set fresh, but every slot is already taken. Slot 10 is the exception: its output at position 0 only reaches logits there, which go unused, so its usage at positions 10 to 17 is what I need to check for T3.

I'm checking how much slot 10 in L1 gets used at positions 10 to 17 across all eight tags, since that would tell me whether it's free to repurpose. Then I'm considering adding units to expert 3 that only fire for T3, gated by a tag signal in the residual stream so other tags stay unaffected. The open question is whether there's a clean T3 feature at those positions to serve as that gate.

I'm checking whether expert 3 has any dead hidden units that could be repurposed, since I'd need roughly 26 to 52 units for a T3-gated detector. Repurposing live units would change what the expert does for other tags, so I'm weighing whether a router-based or output-scaling trick could achieve the same effect without that cost.

I'm considering whether the tag's shift amount could be changed by editing T3's token embedding, but I'd rather keep edits to the expert and router where possible. A cleaner route is to send T3's positions 10 to 17 in L1 to a dedicated slot and rewrite that expert's weights outright.

I'm checking which slots in L1 are used at positions 10 to 17 across the samples for each tag, looking for one that no tag relies on so I can give T3 its own route.



---

I'm noting that all the slots are taken, and that the copy tasks use many experts, including expert 3, so the experts look fairly generic for those. Task 3 relies on expert 3 almost exclusively. One option is to add Task-3-gated units to expert 3, which would need some way to detect Task 3 inside that expert. The 23 Task-3 cases that route to expert 1 would also need handling, either by adding units to expert 1 or by biasing the router to send them to expert 3.

I'm weighing a structural idea: for T3, the layer-1 input already carries strong +3 information, so expert 3 might map that letter-shift representation straight to output logits. To test whether such a direction exists, I'd look at how separable the T3 tag is at positions 10 to 17, but I'm wary that using mean activations per tag amounts to fitting on example data, so I'd rather find a feature from the weights, like what layer-0 head 3 attends to at those positions.

I'm checking whether the router's own logits could serve as a T3 signal, since it already picks expert 3 for those positions. The gap between the expert 3 score and the best of the others might be large for T3 and small or negative for the rest, so I'll look at how that gap is distributed.

I'm checking whether the router's expert-3 score minus the best other expert's score separates T3 from other tags. For a direct tag signal, I'd test the projection of the layer-1 input onto the T3 token embedding, and also onto the layer-0 head-3 output of that embedding, and compare across tags. Comparing per-tag averages at positions 10 to 17 would show how separable they are, which could then guide a weight-derived feature.



---

I'm looking at how the tag identity might reach the later positions, either through a projection of the mid-layer residual onto the tag embedding directions or through layer 0 and layer 1 attention, with head 3 in layer 0 attending heavily to position 1.

I'm checking whether layer 1 attention has a head that picks up the tag token at positions 10 through 17 for the T3 case.



---

I'm checking whether head 2 in layer 1 attends to the tag token at position 1 for the other tags too, not just T3. Head 0 seems to attend to the tag about 0.9 of the time, while head 3 tracks the input tokens directly. So the tag feature comes from head 2's output, which is the value of the residual stream at position 1 (token embedding plus position embedding) projected through its output matrix.

I'm working out how the tag's representation reaches the head 2 output: at positions 11 through 17 it should be a fixed vector for each tag, since the residual stream at position 1 only depends on BOS and the tag itself. Head 3 instead picks out each input token directly, though its residual depends on the prefix, which makes decoding the input letters harder. I'm weighing a second route through the mid-layer residual, where the MoE contribution turns out to matter.

I'm now weighing whether the letter can be decoded from the existing logits, since the 78% argmax isn't reliable. Combining the mid-layer residual with the expert's contribution might recover the missing signal, and the plain token-embedding template approach could be too noisy given everything else in mid1.

I'm testing whether letter identity can be read out of mid1 using a template: for each letter, a weight-derived direction based on the L0 heads 1 and 2 path that copies x_j, then checking whether the best-scoring letter matches the actual input on the T3 data.

I'm working out whether a weight-derived template can read the input letter out of mid1, scoring each letter by its written vector from the L0 heads, and checking that against the actual inputs on the T3 data.

I'm sketching a template-based readout: building a matrix that sums the written contributions of the letter token through the layer 0 heads and the layer 1 head 3, then scoring mid1 against it and checking the argmax on the T3 data.



---

Chance-level accuracy means letter identity isn't being read out simply. Maybe the residual representation of x_j is already offset by +3, so I'll check whether the argmax matches x_j+3.



---

The attention heads 1 and 2 in layer 0 seem to carry the +3 shift directly in their output-value circuits, which would explain the offset. The earlier embedding-based scoring probably failed because of mean subtraction or because the middle-layer activations were dominated by other features. I'll try scoring through the readout instead, since the middle-layer output projected through the readout weights was already 78% aligned with +3.

I'm considering decoding the letter from the middle-layer activations with the trained readout weights, since the earlier template-based approach didn't work, and I want to check whether that scoring gives better margins.

I'm weighing whether to permute the output letters by shifting the OV circuits of layer-0 heads 1 and 2 from +3 to +5, so the overall output becomes +2. That would only be safe if those heads are used solely by this task and not by the others, so I need to check their attention patterns at positions 10 through 17.

I'm considering whether I could swap the +3 shift for a +5 one by rewriting the value weights of layer-0 heads 1 and 2, so that the letter-to-letter mapping lands two places further on. Those weights would have to preserve the digit and position contributions and stay safe for the other tasks, and the layer-1 head and the expert's own learned shift complicate that, so it's a messy edit.

I'm now breaking down the logit margin for task 3 by component: the token and position embeddings, each layer-0 attention head, the layer-0 MoE, each layer-1 attention head, and the layer-1 MoE. For each one I'll compare the average logit on the correct shifted letter against the mean of the others.



---

The largest contributor is the first-layer mixture-of-experts expert 3, at 6.28, and it reads mid1, which encodes x_j through several paths. I need to work out whether that expert maps x_j-related features to the x_j+3 output, and either way the goal is still to produce +5. One idea is to add 26 new units to expert 3, but I've just realized I can't extend it, since W1 is fixed at 256 hidden units, so I'll check that next.

I'm checking how many dead units expert 3 has across the data, since 26 or 52 of them would be enough to use. I still need a decoder for the letter from mid1 through the T3 gate. My linear template approach came out at chance, which looks suspicious, so I'll test whether the x_j-path components are just small next to the high-variance signal, starting with readout directions on their own.



---

I'm working out which decoder direction can isolate the L0 heads 1 and 2 content inside mid1, since other components there add noise.

I'm considering whether the other experts could be repurposed, since expert 3's units might act as letter detectors, but it's also used by other tasks, so I can't just remap its output without breaking those.

I'm considering re-routing expert 3's copy-type cases to other copy experts, since expert 3 may act as a copy expert for T0 while doing "+3" for T3. I'm also weighing sacrificing a low-usage slot such as 9 or 10 to host a new T3 expert, which would need a tag feature from L1 head 2 for routing.

I'm checking whether layer-1 heads 0 and 2 also attend to the tag position across every tag, which would make their outputs a usable tag signal.



---

I'm checking how layer 1's attention heads weight the tag token for T3 and T4, and working out each head's contribution from the position-1 residual and the OV matrices.

I'm weighing the alternatives for decoding the letter: layer 1 head 3's output on its own gets 78%, while layer 0 heads 1 and 2 together reach 99%, and in the mixed layer-1 stream these signals blur together. I'm also considering whether the near-constant tag-attending heads can be subtracted out, and testing a scoring rule built from layer 0 heads 1 and 2's token templates.

I'm comparing decoders on the T3 mid-layer data: the raw readout from W_out for the letter columns, and a pseudo-inverse built from the centered layer-0 head 1 and 2 templates. I want to see whether the template approach really fails, since the layer-0 head 1 readout alone already gives 94% for the +3 shift.



---

I'm checking whether the `m3` value came from the wrong sample, and it did, since the earlier version pulled it from a different dataset than the X values. With that fixed, the template dot product on mid1 comes out at 68.6%. Next I want to find which components are interfering, starting with the per-component template score variance, and I'm also planning a template from L1 head 3 that reads the residual at the x_j position.

I'm going to combine the OV contributions from layer 0 and layer 1 into one template, then test whether whitening against the interfering components improves the margin. To see which components are hurting, I'll measure each one's contribution to the margin using the T0 template.



---

Layers 1's heads 0 and 2 contribute heavily, but for the T3 token their outputs barely change, so they act as a fixed per-letter bias. I can work that bias out directly from the weights by running the model on [BOS, T3] and applying the OV matrices, since this is a deterministic calculation rather than a fit.

I'm thinking about whether the interfering token embeddings can be projected out of the template space, so the head outputs stay cleaner. I'd rather try a few projections and measure accuracy and margin than settle on one in advance.



---

I'm finding the bias isn't right yet, so I'll pull it from the T3 tag. To get the tag's vectors, I'll run [BOS, T3] through layer 0 for the residual at position 1, then read the value outputs of heads 0 and 2 in layer 1.



---

I'm designing the hidden units now, one per letter, where each unit's pre-activation is a dot product with its weight vector plus a bias. To cut the bias interference, I'm planning to project out the tag vectors from the weight vectors, and I'm projecting the template vectors to be orthogonal to several other directions as well, including the letter embeddings and the position embeddings.

I'm checking whether the L1h1 head, which attends to the tag and the x positions, will still mix into the hidden units. Its output from the tag position, along with the contributions from the x positions, could reintroduce the interference I'm trying to remove, so I'll test that once the projections are in place.



---

I'm at about 99% and want close to 100% across 1000 test items, so the per-token error has to stay below roughly 1e-5. That's a demanding bar. The main interferers I'm weighing are L1h1, which carries OV(1,1) from the x positions, L1h3, L0moe, L0h0, and the embedding of y_{j-1}.

I'm now weighing the L1h3 path too: its template would be the token embedding projected through OV(1,3), and I want to see whether combining the three OV matrices gives a better template. Then I'll score each component against that projected template to find which one is the main source of noise.



---

I'm checking whether L1moe belongs in mid1 — it doesn't, since mid1 is m3 and L1moe is the MoE output, so it's excluded. The L0h1 and L0h2 standard deviations of 3.26 mostly reflect letter-to-letter variation, which includes real signal, so that spread isn't a clean noise measure. I'll switch to looking at the margin percentiles instead, since the 1% margin already sits near zero, and evaluate the margin for each case.

I'm working out a margin-based score for each letter component and considering ways to make the readout more robust. One idea is to apply a threshold nonlinearity so a runner-up letter can't fire falsely at high scores. Another is to account for how head outputs leak other letters' templates into neighboring positions. I'm also weighing whether to use expert 3's hidden units directly, since they produce strong output logits and might be letter-specific.

I'm thinking about whether I could rework expert 3's output so it pushes the T3 logit higher, by reshaping its hidden units to be T3-specific and cancelling the other contributions that currently add around +3. Next I'll look at the activation statistics of expert 3's hidden units for T3 versus the other tags routed to it.



---

I'm checking whether any units are dead across the samples; none are, and positions 0 through 9 don't affect the output in this layer, so only positions 10 through 17 matter. Adding capacity to expert 3 would mean replacing existing units, which would change the outputs for the positions routed there.

I'm weighing whether to free up a whole expert by repurposing router slot 9, which carries little load at the relevant positions, and rerouting the task to it. That would leave expert 9's 256 units free to build a new computation, perhaps by reusing expert 3's hidden layer and remapping its output to a larger shift.

Still working out the weight-space permutation: I'm looking for a linear map on the expert's output so that its readout shifts each letter's logit by two positions, which would turn the +3 into +5 for these cases.

I'm working out a projection Q = R·S·R⁺ that keeps the letter readout subspace and shifts it, with the bias transformed the same way. The non-letter logits should stay small under that map, so the letters still win. I'm treating the pseudo-inverse of the output matrix as a design step rather than a fit to data. Then I need to settle how the new expert's gate value p[e] behaves for the origin tasks.

I'm considering a simpler route that skips rerouting: building a copy of expert 3 with its output mapped to a +5 shift, and having the router send only T3 positions to that slot, using a detector built from the attention heads that read the tag.

I'm now checking how cleanly the tag-3 direction separates from the other tags across positions 10 through 17. If the hidden activations stay the same, then copying expert 3's hidden layer and remapping its output should give the shifted readout, though I still need to confirm the old attention contributions don't overwhelm the new margin.

I'm weighing whether a pass-through of the 26-dimensional letter readout could carry the attention signal, which would need roughly two units per dimension, and how that cost fits in expert 9's 256 units.

I'm checking whether a 26-dimensional linear passthrough of the letter readout could be built from single units by offsetting the bias, which would avoid needing two units per dimension.

I'm testing whether a linear passthrough of the letter readout can be done with one unit per dimension by offsetting the bias, so the transformed readout can be built directly.

I'm defining the correction as a vector chosen through the pseudo-inverse of the full output matrix, with the letter shift on the letter logits and zero on the rest, so the non-letter logits stay untouched. I also need to account for the letter bias, which doesn't get shifted along with the weights.

I'm making the router's gate for the new slot very large on T3 positions so its gate value is close to one. I also need the copied expert's contribution to sit alongside the original expert 3 term, so the combined hidden state is still the shifted readout I'm aiming for.

Checking whether the gate value g3 varies much across T3 inputs, since the passthrough needs it to be roughly constant, and whether 256 copied units plus a 26-unit passthrough fits within the budget.

I'm weighing whether to drop the expert-3 units that rarely fire on T3 inputs, since the copy has to fit in the 256-unit budget alongside a 26-unit passthrough.

I'm checking whether the 26 passthrough units can come from expert 3's own units by dropping the ones that matter least for T3, rather than spending a separate slot on them.

Now I'm considering whether to drop the copy of expert 3 altogether and build a separate decoder plus passthrough instead, though a decoder alone isn't accurate enough. The other option is a passthrough that only needs about 26 units, since the required linear map has rank 25 once the all-ones direction is accounted for.

I'm working out how the existing expert 3 units would need their output remapped, so that a copied expert computes the same letter readout under the new permutation while leaving the non-letter logits alone.

I'm working out a low-rank factorization of the passthrough map, using the letter columns of the output matrix and the shift matrix minus identity, which has rank 25 because the all-ones direction drops out.

I'm working out how to realize the shifted letter readout with 26 passthrough units, each computing one component of the mid-layer activations projected through the letter-block difference matrix, offset by a bias so they stay positive, with their output rows taken from the pseudo-inverse of the output matrix.

I'm deciding whether the copied expert's output should be scaled by the old gate value or by a fixed average, and I'm working out the letter bias correction so the new logits match the permuted old ones.

I'm checking how the old gate value g3 varies across the T3 inputs, then ranking the expert-3 units by how much each contributes to the letter readout on those inputs, so I can see which ones can be dropped to make room for the passthrough.



---

I'm going with dropping the 26 lowest units, since the worst-case contribution is around 0.8 logit and that should be acceptable given the margins, though I still need to verify it. I'm also wondering whether the passthrough could use fewer units by keeping only the part of mid1 that the readout actually depends on. For now I'll test 26 and only reconsider if errors show up. Separately, gate g3 has a median near 0.996 but occasionally drops very low, down to about 0.16.

Now I'm weighing which slot to use for the router, between 9 and 10, and I need a T3 detector to make that choice. My plan is to build the router's direction from the tag vectors, then check how well it separates the tags across positions 10 through 17.



---

I'm working out whether a single direction can separate the cases, and it can't, so I need a better detector. The existing router already sends T3 to slot 3 reliably but sometimes sends other tags there too, so I have to tell T3-routed-to-3 apart from T0-routed-to-3. I'm also looking at an attention-based feature, where head 0 puts about 0.93 weight on the tag at T3 positions.

I'm checking whether attention head 0's output on the T3 tag can serve as the detector, since its weight there is about 0.93 and the value vector stays mostly clean. The trouble is that other components also feed into that direction, so a plain projection would pick up their contributions too. I'm considering a modified router that adds a detector term to the existing slot-3 logit, so slot S wins only above a threshold.

I'm checking whether the separation holds only among the positions the router already sends to slot 3, so the detector term only needs to work on those cases. The next step is to look at the head-0 orthogonal component restricted to positions routed to 3 for the other tags.



---

I'm still circling the same problem: some positions for T3 give low values under head 0, possibly where it isn't attending much. Another idea is to change the token embedding for T3 directly, though that would alter how layer 0 behaves.

I'm stuck on whether I can edit the T3 token embedding to make the tag stand out, but every dimension is read by layer 0 and layer 1's attention, so I can't find a direction that avoids them all. A cleaner route might be to rely on the attention pattern: layer 1 head 2 attends almost entirely to position 1 for T3, which gives a distinct value vector, though other components could mix into the same subspace. I'm also wondering whether the existing router's margin for T3 (minimum around -1.5) suggests how the other tags separate.

I'm weighing whether the router's logit profile for T3 could serve as a detector, since its margin over the other tags is distinctive. Comparing differences like r_3 minus r_1 or r_3 minus r_2 might separate it without fitting anything. I'll first check which positions give the low head-0 projection for T3.



---

I'm looking for a sturdier way to detect the tag T3, since the overlap with the other tags is too large. Head 2 in layer 1 reproduces the T3 value vector almost exactly at those positions, while for other tags it only blends values from elsewhere, so attention to the tag looks like the more reliable signal than projecting onto a direction.

I'm considering whether I can change head 2's value vectors in layer 1 so they write a T3-specific flag into a fresh residual direction. The catch is that other tags attend to the tag position too, so any change to the value projection would also shift values at non-tag positions, and I'd need to pick the projection so that it stays near zero there.

I'm checking whether the same separation problem shows up on the tag's own residual at position 1, which is fixed per tag, so it might be easier than the full mixture. I'm also weighing whether a fresh direction for the flag would be read by anything else, and I'll accept editing the attention weights only if the simpler options fail. Another option is to leave the routing alone and change expert 3 itself, using nonlinear units to combine several features.

I'm weighing a correction inside expert 3 itself: a gated term that is zero for other tags routed there and implements the permutation only for T3. The gate would need a clean T3 feature, which runs into the same separability problem, so I'd use ReLU units with a large offset to push non-T3 inputs to zero.

I'm now looking at whether I can read a T3-specific signal out of head 2's output by projecting it back into its 64-dimensional value space, and comparing that against the expected T3 value vector, with head 0 checked the same way. The concern is that other components sharing that subspace could interfere, so I want to test a few scoring variants to see which separates T3 most cleanly.

I'm going to compare the weakest T3 score against the strongest score among the other tags routed to the same expert, and also against the strongest score overall.



---

I'm judging the two clean options as not separable, so the residual is too messy to use directly. Attention modification that creates a clean flag looks most robust. I'm also checking whether I can reuse attention patterns already present, since layer 1 head 2 puts almost all its weight on position 1 for one tag and almost none for copy tags.

I'm weighing a rank-1 edit to head 2's value and output weights, but the leftover cross terms would add noise unless the extra term is zero on every non-tag position. I'm also considering reading the attention-to-position-1 output directly, though other components in the middle layer currently interfere with that signal.

I'm trying to separate the tag signal from the interference by projecting out the subspace spanned by the letter-related value and embedding vectors from the earlier layers, so the remaining direction isolates the tag.

I'm considering whether to avoid the 297-dimension subspace problem by finding features specific to T3 at layer 0 instead. I'm also wondering if the edit could be made harmless to other tags, though a permutation that only applies when the shift is +3 doesn't really make sense as stated.

I'm considering whether to edit the T3 token embedding directly: adding a small component to its row could mark it at the first position. Changes there would only reach T3 sequences, though the first-layer attention and routing still pass that signal along, so I'd need to check how much it disturbs the rest.

I'm considering editing the T3 token embedding directly, since that row only appears in T3 sequences, so any change there stays isolated from the other tags. I'd add a flag direction to it and then check how it propagates through layer 0 and into the layer 1 heads that attend to position 1.

I'm thinking that a big addition to f would make T3 trivially separable, since its tag vector would be boosted far beyond the ranges the other tags produce. But a large f would also shift the keys at position 1, changing which positions attend to it in layer 0 and layer 1, and that disrupts the copying computation.

I'm looking at whether a fixed direction f added to the T3 token embedding could keep the keys at position 1 unchanged in layer 0, so the edit stays isolated to T3 sequences. I'm checking which projections of f would need to vanish across the layer 0 query, key, and value matrices, since head 3 attends heavily to position 1 at several positions.

I'm checking whether the key, value, and router matrices in the first two layers are effectively low rank, since a 256-dimensional constraint would be impossible to satisfy otherwise. If their singular values fall off quickly, the space of directions that can be left alone becomes large enough to hold a flag that still reaches the layer 1 value outputs.

I'm checking the singular values of these weight matrices to see whether they are effectively low rank.



---

The weights look close to random initialization, with a spectrum that fits Marchenko-Pastur and no null space. Still, the idea that edits to one token embedding only affect that token is useful, so I'm considering whether to drop the old T3 machinery and edit only T3-specific pieces instead. The problem is that the T3 computation runs through shared heads that carry the +3 OV offset.

I'm weighing whether to keep the old T3 machinery or edit only T3-specific pieces, since the shared heads carrying the +3 offset make that tricky. Another option is to treat T3 like T0 and add +5 on top, though that still needs a T3 flag. I'm also considering a modest change to the tag embedding, then checking that the +3 behaviour holds on T3 data before choosing a flag direction that separates the read-outs from the other weights.

I'm now looking at whether the router alone could do this more simply, since the head-2 attention to position 1 fires for T3 and stays near zero for the copy tags. Tags 4, 5 and 7 never route to expert 3, and their router margins are quite negative, so a mild nudge on the router could be enough. For the tag flag, the idea is to boost T3's head-2 output through its embedding so the signal shows up in the middle-layer residual.

I'm working out the specific edit for T3's embedding: a small change δ to tok_emb[T3] that shifts the residual at position 1, with the layer 0 attention and MoE effects at that position adding on top. That then feeds into the layer 1 head-2 attention from later positions to position 1, which is what I need to track next.

I'm thinking about whether a small change to the T3 tag embedding could be enough, since its effect would stay inside T3 sequences. The plan is to try a scaled direction δ that targets the head-2 value response, likely the top right-singular vector of that value projection, and then check whether the +3 behaviour on T3 holds and the flag separates cleanly.

I'm considering whether the tag embedding for T3 can serve as the single lever: a small edit there would only touch T3 sequences, and it could raise a flag that the router uses to send T3 positions to a dedicated expert. The router column for that expert could then be set from the flag direction, with a bias that keeps every other tag away from it.

Now I'm working out how to keep the copied expert's units from picking up the flag signal, since the flag direction sits inside its input weights. Compensating through the bias terms of those copied units looks like the plausible route.

I'm checking whether the flag can come through head 0 instead, since that attends to the tag at every position from 10 to 17. Because the edit only touches T3's embedding, other tags attending their own tokens wouldn't pick up the signal.

I'm working out how the flag would reach the passthrough units and the copied expert, since the flag direction feeds into their inputs. Choosing the flag so its letter readout is near zero, or compensating through the bias terms, both look messy, so I'm weighing which is simpler.

I'm checking whether the flag's size can be kept moderate, since a strong signal along the detector direction would shift the copied expert's preactivations by roughly a couple of units. That shift could be cancelled through the bias terms of the copied units, but only for the part of the flag that is deterministic.

Next I'm considering whether the smallest singular direction of the E3 input weights could carry the flag, since its effect on those units would be close to negligible. I'd also need it orthogonal to the passthrough read columns, so I'm looking for a direction that satisfies both at once.

I'm trying to find a direction g inside the 64-dimensional image of the head-0 output projection, chosen so that its effect on the copied expert's input weights is as small as possible. Then I'd use g for the router column, and I still need to check how other tags project onto it.

Now I'm thinking about using the tag embedding as the only lever: nudging T3's token vector so the change shows up in the position-1 residual and then flows into the layer-1 head-2 values. Rather than editing the token directly, I'm considering a small edit that maps onto the head-0 output subspace, then checking numerically how it shifts the T3 signal.

I'm now looking for a direction g inside the 64-dimensional subspace that head 0's output projection writes into, chosen so that it barely disturbs the copied expert's input weights and the passthrough read columns. I'd compute an orthonormal basis for that subspace and search over its coefficients to minimize the interference.

I'm now picking the direction g inside the 64-dimensional subspace that head 0's output projection writes into, by finding the smallest eigenvector of a combined matrix built from the expert's input weights and the passthrough read columns.



---

The 0.35 value is well below the typical 1, so the interference is real enough to matter, and I'd rather offset it through b1 as a deterministic flag. Before going further, I'm wondering whether there's a simpler route than the current L0/L1/E3 setup, since tok_emb[T3] only touches T3. I'm looking at what drives the "+3" in the OV circuits of the heads involved.

I'm weighing whether the router or the token embedding should carry the T3 distinction, since a dedicated expert slot would need a clean T3 signal. Reusing E3 with b1 compensation looks workable, but deciding which slot to give up, S=9 or S=10, depends on how they're used at the relevant positions.

I'm considering whether to drop slot 9 or 10 instead, since their usage at those positions is low, and rerouting those few cases might be acceptable. Another option would be to keep the slot's original function for other tags by adding the flag to its router column, but that runs into the same capacity limit. I'll check whether accuracy stays at 100% for every tag when one of those slots is disabled in L1.



---

I'm confirming that turning off slot 9 or 10 in L1 leaves the other tags alone, since outputs still match the original model on 1000 samples each, and position 0 to 9 doesn't matter here. I'll assume the original model is fully correct as the baseline. Slot 9 is free to use, so I'll send T3 there every time, and the router for it will key off a T3 flag with a large negative offset so other tags never trigger it.

I'm weighing how to route T3 to slot 9 using a flag added to its token embedding, so the router's score for that slot only clears the threshold for T3. I'm also considering whether to copy the old expert 3 into slot 9 with some compensation, since the gate for that expert is sometimes quite low.

I'm picking a direction u in the head-0 value space to serve as the T3 flag, sized so it moves the head-0 output strongly at positions 10–17. I'm checking whether that flag disturbs the head-3 attention to position 1 in layer 0, since that attention varies by sample.

I'm working out a flag direction δ for the T3 token embedding that boosts head-0 output at positions 10–17 while leaving L0 and L1 keys and values as untouched as possible. I'll set it up as a generalized eigenproblem, maximizing the effect through the head-0 OV path against the disturbance to the other attention inputs.

I'm settling on the cost side now: the new direction's effect on the L1 key and the L0 path is what I want to minimize. I'll set it up as a ratio of how strongly the flag drives the head-0 value output versus how much it disturbs the other attention and MoE inputs, then find the direction that maximizes that ratio.



---

Separation looks weak, since the random-like matrices blur things. δ should reach the keys, and at pos1 in L1 head 0 the attention is already around 0.93, so the logit shift depends on the sign of the key change. I'm considering which direction δ should push, but this is getting complicated, so I'll test it empirically with δ = s·u.

Rather than adding a flag that passes through layer 1 attention, I could look at a better option: L0 head 3 is inconsistent across positions, but L1 head 0 attends to position 1 at about 0.9 everywhere, so I'll stick with that and test δ = s·u empirically.



---

The attention numbers are confusing me: the other heads top out around 29 along that direction, and head 0 on position 1 drops to a minimum of zero, even though its mean for T3 is 0.93. A zero minimum means some samples don't attend at all, which makes me doubt that approach. I'm going to drop it and look for a different way to detect T3, based on the attention pattern itself.

I'm weighing whether to detect T3 from L1 head 2 attention to position 1, which looks clean for T3 versus the copy tags, or from a residual direction combined with the router margin. A residual-only detector overlapped before, so I'm considering restricting the T3 check to the cases where the router already picks slot 3.

I'm now weighing whether the cleanest way to separate T3 is to change the token embedding for T3 rather than add a detector on top, since any flag passed through L0 or L1 attention would just mix with the other tags' signals.

I'm considering whether to give up on changing the expert and instead route the non-T3 cases that currently hit slot 3 to slot 9 as a copy, but that still needs the same discrimination between T3 and the other tags. Checking which attention heads read position 1 at positions 10 to 17 to find a usable signal for that.

I'm checking where L1 heads 0 and 2 send their attention for T0, and whether head 0's minimum attention to position 1 for T3 is only zero at position 10.



---

I'm checking which head carries the tag information at the SEP position, since head 2 doesn't attend to the tag there. Layer 0 head 3 looks like the strongest candidate, attending heavily to position 1.

I'm checking whether L0 head 3 at the SEP position pulls a tag-dependent value from position 1 across all tags. If it does, the tag information arrives at position 10 deterministically. Changing the tag embedding would then shift what L0 head 3 and L1 head 2 carry, and I'd have to re-measure the whole T3 computation after any edit, since the key changes also affect the attention patterns.

I'm weighing whether to reuse the E3 copy, since any change to the tag embedding could shift the mid-layer features it depends on. A fresh letter decoder built on a cleaner channel might avoid that, but 99% per-token accuracy isn't good enough. I'm also considering a different route: changing the readout itself, by having the new expert emit E3's permuted outputs alongside a passthrough.

I'm still on the routing problem: the new expert would emit E3's permuted logits alongside a passthrough of mid1, so the split itself is the hard part. The flag from tok_emb[T3] shifts mid1, and with s=5 the argmax still holds at 99.7%, but the separating direction g is poor because other tags vary widely along it. I'm looking for a direction where the other tags stay tight.

I'm weighing a weight-based way to inject the flag through head 2's value, choosing a direction g where the letter-position outputs of head 2 vary least. The residual stream's other components could still project onto g, so I'd need to quantify how large a flag fits before the existing separation breaks.

I'm considering whether a large flag along one direction could work, but since the keys and queries would shift too, attention would break. I'm also checking whether position 1's L0 MoE output could carry the change, though it's shared with the other tags. Next I want to break the flag's contribution down head by head at the mid-layer.

I'm working out a constraint on the perturbation: keep the L0 key and value changes small, by minimizing the norms of the flag's projections through the key and value matrices, while still making the direction effective downstream.

I'm checking whether a scaled perturbation along the head 2 output direction can be kept small enough in the key and value projections, so I'd test that numerically.

I'm estimating how large a flag along g would need to be, using the natural spread of other tags' residual projections, around ±10–30, so a flag near 100 might be required. Scaling the perturbation to about 100 over the norm of u@OV(1,2) would set the size of δ.



---

Flag injection through attention breaks quickly and hurts the attention itself, so that approach is out. I need a T3 discriminator built from a nonlinear computation that already exists. The L1 router's argmax over twelve linear logits is effectively piecewise linear, and the L0 MoE routing varies across positions 10 to 17, so I'm considering whether L0 MoE could write a flag.

I'm checking whether the L0 MoE routing at positions 10 to 17 could separate T3 from the copy tags, but it routes to a mix of experts, so that's a dead end. I'm also skipping the unused tag embeddings, since they don't help. I'll look at L1 head 2 instead: at T3 positions it's fixed, so I want to see where it attends for the copy tags.

I'm considering whether head 2's output at L1 could serve as the flag. If the head attends to BOS for T0, its output is a constant, so the challenge is superposition with the rest of the residual. I'm thinking about scaling the output projection so that the head's contribution maps onto a new direction, weighted to separate T3 from the other tags.

I'm weighing whether the flag could be added to the residual by scaling L1 head 2's output projection, so its fixed T3 output dominates a new direction. The concern is that the flag's direction should not leak into the experts or the output, so I'd need it orthogonal to the output columns and the flag to stay near zero for the other tags.

I'm weighing whether to tune the shared attention weights so head 2's output carries the flag. The scaling would leave other tags' routing unchanged only if their head-2 outputs project to nearly zero, and I'm checking whether attention-pattern behavior can give a cleaner signal than the position-1 value.

I'm considering whether to pick the flag direction from the head-2 value vector for T3, orthogonal to what other tags' heads would produce, so the shared attention weights carry it without disturbing other routing.

I'm working out whether the value vectors could carry the flag, since the residual at position 1 is fixed per tag but mixed with every other position's values in the 64-dimensional space, so they may overlap.

I'm trying to make a direction that reads the T3 token embedding while staying orthogonal to every other token and position embedding, which is fine in 256 dimensions. The harder problem is that L0's attention and MoE outputs for other tags also mix into that direction, and constraining against all of them would need more constraints than the space has dimensions.

I'm still stuck on the T3 discriminator: a large component along a new direction in the T3 token embedding would affect L0 at position 1 and the keys too. Since weights are shared across positions, there's no way to edit only the first position, so I'm considering whether a compensating adjustment could cancel that side effect.

I'm weighing whether the T3 token embedding could be shifted along a new direction to act as a flag, but any change there would also reach L0's attention at position 1 and the keys, and I can't edit only that position since the weights are shared. So I'm considering whether to accept a probabilistic detector with good margins instead, and checking how separable T3 is from the other tags using the router's second-best expert.

I'm going to check whether any linear separator exists for T3 versus the other tags, using something like LDA on the mid-layer activations. If even that fails, a purely linear routing approach is ruled out and I'd need to edit the attention instead.



---

I'm checking that the separation is strong, which means the signal exists, so I just need a principled direction rather than one fitted to the data. Since fitting weights on activations is ruled out, I'm looking for a quantity derived from the weights themselves that approximates the separating direction. I'm asking what distinguishes T3 in mid1: it seems to involve the TV3_2 head contributions, a scaled TV3_0 term, layer-0 head 3 tag values at certain positions, and the layer-0 MoE routing choices.

I'm weighing whether some weight-derived whitening could stand in for the data covariance, since the obvious data-based route is off the table. I'm also considering the router logits as a 12-dimensional feature set, though choosing a combination from them would just be fitting again.

I'm building a noise model from the weights rather than from data: token embeddings pushed through the layer-0 and layer-1 OV circuits, plus position embeddings and expert output weights. The idea is a matched filter, d = (Σ_model + εI)^{-1} applied to the T3 signal vectors, which would whiten against that structural noise without fitting to activations.

I'm testing whether the model-derived noise covariance gives a clean separation for T3, and if it does, I'd use it for the router column. I'd still prefer a more structural solution if one turns up.



---

This doesn't look right yet. I'm wondering whether the signal should be TV3 minus the mean of the other tags' TVs, and I'd like to include each head's other-tag TVs in the noise set, plus the L0 head 3 tag value at position 10 and similar.



---

I'm stepping back from the fumbling and looking at the structure instead. At positions 11 through 17, head 2 in layer 1 attends to position 1 almost fully for the T3 case and hardly at all for the copy tags, so whether that head lands on the tag position is what separates them. That attention weight is a nonlinear softmax, so I'm checking how position 1's value, taken from the residual stream, feeds through the OV circuit and changes the output for T3 alone.

I'm considering whether to nudge the token embedding for T3 so it shifts head 2's value at position 1. Since T3's tag only appears in T3 sequences, the change would only touch those, but it would also leak into the keys and disturb the copy path I'm relying on. So I'm weighing whether a fresh design for the T3 path could avoid that dependence.

I'm weighing a rank-1 edit to the shared attention weights in layer 1, head 2, so the extra output appears only when that head attends to position 1 of a T3 sequence. The concern is that changing the key at position 1 could shift attention in the heads that copy tokens, so I'm checking which direction leaves those patterns intact.

I'm working out a rank-1 edit to head 2's value and output matrices, splitting it into a value-side vector b and an output-side vector c so the change applies only where the head attends to position 1 of a T3 sequence. The cross terms are the worry: the edit also mixes in the original value coordinates, which would leak into every tag's output.

I'm checking whether v3, the head-2 value for T3 at those positions, sits far enough from every other token's value in the 64-dimensional space to be separated by a margin.

I'm weighing a rank-1 edit to head 2's output so that a separating direction in value space adds a shift only for T3, and I'm checking whether any leakage to the other tags stays below a small threshold.

I'm considering whether to keep the token-embedding route for T3, since it only touches T3 sequences, but the key changes at position 1 would spill into the attention heads that copy tokens. So I'm checking whether the key shift can be chosen to leave those heads' patterns unchanged.

I'm narrowing the edit down to a 64-dimensional subspace that leaves the key-side behavior of heads 0, 1 and 3 untouched, so that only head 2's value at position 1 changes. I'm also weighing whether to suppress head 0 and head 1's value contributions as well, but that would require more constraints than the residual stream has dimensions for.

I'm going through which heads in layer 1 attend to position 1 for T3, and deciding to hold the value change for head 1 at zero since its attention there varies. I'm also constraining the key change so head 3 doesn't start attending to position 1, and I'm checking whether the key shifts for heads 0 and 2 are harmless.

I'm restricting the edit to a 64-dimensional subspace where the key changes for heads 1 and 3 and the value change for head 1 all stay at zero, so only head 2's value at position 1 moves. Since res0[1] for T3 comes from the token embedding, I'm checking how a change there passes through layer 0 at position 1.

I'm checking what changing the T3 token embedding does at position 1 after layer 0, including how its attention and MoE routing shift. That change also alters layer 0's keys and values at position 1, which could pull attention from the copy heads and add noise to the residual stream at later T3 positions. So I'm constraining the embedding change to leave those layer 0 key projections unchanged.

I'm checking whether the δ change can be kept from disturbing layer 0's key and value projections, since the combined constraints from layer 1 and layer 0 would exceed the 256 dimensions available. That makes the embedding route look infeasible, so I'm going back to the router margin, where T3 already separates from most cases, and considering a second weak detector to combine with it.

I'm weighing whether a gated expert correction could implement the T3-only permutation, using a detector that fires on T3 and relu thresholds so the extra term appears only for those inputs.

I'm going back over the router idea, where a weak detector could split cases that would otherwise route to slot 3, so the T3-specific expert can take over only the inputs that need it.

I'm considering whether a second expert slot could be freed alongside slot 9, but each expert still holds only 256 units, and the copy behavior of E3 already fills that. So I'm weighing whether I truly need E3's full copy for the new +5 rule, or whether a robust letter detector built from the existing decoders would be enough.

I'm wondering whether the +5 shift could reuse the existing +3 machinery, perhaps via a path that already moves digits by +1 in the T4 case, and I'm checking whether letters have an analogous route.

Still weighing whether the +3 machinery could be reused for a +5 shift on letters, and I'm checking which experts already shift tokens by a fixed amount.

I'm weighing whether the token-embedding route for T3 can work at all, since any change there passes through layer 0 and alters the keys and values at position 1. Rather than forcing exact zeros, I'm considering whether a T3-only effect can be verified empirically on T3 samples, given that other tags would stay unchanged by construction.

I'm planning to put the T3 signal into the token embedding and use a router slot to route those inputs, with expert 9 handling the +5 shift, then testing on T3 samples. Position 10 is the open problem, since head 2 doesn't attend there.

I'm checking whether head 3 in layer 0 still pulls from position 1 at position 10 across all the T3 data, since the other heads looked unreliable there.

I'm checking whether head 3 in layer 0 still pulls from position 1 at position 10 across the T3 data, since if it does reliably, its output could carry the flag into layer 1. Otherwise I'll look at the numbers for position 10 directly.



---

Checking head 3 in layer 0: at position 10 it attends strongly to position 1, so the value there is just the token-plus-position embedding times the value weights, which is linear in the perturbation. That means the flag signal at position 10 scales directly with the attention weight times the OV map, with no nonlinearity in between.

I'm considering whether to make the perturbation large enough to clear the natural variance, which would mean a big δ that also affects attention and values at position 1 across layer 0 and beyond.

I'm now wondering whether the zero-for-non-T3 property could come from adding a component along δ to a value vector in layer 1. The catch is that non-T3 residuals would still pick up projection noise onto that direction, so the cross-terms don't fully go away. I'm also considering whether L0's MoE output at position 1 is the right place to intervene, since that's what actually shapes res0[1].

I'm weighing whether to put the T3 signal into an L0 expert: the idea is to add hidden units to expert 2 that only fire for T3's embedding at position 1, giving an exact gate if that signal has enough margin. The open question is whether expert 2 at L0 has spare capacity, and the alternative is changing the L0 value and output weights directly.

I'm still weighing whether a direction with tiny natural variance in the mid-layer residual could carry the T3 signal cleanly, maybe by editing the L1 head 2 output weights, though choosing that direction from activation statistics feels borderline.

I'm still working out how to keep the perturbation from disturbing other tags, settling on accepting some leakage and aiming for high accuracy on T3 while keeping the rest correct.

I'm going to try routing T3 to a dedicated expert in layer 1 by adding a token-embedding direction the router keys on, then check the effect on the other tags.

I'm weighing whether the router column for expert 9 can be chosen freely alongside δ, so that the flag direction separates T3 from natural variation. To judge that, I want to measure how far the natural spread of mid-layer activations along a random direction reaches, and then check whether a flag about three times that range is achievable with a moderate δ.

I'm noting that the spread along this second direction runs roughly from -22 to 24, which is wide, and I'm wondering how large the residual norms are overall.



---

I'm noticing the covariance spectrum has many low-variance directions, roughly 100 dimensions with small standard deviation, so residual activity looks concentrated there. A flag placed along one of those low-variance directions might be very clean, and I'm wondering whether I can derive such directions from the weights instead of from data. The low-variance directions should be the ones not covered by the main writers, and I'm starting to trace how the mid-layer residual is assembled from the earlier components.

I'm wondering if I can find a direction that is quiet in the covariance spectrum and derive it from the weights rather than from data. I'm still checking whether a low-variance direction can also be written by some head, and whether it's allowed to choose one from activation statistics at all.

I'm checking whether expert 3 is really needed for the copy tags. If disabling it for non-T3 tags leaves their accuracy intact, that frees up capacity, but the router still can't separate T3 from the copy tags, so I'd need to see whether a modified expert 3 can behave acceptably on those copy cases too.

I'm testing whether expert 3 is needed at all: if disabling it leaves the copy-tag cases intact, I could repurpose it, but any rewrite would also change outputs for copy cases routed there. That means I still need a gating signal to tell T3 apart from copy tags.

I'm considering whether the router could send copy-tag cases elsewhere by lowering expert 3's logit by some margin, since the copy margins go up to about 4.7 while T3's minimum margin is around -1.5. That would pull copy tags off slot 3 but also some T3 cases, so I'd need to check what that trade costs in accuracy.

I'm now considering whether the flag could be routed through a direction the router barely reads, so that its natural variance stays low and it doesn't disturb the other experts' logits. The idea is to pick a router column whose input has small spread, with the flag written into a direction that pushes the logit for the new slot well above the others only for the intended cases.

I'm weighing whether a quiet direction could be found purely from the weights, since the covariance-based route is starting to look like fitting to activation data, which I'd rather avoid. Next I'm checking which writers dominate the variance, so I know what a weight-derived "quiet" subspace would have to sit orthogonal to.

I'm considering whether a gating mechanism could come from the attention softmax instead, since head 2 attends almost entirely to position 1 for T3 inputs. That would be a nonlinearity tied to the token pattern rather than a router read.

I'm considering changing the value of head 2 at position 1 only for T3 inputs, using a δ chosen so it touches as few other components as possible. The trouble is that the leakage into other weight paths comes out at roughly the same size as the intended effect, so that version looks bad. I'm going to set δ aside and look at the L1 side instead.

I'm considering modifying the head 2 output so the flag is a value-space direction, with the T3 token's embedding changed so its value vector has a large component along that direction. I'd need the change to stay small along the other attention paths, which is the hard part.

I'm working out how much a weight-derived direction for the flag would actually cost. If I pick a value-space direction and push the T3 token's value vector along it, the leakage into the other attention paths depends on how the shared weight matrices spread that change. I'm checking whether the norm of that leakage stays small compared with the intended effect for the best choice of direction.

I'm working out how a value-space flag would separate the T3 token from other positions, by choosing the direction along which T3's value vector stands out and checking how far other values spread along that same direction.

I'm weighing whether a quiet direction could be chosen from the structure of the weights, since every route so far seems to lean back on activation statistics. I'm also wondering whether a value-space flag could be pushed through a shared matrix without big leakage, though the scale of the needed separation looks too large unless the direction itself is quiet.

I'm checking whether attention at position 10 already picks up the tag token through the first layer's third head, since that would give a gating signal that doesn't depend on the router.

I'm checking whether position 10 already carries a tag-specific signal from the first layer's third head, which would give a gate independent of the router. At that position the residual seems mostly constant plus a per-tag vector, but positions 11 through 17 don't get a comparable reliable read from the tag in that layer.

I'm wondering whether the attention to the previous output could act as a T3 detector without needing the tag, though that would be fairly involved. Another option is to look at the problem from the opposite side: check whether expert 3 in the first MoE layer is really T3-specific, which would mean changing its behaviour would only affect T3. I'm going to test what happens to the copy tags if slot 3 is disabled for everyone.

I'm checking how accurate the copy tags stay when slot 3 is switched off for every input.



---

The copy tags stay at 100% even with slot 3 disabled, since they route to other experts, so they can tolerate being sent to any of their copy experts. That makes me wonder whether I can route T3 to slot S without the others ever going there, which still needs discrimination. A different angle is to remove any reason for the copy tags to pick slot 3 in the first place.

I'm still working through whether the routing for slot 3 can be separated from the copy tags, since both depend on the same discrimination between them. A stricter router threshold might keep copy cases out of slot 3, but it would push some true T3 cases elsewhere, so that option doesn't settle it yet.

I'm weighing whether a combined detector could separate the T3 cases from the copy tags routed to slot 3, since each signal alone overlaps too much. Setting a router threshold by hand from the observed distributions might work, but the separation still has to actually exist in the data. I'm also looking at what head 2 attends to for each case, since if copy tags attend to the start-of-sequence token, their output would be constant and easy to tell apart.

I'm checking whether the head-2 output for the copy tags is a constant, which would leave a clean two-way difference from the T3 output. Then I'd project the residual onto that difference direction, and I'm going to look at the actual numbers for that projection now.



---

Head 2 handles copy tags by attending to the source x-position, but for T3 it lands on the tag itself, so its output there is a fixed value. That means a clean discriminator from the residual stream is hard to get. I'm considering instead adding a direct term to the T3 token embedding so that head 2 gets a constant T3-specific signal.

I'm weighing whether a linear discriminator could work given the large margin in the LDA results, and suspect the T3 tag lacks the copied letter that copy tags carry at head 2. To model the letter-dependent noise, I'm considering a ridge-weighted covariance over the letter-token images through the relevant attention maps, since the full span would be too large.

I'm going to try the noise model more carefully this time, with centered letter images, and check how well it separates T3 from copy tags and everything else. Earlier versions used uncentered tokens and gave poor results, so I'll run a few variants quickly.



---

I'm weighing whether a separate y-token check is worth it, and wondering if position can work instead. Then I'm considering using the attention pattern of layer 1, head 2, as an exact gate, since that head attends strongly to the tag position, and maybe I can alter its output at that position using a component that is only present at position 1.

I'm checking whether the head-2 value from position 1 can act as a tag-specific flag: the vector there depends on the tag, so a direction can be chosen that fires only for tag 3. The harder part is keeping its output near zero at the other positions head 2 attends to for copy tags.

I'm working out how a rank-1 flag on head 2's value could fire only for tag 3, by making the projection onto r large for the tag-3 embedding at position 1 and small for everything else. The remaining worry is that tok_emb[T3] would need a deliberate offset along r, and the rest of the model's activations have to stay quiet along that direction so the flag doesn't leak.

I'm looking at whether head 2 at layer 1 can carry a tag-specific flag from position 1, since position 1 holds tok_emb[T3] and pos_emb[1], and the main obstacle is keeping that flag quiet at the other positions head 2 attends.

I'm considering whether router margins themselves could separate the tag-3 cases from the copy cases, since tag-3 always routes to expert 3 or 1 with a large margin. I want to check the margin distributions per position to see if a threshold works.



---

I'm weighing whether an attention-gated value flag can give an exact result while changing the shared weights as little as possible. I'm checking head 2 of layer 1 at the T3 positions: it attends almost fully to position 1 there, while the other tags show near-zero copy attention to position 1, with some partial values for T4, T5, and T7. I'm starting to build the value vector from that.

I'm still weighing a rank-1 edit to head 2's value weights, but the cross terms with the output matrix make that messy. I'm considering whether the flag could instead travel through the token embedding in the value path, with position 1's residual carrying a direction that only head 2 reads. The risk is that the same direction leaks into the keys and other heads, so I'm checking which constraints on the weights would keep it contained.

I'm sizing up the constraints on the flag direction: keeping it out of head 3's keys and head 1's keys and values would take most of the 256 dimensions, so I'll drop the head 0 key constraint, since its extra attention to position 1 only affects T3 and is acceptable.

I'm looking at whether the flag could enter through layer 0 at position 1, since its MoE output there would carry the direction into the residual without touching the shared value weights directly. That would mean checking the layer 0 constraints at position 1 and the positions that attend to it.

I'm checking whether layer 0's MoE output at position 1 could carry the flag, since it only feeds layer 1's keys and values at that position. The open question is whether expert 2 has spare capacity, or whether position 1 could be routed to an unused slot.

I'm checking whether a router column for a new layer-0 slot could fire on position 1 for the T3 tag without disturbing the other tags, since the router input there is fixed for each tag.

I'm considering whether the router could be separated from the variable inputs at other positions, since the target is a single fixed vector at position 1 for T3. That would avoid the L0 attention leakage that tok_emb changes cause, so I'm checking whether a small edit to the T3 embedding plus a router margin could make the flag work.

I'm considering making T3's token embedding mimic T0 so the copy machinery handles it, but then I'd still need a way to detect a small flag offset, which looks hard to do reliably.

I'm looking at whether the T3 path could be routed through a new slot by detecting the tag's output from head 2 in its own 64-dimensional space, checking how cleanly that signal separates T3 from the other tags.

I'm considering whether a rank-1 change to head 2's output weights could add a flag that only shows up for T3, since its output in value space should differ from the letter positions. I'm checking whether that output can be separated cleanly from the others before using it as a gate.

I'm checking whether the head 2 output vectors for the other tags are well separated from the T3 value, since a simple weight-derived direction could then serve as the gate without much interference.

I'm comparing the head 2 output vectors for the other tags against the T3 value, to see whether a simple direction in that space could act as the gate.



---

I'm comparing the head-2 projections: T3 sits around 23 at most positions, with position 10 an exception where head 2 doesn't attend to the tag, and the copy tags stay at or below 8.4. T4 reaches about 17.9 in places where it partially attends the tag, so the gap at positions 11 through 17 is clean for copy tags but narrower against T4, which I still need to account for in the router margin.

I'm working out how to make the flag direction orthogonal to the other tag values so T4's partial attention doesn't leak into it. The scaled addition would separate copy tags from T3 in the flag scalar, but it also nudges every other position in the residual, and the router column reading that same direction makes it hard to keep the margin clean.

Checking whether a flag direction can be kept clear of the residual noise: the router and the experts both read the same residual, so I need a direction where the natural variance is quiet, or a flag large enough to dominate it. Scaling the flag up would push the other tags off course, so I'm looking at whether the router and expert weights along that direction can be made to ignore it.

I'm trying to find a vector w that is orthogonal to the head-2 value outputs of the non-T3 tokens, so the flag doesn't disturb them. The difficulty is that the router and experts read the same residual, so I'd need a direction that is either naturally quiet or large enough to dominate, and I'm weighing whether projecting out the letter, digit, and tag value subspaces could achieve that.

I'm checking whether the 26 letter values, the 8 relevant position values, and the 11 tag values can span the 64 dimensions, leaving room for a w that is orthogonal to all non-T3 outputs. I'll try that projection and look at the resulting spread of o·w.



---

The ratio is only about 2:1 at best, which isn't good enough. I'm going to look at a different approach: nudging tok_emb[T3] so that vt[3] points strongly along the w direction in o-space, while keeping the side effects confined to that one token. That would let T3 score around 100 against the others' roughly 6, so a small λ keeps the rest harmless while the flag on T3 still stands out.

I'm working out how to make the T3 flag direction carry a large score, by adjusting the embedding so its value vector aligns with w, and then choosing the shift to limit side effects. I'm considering where the change lands in the attention-output weights, and whether the flag direction's natural variance in the residual stream could swamp the signal. I'm weighing a small scale factor so that T3 stands out while the other tokens stay close to their baseline.

I'm checking whether the norms of the W1 columns are small enough that nudging the flag direction g barely shifts the other experts' hidden preactivations. If I pick g as the smallest-energy direction across the experts the other tags use, and keep it orthogonal to the output and router columns, the side effects on the rest should stay around 0.35 or less.

I'm considering whether the Wo modification is even needed, since a δ-only change to T3's embedding could push the flag through the existing head-2 mapping, with the residual change landing along w@Wo_h2. The open question is whether natural variance along that direction is large enough to swamp the flag.

I'm weighing how much the leftover δ effects on T3 matter compared with the λ-amplified flag, and checking whether a margin of about 24 against natural variance along g is enough to keep the other tags clean.

I'm weighing whether a g that is nearly invisible to the other experts could still be read by the router for token 9, or whether the flag has to come from somewhere else entirely. I'm also wondering if the T3 trigger could ride on the expert gating itself instead of a linear readout, so the router never sees a shared direction.

I'm now weighing a plan built on changing only tok_emb[T3]: a large shift along one direction so that the flag shows up in both the position-10 path through L0 head 3 and the L1 head-2 path at positions 11 to 17, while keeping leaks confined to T3.

I'm considering whether δ could be tuned so its key-side effects push attention away from position 1 for the copying heads, while still boosting the flag where it's needed.

I'm considering whether pushing the key for T3 strongly negative could stop the copy heads from attending to position 1, while the value changes from attention to position 1 in the L0 and L1 heads add a variable flag at the positions where T3 appears.

I'm weighing an empirical route: computing a perturbation δ to tok_emb[T3] from a designed formula and then checking how T3 behaves, though the variable parts may break the letter-detection machinery. I'm also looking at two alternatives, editing the L1 head-2 Wo/Wv mapping or relying on router-only thresholds, and I'm considering whether the change could be confined to the value path of L1 head 2.

I'm weighing whether the injection could go through the layer-0 MoE output at position 1, since only layer-1 attention reads that position. The catch is that layer-1 key and value directions overlap, so I'd have to drop one constraint and accept some variable leakage through head 0.

I'm deciding which constraints to keep on the injected change: the key and value directions for the head-1 and head-3 key weights and the head-0 value weight should stay unchanged, while letting head 0's key shift pull more attention toward position 1, where its fixed value would make the output more deterministic.

Working through which constraints to drop: I'm keeping the head-0 and head-1 value directions fixed, and I'm setting aside head 3's value constraint since it barely attends to position 1. That leaves me needing to decide how to handle head 1's key, and whether pushing its key or head 0's key negative could cut off attention to position 1. I still need to figure out how to inject the change into the position-1 residual of T3 exactly, through the layer-0 MoE output.

I'm considering whether the injection could go through the layer-0 MoE output at position 1, but that needs a dedicated L0 expert slot for T3 at that position, and routing it from tok_emb[T3] would leak into other positions too.

I'm considering whether the L0 expert routing could isolate position 1 for T3 by using a free slot, since the router would read the natural component of tok_emb[T3] at that point. The concern is that other tags at position 1 would land in a similar spot and could be misrouted.

I'm checking whether a direction w0 built from tok_emb[T3] can sit cleanly in the layer-0 router, since it's nearly orthogonal to the other token and position embeddings. The catch is that L0 attention could carry that same component into other positions within T3 sequences, so the injection wouldn't stay confined to position 1.

Checking whether the L0 router can isolate position 1 for T3 with a new expert slot, by measuring how separable mid0[1] is from the other positions and tags. I also want to see which existing L0 slots could be freed without breaking the other tags.

I'm working out how a perturbation to the position-1 residual of T3 could reach L1 head 2 and the other attention heads. The plan is to push the head-0 key in a positive direction so it attends to position 1 reliably at every position, which would carry the flag through that head's value path.

I'm going to let the key change on head 0 and head 2 saturate their attention to position 1, so the flag comes through their value paths while heads 1 and 3 stay untouched.

I'm working out how the saturated attention on heads 0 and 2 would carry the flag from position 1: the value-path outputs there should come out as a fixed constant, while the changes relative to the old head-0 and head-2 pattern stay deterministic.

I'm now considering whether the flag could stay moderate in size, enough to separate it for the router, while letting the attention saturation hold the leftover error small. If the key boost pushes attention to near 1, the remaining deviation shrinks to a tiny residual, which the E3-copy bias could absorb.

I'm now planning to set the key boost large while keeping the value-side flag moderate, since those components of the perturbation can be chosen independently. For the L1 router, I'd point a column at a direction that the flag dominates, and then build the compensation in the copy units' bias from the designed perturbation instead of the messier exact mid1 shift.

I'm checking whether a direct perturbation to the token embedding of T3 could reach position 1 in layer 0, since that would avoid needing a dedicated expert slot. Each layer-0 projection is full rank, so I can't null out the side effects that way, and I'm weighing whether to accept some leakage through the layer-0 attention.

I'm checking whether a direction w0 can isolate position 1 for T3 in the layer-0 router, since mid0 at that spot is fixed. The open question is whether an existing L0 slot can be freed, because the router needs to separate T3 at position 1 from every other position and tag.

I'm checking how much the injected direction w0 can stay orthogonal to the other embeddings, and whether attention at later positions would carry that component into the T3 sequences. Then I'll see whether an L0 slot is free to use.



---

I'm starting over since the session has reset, and I need to redefine everything. To speed up generation, I'm planning a batched version built on my own run function, with a smaller n, while keeping in mind that generate() is the grader.



---

The timing is acceptable at about 23 seconds for 7×300 runs, so I'll keep going. I also want to confirm the original accuracy against the actual rules, since the check returned a perfect 1.0 on the examples. Next I'll test each L0 slot with n=150 to see how much each one is used and whether any can be disabled.



---

I'm checking whether any L0 slot is still free, and every one is already heavily used. I could route the injection through a shared L0 expert if T3's position 1 lands there, but that's not settled yet.

I'm considering injecting δ at the token embedding for T3, which would leak into L0. Checking the L0 key constraints, I'd need to keep attention from later positions to position 1 unchanged, or else make heads ignore position 1 by pushing its keys against the queries' mean direction, though a bias term in the queries could complicate that.

I'm weighing whether to drop the key-side constraint altogether and just let T3 run through a redesigned path. A simpler idea is to have T3 masquerade as T0 by giving it T0's embedding plus a small detectable flag, so the copy machinery handles it, and then add a gate that applies the +5 shift.

I'm working out whether the +5 shift could be done at the output side, since W_out is linear and a permutation of letter readout might be expressible there, though I keep running into the problem that expert 9 can't replicate every expert T0 relies on.

I'm still trying to find a way to apply the +5 shift so it only touches T3, since a linear map on the output side would need gating that the expert can't see. I keep coming back to the idea that the real obstacle is the superposition noise in the middle residual along the flag direction, so I'm going to look at whether the older computation tolerates a small enough perturbation.

I'm estimating how much noise a random direction g would carry in mid1: the average eigenvalue gives a std around 1.7, so the range is roughly ±8. That's far smaller than the ±22 spread along the directions the main writers use, so picking g orthogonal to those top directions might keep the perturbation small.

I'm checking whether the idea of using attention to create the gate could work, by finding a direction where head 2's output differs strongly between T3 and the other sequences while everything else stays quiet. I'd test that empirically by projecting out the top writer directions from te and pe.

I'm now asking whether a quiet direction for the flag can be found from the weights themselves, by taking the smallest singular vectors of the stacked attention and expert matrices. The catch is that the expert outputs span the full space, so no direction is quiet by construction, and I'd have to rely on the actual activation statistics instead.

I'm going to test whether a bottom singular vector of the weighted writer matrices works as a quiet direction, by measuring how much mid1 varies along it across the data.



---

I'm checking whether the weight-derived quiet directions are actually quiet; they aren't, since their spread is around 1 with a range near 7, unlike the data-derived ones. So any flag would need a magnitude well above 7 along some direction. With the injection keyed to the tok_emb[T3] embedding, I don't think it would leak to non-T3 tokens, so the only possible leakage is within T3 itself.

I'm weighing whether a large flag could leak beyond T3, and concluding it can't if the injection is keyed to the T3 embedding, so any damage stays within that token. The harder question is designing a T3 path that survives a large perturbation. Letting the perturbation run unchecked through the attention layers looks too chaotic, so I'm considering whether a moderate shift can be kept harmless for the letter path.

I'm working out whether a large flag injected at T3 would leak into the letter path, and concluding that keying the injection to the T3 embedding should confine any damage to T3 itself. I'm now looking at whether the letter path can tolerate a big perturbation through the L0 attention, since keys and values at position 1 would shift and could leak into the residual stream at the letter positions. Letting the perturbation run unchecked looks too chaotic, so I'm considering a cleaner design for the letter path.

I'm weighing whether to modify expert 3 so its output gets permuted, but that would break copy tags that also route there, unless I can lower their router weight to slot 3. The router separation looks linearly possible, yet it's not clean in this trained model.

Next I'm testing whether the permuted expert-3 output can be made to work for copy tags too. Copy tags already survive with slot 3 disabled, so the risk is only from a strong +2-permuted output there. I'll check whether an amplified E3' still leaves copy-tag agreement intact.

I'm checking whether a large flag could reach copy tags through the E3 routing, since rerouting is the real crux. Even if the permuted expert's output is scaled up, the copy-tag cases that still route there would be pushed the wrong way, so I need to find a way to steer them elsewhere.

I'm wondering whether copy tags can tolerate a permuted expert-3 output, since they already work with that slot disabled. If their gate values are small, the permuted output would be downweighted for them, which could separate them from T3, where the gate is near 1.

I'm going back to the router question: the gate values for copy tags routed to slot 3 are lower than for T3, but a gate scaling won't cleanly turn the expert off for them, so I need a sharper signal from the T3 features themselves, and I'm thinking about whether a linear separation from the earlier analysis can be made to hold up.

I'm weighing whether a detector can rely on the head 2 output alone, since for T3 it's a constant vector while for copy tags it carries a letter value. The trouble is that the residual also holds other contributions for both cases, so reading head 2 directly isn't clean. I'm considering scaling that head's output instead, but that would disturb everything else it feeds, so I'm setting the idea aside.

I'm trying the idea of adjusting head 2's output with a direction chosen to be orthogonal to the other heads' values, but those value vectors don't fit into a clean orthogonal basis. So I'm looking at making the T3 token embedding itself carry a large shift that shows up in head 2's value for position 1, and I need to check whether that shift stays confined to T3.

I'm now considering a gated passthrough unit, where a nonlinear detector score on the T3 features controls whether the expert's output gets applied. The worry is that the detector overlaps between T3 and copy tags, so the gating would be imperfect.

I'm considering whether a detector could use a whitening step, estimating the noise structure from the model's own activations, but that edges toward fitting to examples. A cleaner idea would be zero-forcing the letter-dependent components of the mid-layer features at T3 positions, so that only the tag-specific signal remains.

I'm considering whether attention edits can deliver the targeted change exactly. The bias terms won't help, since adding a constant to the keys leaves the softmax unchanged and a constant added to the values shifts every position equally. So I'm looking at value-side edits that would be nonzero only at T3's position 1.

I'm now considering whether copy tags can be kept off expert 3 by routing them on head 2's value, since that output is a letter value for them and a constant for T3. Shifting the routing that way would mean the copy-tag cases never reach the permuted expert at all.

I'm considering whether copy tags could be kept off expert 3 by changing the tag embeddings, but that would alter how the other tags behave, so I'm setting it aside. Next I want to look at the LDA direction to see whether it reveals a simpler structure I can use.

I'm checking whether the LDA direction lines up with the head-2 value contribution from T3, or whether its discriminative power comes from somewhere else. I'm also considering a reading vector chosen to be orthogonal to the other L1 heads' output subspaces, so that only the head-2 signal comes through.

I'm considering whether to amplify head 2's output by adding a rank-one term to its output weights, aimed at the T3 value direction and kept small on the other heads' values. The other routes, like residual readouts and value-side edits, all pick up noise from too many unrelated components, so none of them gives a clean signal.

I'm considering scaling head 2's output for T3 with a rank-one addition to its output weights, where the shift is about 2 times the T3 value direction. Others would see a leak of up to about 16 along that direction, so the open question is choosing a direction that the downstream expert weights mostly ignore.

I'm working out whether position 10 behaves differently for T3, since there the query is fixed and attention depends only on keys, and I still need to check that.

I'm now looking at position 10, where the L0 head 3 output could carry a flag, but that would also reach later positions' attention, so it would leak to every tag.

I'm going to think about whether the router itself can separate the cases. Among inputs routed to expert 3, I'd need a detector that tells T3 from copy tags, and the mid-layer features are too entangled for a clean one so far.

I'm testing a few weight-derived detectors on the subset routed to expert 3, where the "h0h2perp" variant separates T3 from copy tags cleanly but the epsilon versions come close to overlapping. I'm wondering whether a joint score with the router margin would help, though that would mean tuning a lot. I'm also starting to think about amplifying head 2's output in o-space, where T3 and the other tags might separate more cleanly.

I'm weighing a rank-one addition to head 2's output weights, aimed at the T3 value direction, since that direction separates T3 from the other tags better than the alternatives so far. Its margin is still thin, though, because the other tags' letter values overlap with it.

I'm considering whether a large boost to the T3 token embedding could do the job without touching anything else, but that would push the residual stream far off and probably disturb the rest of T3's processing. So I'm weighing whether T3 could be handled without relying on that existing machinery at all.

I'm weighing whether the head-2 routing could be changed so the T3 signal is handled without relying on the old machinery, and I'm considering whether position 10 can be left to the existing router.

I'm now checking position 10 separately, gathering the attention statistics for T3 across all heads in both layers, since the head-2 route doesn't cover that position. The L0 head 3 output there looks like the more promising place to read the flag from.

I'm checking whether the L0 head 3 output at position 10 could carry the flag, since T3 and the other tags each produce distinct deterministic values there. The catch is that any edit to layer 0 would reach attention at every position in layer 1, so it would leak broadly.

I'm checking how head 1 in layer 1 attends to the T3 tag from position 10, and comparing that against all the other tags.



---

I'm looking at position 10 for T3, which seems tricky. I'm considering whether the SEP token's residual there could be driven by a different mechanism than the router's choice, and I'm turning back to the tok_emb[T3] idea with an attention-key saturation design.

I'm working out how to set the δ perturbation so the chosen heads attend almost fully to position 1 on every query from position 2 onward, and the others drop to near zero. Since the layer-0 key projection is full rank, I can pick δ to produce any desired key shift for those heads.

I'm checking whether the δ needed for L0 key changes can be solved exactly by inverting the layer-0 key projection, and what that does to the layer-0 values, queries, and router at position 1. Those effects should be deterministic, but they feed into L1's keys at position 1, which I can't set independently. I'm thinking the requirement might only need to be a sign constraint along all queries for the relevant heads, which leaves more room to work with.

I'm working through how to make L0 ignore position 1 for every head, including its own query there. Then I'm turning to L1, where I want heads 0 and 2 to lock onto position 1 while heads 1 and 3 stay away from it.

I'm working out how to choose δ so that the layer-0 key changes and the resulting layer-1 key changes at position 1 push the chosen heads toward or away from that position. The two sets of constraints are coupled, so I'm checking whether they can be satisfied together by a single linear condition on δ.

I'm sizing up the δ perturbation as a set of linear sign constraints, one per head in each layer, using the mean query directions. If the query variance stays small next to the mean component, those constraints should hold across positions and sequences. I'm also checking that T3's layer-0 processing changes only where it loses attention to position 1.

I'm checking whether zeroing the L0 key change for T3 is possible at all, and concluding it isn't, since the layer-0 key projection is full rank. So T3's layer-0 processing will shift, and the old letter-copying path may not carry over. I'd need to build a fresh path for the +5 signal, with the layer-0 heads that already ignored position 1 left untouched.

I'm thinking that a cleaner approach might be to plan the whole T3 path at the architecture level, rather than chasing each head's attention separately. What I really need at positions 10 through 17 is an expert input that reliably carries both a deterministic T3 flag and the x_j information. If the flag is strong, decoding x_j from the remaining signal looks workable, so I'm weighing that route.

I'm checking how the remaining heads in layers 0 and 1 change under the perturbation, since heads that were already mostly attending position 1 should stay close to their old outputs. The one I'm still working through is layer 1 head 1, which had partial attention to position 1.

I'm checking whether zeroing out the layer-0 key change is even possible, and it isn't, since that projection is full rank. Any δ that pushes L0 heads away from position 1 also shifts their outputs, and pushing L0 head 3 toward position 1 would leak δ's value contribution into every position downstream.

I'm considering whether zeroing the layer-0 key change is avoidable by keeping δ inside directions that queries barely use, so that the attention redistribution for T3 stays small.

I'm checking whether zeroing the layer-0 key change is possible by keeping δ orthogonal to the span of the queries for each head, which depends on how many dimensions those queries actually cover, and I'm working through whether restricting to the tokens that appear in T3 sequences shrinks that span enough to matter.

I'm narrowing the zero-attention-change condition: each head's L0 queries are linear in token and position embeddings, so they span roughly 47 dimensions out of 64. That leaves a 16-dimensional complement per head, and δ's key projection would have to land in that complement for the L0 attention to stay exactly unchanged.

I'm checking how many constraints δ's value projections would have to satisfy, since heads that attend to position 1 would carry that leak into later positions. Counting the constraints gives roughly 64 to 128 conditions against a 64-dimensional δ, so the count alone may decide whether an exact solution exists.

I'm checking how many dimensions the layer-0 query span covers per head, which comes to roughly 48 from the letter, BOS, SEP, and position embeddings plus the bias. I'm also considering whether the value leak from δ into positions that attend to position 1 matters for the downstream residuals.

I'm weighing whether an exact zero-change solution is worth pursuing, since the constraints on the value projections and the L1 queries look too many to satisfy cleanly. I'm leaning toward an approximate design that keeps the attention shifts small enough to leave the downstream signal largely intact.

I'm thinking about routing: if the flag along g is large, roughly 30 or more, and the router's column for expert 9 is scaled high enough, other tags should never route there, which I'd verify empirically across many samples.

I'm checking the flag carriers at position 10, where L0 head 3 attends position 1 at least 0.89 for T3, so a perturbation there would land in the residual and could leak into L1 keys at the later positions. I'm going to measure numerically how well a δ can keep the flag strong at every position while tracking what it does to the old T3 behavior.

I'm weighing a numerical route: choose a perturbation direction that maximizes the flag at L1 head 2 and L0 head 3, while keeping the leak into other heads small, then measure how large it can be before the old T3 path breaks. I'm also considering whether position 10 needs separate handling, since the expert has to detect T3 there too.

I'm trying a single router column that combines a flag direction from layer-1 head 2 with a separate detector at position 10, so the expert fires for T3 at every position without needing to verify the other tags separately.

I'm weighing a quick numerical test: a small perturbation δ that pushes the flag through the layer-1 and layer-0 heads, then checking how much the old T3 path still holds and how well the flag separates from other tags.

I'm considering a simpler route that avoids touching the shared attention heads: the "+3" offset that layer-0 heads 1 and 2 apply to letters in the readout. The trouble is that other tags' copying might also depend on those same heads at the x positions, so I need to check whether changing their OV would disturb them.

I'm going to try a quick check of the LDA direction on the mid1 activations, to see whether the separation comes mostly from one head's contribution and whether that suggests a cleaner construction.

I'm breaking down which parts of the residual stream, from the embeddings, the layer-0 heads, the layer-0 MoE, and the layer-1 heads, contribute most to the LDA separation.



---

I'm looking at the LDA direction, which mostly separates on L1 heads 0 and 2 while suppressing variance from the other components. Then I'm checking whether I can build a similar direction directly from the weights, with the noisy components kept small.

I'm now trying to build the noise subspace from the weights: each component's main variance directions, like letter embeddings and the per-head OV images. That gives a lot of dimensions to null out, and the earlier weighted-ridge attempt didn't separate the classes, so I'm considering whether the LDA's concentrated noise covariance is the better model.

I'm weighing whether a direction can be built from the weights alone, with the noise subspaces of each component nulled out, rather than fit to data. Rejecting the inverse-covariance route since that amounts to least squares on activations. Turning to the head-0 tag attention instead, where the T3 attention mostly lands on position 1.

I'm going to try a weight-only version: a direction that is orthogonal to each component's main variance and still picks up the head-0 and head-2 tag signal. Then I'm considering whether the output of those two heads can be amplified along a new direction through the output weights, keeping the separation in that 64-dimensional space.

I'm weighing whether a direction g could be found that the L1 MoE and the output weights largely ignore while keeping low natural variance, since amplifying the head 0 and head 2 signal along it would otherwise leak into the other tags.

Still working out whether a leak of up to about 30 along g would actually hurt the other tags; checking the output agreement should show that. Choosing g orthogonal to W_out and the router, and keeping W1 impact low, seems sensible, since the copy tags held up under rerouting. Still uneasy, though, and I'm considering whether the head-2 signal could be made cleanly separable by pushing the T3 token's value further along that direction.

I'm now going to test a rank-1 change to the output weights of heads 0 and 2, since a single scalar push along a direction might separate the tags without much side effect, and checking how much it harms the other tags should be quick.

I'm checking whether the head-2 signal can be made cleaner by choosing the value direction for the tag token so it stands out from the other tags, comparing a version that only separates tags against one that also separates letters. The tag-only version gives a T3 minimum of 8.6 against a maximum of 6.19 for the others, which is a thin margin, so I'm wondering whether adding head 0 helps and whether the attention dips are what's pulling the T3 minimum down.



---

Checking head 2's output space with the w direction orthogonal to the other tag values: T3 scores at least 8.8 on positions 11 through 17, while the others stay at 4.09 or below, so it separates about two to one there. Position 10 doesn't separate. Head 0 is bimodal for T3, sometimes near zero. For position 10 I'm going to look at L0 head 3's output space next, where T3 attends to tag values of at least 0.89.

I'm working out whether L0 head 3 can isolate position 10. Its output is linear in the embeddings, so a w orthogonal to all the other tags' values would need to cover about 70 constraints in 64 dimensions, which can't be met exactly. Attention over positions 0 to 10 sums to one, so the contribution reduces to a weighted sum of the per-token and positional projections onto w.

I'm narrowing the position-10 signal: if w is orthogonal to the other tags' value vectors, the output reduces to the T3 term plus a positional term, so separation depends on how small the positional projection stays.

I'm considering whether flipping the L0 head 3 flag direction would perturb the layer 1 attention at every position, since the projection onto w is nonzero for all inputs. I'm also checking whether position 10 in T3 sequences gets affected through attention to position 1. A fix for position 10 might come from layer 1 head 2 instead, which attends to x1 and the separator for T3.

Testing whether a query-key tweak keyed only to the T3 token could make layer 1 head 2 at position 10 attend to position 1 for T3 sequences.

I'm considering whether a query-key change keyed to the T3 token could make position 10 attend to position 1 in layer 1, which would give it the same head-2 output as positions 11 through 17. That would need a sizable logit boost, so I'm checking how large the query vector is before deciding if it's feasible.

I'm weighing a second router slot for position 10, alongside the one for positions 11 through 17, since the position-10 detector might also fire at 11 through 17 for other tags.

Checking whether the router slot for position 10 can stay clean: it has to stay low at every other position, and the 11 to 17 flag has to be amplified without leaking into other tags. The leak is the head output times w, which can reach about 4.09 for other tags, so I'd also need to compensate for the flag landing on T3's copy expert.

I'm weighing whether a router column can reliably pick out T3 at positions 11 through 17 by scaling up the head-2 signal, and checking whether the extra amplification adds enough noise for the others to start leaking through.

The leak from the Wo change only reaches the layer 1 MoE router, its experts, and W_out, since layer 1 attention feeds nothing else. So I'll pick g orthogonal to W_out and the router columns, and minimize its projection onto the expert weights. Then I'll check whether the other tags still agree with only the Wo change in place.

I'm going to pick the direction g so that it has small effect on the expert weights, then check that the other tags still agree.



---

I'm estimating the per-unit effect of the leak on the pre-activations, and the rough numbers suggest it could be substantial. I want to check the typical pre-activation sizes, because a large shift could disrupt the other tags. I'll test it empirically next.

I'm going to test the leak directly by adding it to the output weights with a scale of 6, then checking whether the other tags still agree.



---

I'm checking the router margin with λ=6: since g is orthogonal to Wr, the router stays unchanged. Next I'm considering whether a better w2 could reduce leakage further, though the current result looks good enough. I'll also look at a similar trick at position 10 with the L1 head-0 attention, where the mean is around 0.92.

I'm looking at position 10 again, where the head-0 percentiles show some T3 sequences barely attending the tag, so that option looks unreliable. The L0 head-3 attention there is strong for T3, but a rank-1 edit to its output would leak into every downstream L1 attention, so I'm weighing whether the leakage can be contained.

Not reliable for that position. I'm considering using the L0 head-3 trick instead: its o-space edit could zero out the other tags' contributions at position 10, though the rest of the input would still carry through.

I'm weighing a different position-10 option: editing the T3 token embedding so the L1 head 2 attention picks up the tag. That would change how T3 is processed overall, so I'm wondering whether the Wo-flag compensation for the E3 copy would still hold.

I'm projecting the L0 head-3 T3 tag image so it's orthogonal to the other tags' images, then checking whether that direction separates T3 from the rest at position 10 and at positions 11 through 17.



---

I'm weighing whether L0 h3 at position 10 can be separated in the residual stream, since L0 output feeds every position. The worry is that amplifying it would leak into everything, so I'm checking whether its signal at the tag can be kept apart from the other heads across all positions.

I'm checking whether head 0 at position 10 could serve as an alternative route, but it often misses the tag for T3, and head 1 doesn't attend there at all. That leaves L0 h3 as the only reliable reader at position 10, so I'm looking at amplifying its output weights, which would spread through the residual stream into later layers.

I'm considering amplifying L0 h3's value output along a direction that only the T3 tag token sets off, so the effect stays confined to T3 inputs. The risk is that the same edit also reaches other positions in those sequences that attend to the tag, so I'm weighing how much noise that would add to the later layers' keys and values.

I'm considering whether the remaining constraints from the head-0 value and key changes at position 1 can be compensated, though keeping them all zero would take far too many columns. Instead, I'm turning to a different option for position 10, using the L1 path rather than amplifying L0 directly.

I'm checking whether L1 head 3 at position 10 could carry the tag signal, but it only attends to x1 there, so it's no help. I'm then asking whether the router's routing of T3 at position 10 to expert 3 could be exploited, though other tags also route to slot 3 at that position, so the change would affect them too.

I'm considering whether the position-10 correction can be gated on the position-10 feature, since the residual there carries the SEP token and its positional embedding. The open question is whether no other tag routes to expert 3 at that position, because otherwise the correction would reach them too.

I'm considering whether the correction could be built as a set of letter detectors that read x1 directly from the position-10 residual, since there the signal is mostly just the tag and x1. The remaining question is whether gating on position 10 and on the expert-3 routing is enough to keep the change from touching other tags, given that the expert has limited spare capacity.

I'm considering whether a position-specific correction at position 10 could work: gate on the position-10 features, and have the router reserve a slot for T3 there. Detecting the position looks feasible, but telling T3 apart from other tags at that position is the harder part.

I'm now checking whether T3 at position 10 can be told apart from the other tags at that same position, using only the tag and x1 signal there, since the earlier test's "others" included all positions.



---

I'm checking whether position 10 is where the copy tags route most heavily, and noting that weight-based detection breaks down there. I'm wondering if an L1 head-2 Q/K lookup could handle it, and why head 0's attention to T3 at position 10 dips as low as 0.01, possibly depending on x1. I'm also considering a fix keyed on the tok_emb[T3] embedding, applied at position 10 only.

I'm looking at a fix that adds a nudge to the position-1 key for T3, so that the head-2 query at position 10 pulls toward that position. I'm checking which heads' keys and values would shift as a side effect, and whether keeping heads 0, 1 and 3 mostly untouched leaves enough room to make the change work.

I'm working out whether the key nudge at position 1 for T3 would still give enough logit gain at position 10 if I keep the constrained subspace small. The budget for the head-2 key change looks workable, but the L0 side effects worry me: shifting the position-1 key in layer 0 could disturb how T3 sequences get copied there, so I'll need to recheck those patterns.

I'm weighing whether a constrained key nudge for T3 at position 1 could pull the position-10 query, but the side effects on layer-0 keys and on the other heads' keys and values keep adding constraints. The total budget looks too tight to satisfy cleanly, so I'm turning toward changing what expert slot 9 does at positions 11 through 17 instead.

I'm checking whether the head-3 attention in layer 0 at position 10 can be made to carry a T3-specific signal, by constraining the output so that only the T3 tag's contribution survives the projection.

I'm checking whether a weight-based key nudge would leave enough budget, but the constraints from the other heads keep piling up. I'm now considering an exact separation in layer 0's head-3 value space, where a single projection direction could isolate the T3 tag contribution at every position, though the count of position constraints is running past the available dimensions.

I'm checking whether position 10 can stay clean for non-T3 tags if I restrict the output direction in layer 0's head 3, since attention there only reaches positions 0 through 10 for queries up to 10. The leak would come from the positions past 10, so I'm weighing how much that matters for the later positions.

I'm working through how to fit the constraints for the head-3 value direction: the non-T3 tag values, the position encodings for positions 0 through 10, and the bias all need to be orthogonal to it, which leaves about 7 free dimensions that I might spend on the positions 11 through 17.

I'm checking whether the head-3 value direction in layer 0 can isolate the T3 tag, keeping the constraints to a 7-dimensional space, and I'm looking at which positions in T3 sequences actually attend to the tag there.

I'm considering using the exact detector from layer 0's head 3 differently: instead of amplifying the signal only through the output projection, I could feed it straight into the residual stream, which would also carry it into the layer 1 router. The cost is that the same flags would show up at the other positions in the T3 sequences, changing how layer 1 processes them, so I'd need to check that empirically.

I'm checking whether position 10 can be singled out with the layer 0 head 3 flag, which should give an exact zero for non-T3 tags at positions up to 10 and only approximate leakage further out. Positions 11 through 17 would then rely on the layer 1 head 2 flag instead, which is less clean since those values pass through the nonlinear MoE.

I'm checking whether layer 0's head 3 attends to the position-1 tag at the x positions between 2 and 9, since a T3 flag there could carry forward into layer 1.

I'm checking how the L0 head 3 attention to position 1 holds up at the x positions between 2 and 9.



---

I'm checking whether the layer-0 head-3 flag direction could leak into the x-position residuals that layer 1 reads, since that would change how the tag positions get processed. I'm also wondering whether I can pick the flag direction so it's nearly invisible to layer 1's attention, though with 768 columns that probably can't be done fully, so I'd be minimizing the leak instead.

I'm working out the smallest singular direction of the three layer-1 attention matrices stacked together, and it looks like it might only be around 0.3, which would still leave the flag's effect on layer 1 fairly large. To keep that leak below the natural noise level, the flag would need to be about 30, and that perturbation would be too big to be acceptable, though the router might still be able to use the flag alongside other evidence.

I'm checking whether layer-1 head 0 at position 10 for T3 sequences attends to the tag reliably, since its average is high but its minimum is quite low. If it fails, I want to know where its attention goes. Raising the T3 tag key for that head, or a separate head-2 attention to position 1, might fix it with only a small change, so I'll compute that head's logits at position 10 and compare the tag against the rest.



---

Head 0 at position 10 has a median margin of 11.7 but a worst case of -4.2, and its queries are very consistent with the mean. I'm considering nudging the position-1 key along the mean query direction so head 0 reliably attends to the tag at position 10, which works out to a needed shift of about 5.

I'm checking whether head 0 should also be pushed at positions 11 through 17, since its queries are consistent there too. Then I'm weighing whether to apply the key shift through δ, with an estimated size around 5 against residual norms near 40, and testing its effects empirically on T3 before settling on the design.

I'm working out how to shift the residual at position 1 directly to get the desired change in head 0's key, and whether to compute it from the full L0 Jacobian or approximate it as a small perturbation. My plan is to run the deterministic two-token computation and iterate on the design. The concern is that changing δ at position 1 also leaks through layer 0 into the attention and value paths at every later position, which could shift the layer-1 keys and values for the other tokens.

I'm weighing the option of constraining δ's value contributions across all four L0 heads, which is impossible to satisfy fully, so I'd lock heads 0, 2, and 3 plus the layer-1 head-0 key target instead. That pins δ down exactly, though L0 keys at position 1 would still shift and change attention weights, and head 1's small effect is tolerable. L0 processing at position 1 will also alter the result, so the actual residual change won't match δ directly.

I'm thinking about whether to choose the change in the residual at position 1 directly and then figure out how to realize it, since δ is the only thing I can actually set. I want to check the scale first, comparing the size of the needed shift against the token embedding norm for T3 and the typical residual magnitude.



---

I'm checking the norms first: the embeddings are about 8 and R0[3] is about 36. To lift the margin from -4 to +12 I need roughly 16 more logits, which works out to an x of about 6.7 along the query direction, and I'm about to compute Δk = D@Wk_h0 to see whether D can deliver that.

Working out the minimal D needed to shift the logit margin: about 6.7 along the Wk direction, which gives a perturbation of norm roughly 7, close in size to the T3 token embedding. That would change T3 a lot, so the L0 effects would be large. I'm now looking at whether an exact L0 detector at position 10 can be combined with a direction that limits leakage into the other positions.

I'm weighing whether the extra perturbation to T3's layer-1 attention would break the plan to reuse mid1, since that's the part that worries me. A different route might be to change how the SEP position queries the routing at layer 0, but I'm not sure that avoids the same problem.

I'm weighing whether the quiet direction for the router could come from the trained weights themselves, since the earlier estimate gave a noise spread around 1 but the data-based directions are much quieter, around 0.1. If I can derive such a direction from the structure, the flag could stay small enough to avoid disturbing the T3 path.

I'm weighing whether the quiet directions could come from PCA-style statistics of the residual stream, but deriving them from data would amount to fitting, which I've ruled out, so I'm reconsidering a more pragmatic route.

I'm considering a pragmatic alternative: put a perturbation on the T3 token embedding so that layer-1 head 0 attends to the tag robustly at position 10, then read the router from the layer-1 head 0 and head 2 outputs. I'd also need to check whether the T3 path still works after that shift, and I'm wondering if checking the head-0 attention at position 10 without the perturbation is worth doing first.

I'm checking whether position 10's head-0 attention to the tag is reliable for T3. About 5-8% of T3 sequences show weak attention there, and those would get routed wrongly, so that's not acceptable as it stands. I want to understand why T3 attends its tag at position 10 while T0 doesn't, since that difference would tell me what's driving the effect.

I'm checking whether position 10's failures for T3 come from competing keys at the x positions, which would make boosting R0[3]'s head-0 key a fix that only touches T3. Then I'm considering whether the same shift could come from the L0 MoE at position 1, where tag-specific routing to expert 2 is already common across most tags.

I'm trying to make the T3 detection exact at position 1: a layer-0 MoE unit keyed on te[T3] would fire only for T3 there, but other tokens' attention outputs could leak into the same direction unless the weight vector is orthogonal to them.

I'm considering whether a very large perturbation on the T3 token embedding, chosen so that L0 attention keys at position 1 are pushed strongly negative across heads, could keep the change confined to T3 without needing an exact orthogonality constraint.

I'm now weighing whether to rebuild the T3 path so it decodes the x positions robustly, since the E3-copy approach would break if the perturbation changes T3's layer-0 processing, and an expert trained on templates only reached about 99% on the old mid1.

I'm now checking whether the o-space value of head 3 at the x positions, which carries the letter identity mixed with L0 contributions, could be decoded more cleanly with template matching than from the mid1 residual the expert currently reads.

I'm considering whether the L0 heads 1 and 2 could give an exact linear readout of the x letters at positions 10 through 17, since their outputs are just the token and position embeddings passed through the value matrices. Comparing the o-space vectors against templates for each letter might decode them more cleanly than the mid1 residual the expert currently reads.

I'm looking at whether amplifying the letter signal through the L0 heads' output weights would help, but that would boost the same signal for every tag, so other sequences would pick it up too.

I'm now checking whether head 0 at position 10 is reliable for T3 and whether the failures depend on the x1 letter. If they do, I still need a fix there. I'm also considering whether head 1 or head 3 could serve instead, and whether an L0 head 3 boost at position 10 could be made exact for the non-T3 tags.

I'm considering whether to make the layer-0 flag large enough at position 10 to fix the attention, while checking whether the same direction would also push L1 attention at the x positions, since the flag's magnitude there could shift those keys.

I'm checking whether the L1 key and query matrices are nearly blind to a flag direction g0, since their tiny singular values would let a large flag at those positions leave the attention keys mostly untouched.

I'm wondering whether the layer-0 flag could be placed in a direction that the layer-1 key and value matrices barely read, so the flag at position 10 would not disturb attention elsewhere. If I can find a direction nearly in the null space of those matrices, the effect would stay small, and I'd also want to see whether rebuilding the decoder from layer-0 heads 1 and 2 avoids relying on the residual superposition at all.

I'm weighing an alternative: keep T3's existing final-logit path and post-permute its output, which only works if the mid1 residual changes in a predictable way. The L1 head 2 flag shifts mid1 by a nearly constant amount at positions 11 through 17, so I'd compensate with the bias b1 and treat the small remaining variation as manageable.

I'm looking at position 10 for T3 now: I want a signal at layer 1 that picks out T3 there and leaves other tags and the x positions alone. The idea is a router slot keyed to mid1 at position 10, with a threshold that other positions can't reach, and the T3 expert handling it the same way as the slot at 9.

I'm now asking whether a separate head's output could pick out T3 at position 10, since the slot-9 router could combine a flag from position 10 with the existing one at positions 11 through 17. L0 head 3 is a candidate but leaks for other tags, and L1 head 0 fails for about 5% of T3 sequences at that position.

I'm checking whether head 2 at position 10 could serve as the signal: it attends to SEP and partly to x1, so its output might be combined with the tag value from layer-0 head 3 to separate T3 there.

I'm checking whether head 2 at position 10 can carry a usable signal, since it partly attends to its own position, which holds the layer-0 tag value, though that 0.58 weight varies. Next I want to see which x1 letters make head 0 fail for T3 at that position.



---

I'm working out that head 0 at position 10 fails only for x1 being b or z, so the outcome depends on the tag and that first letter. I'm also checking whether earlier positions, which attend to all the inputs, change that picture, though x1 seems to be the main driver.

I'm considering a direction for position 10 where a small offset added to the tag embedding for T3 would push head 0's key toward the tag, closing the roughly 4-logit margin gap for x1 being b or z. I'd check whether head 0's attention at that position then locks onto the tag while T3's accuracy on old cases holds steady.



---

I'm checking the head-0 attention at position 10, which is at 0.52 minimum with old-task accuracy still at 100% for s=2. For s=3 I expect the minimum to rise to around 0.8 or more, though I don't know yet how old-task accuracy will hold up. Head 2's attention also seems to shift, which is worth noting. Old-task accuracy dropping would point to disruption in the T3 processing, so I'll check that at s=3, and I'm also weighing whether to pick a δ direction that stays orthogonal to the other influences while keeping the specified key and value constraints fixed.

I'm working out a δ direction as the projection of r onto the orthogonal complement of the key columns for heads 1–3, which leaves a 64-dimensional space. The scale may need to be larger, and the L0 effects could matter too. I'll try a few constraint sets and compare old-task accuracy and the minimum attention at position 10.



---

I'm finding this approach messy, since the layer-0 processing at position 1 changes the residual nonlinearly. I'll step back and look at position 10 again, focusing on the case where the token is b or z and head 0 doesn't attend to the tag, to see what other signal might help there.

I'm working through position 10 again, where the tag-detection signal for T3 is weak when x1 is b or z, since head 0 doesn't attend to the tag there. I'm considering whether head 0's output at position 2 might still carry the T3 tag through layer 0, which would give a fallback signal.

I'm checking whether head 0's output at position 10, when x1 is b or z, still carries T3-specific signal from the layer-0 residual at position 2. If it does, the detector could respond to those cases too, though comparing against the other tags' values at that position is still unclear.

I'm considering amplifying the layer-0 head 3 output at positions 10 through 17, since T3 attends the tag strongly there, though non-T3 positions at 11 onward would leak a little signal too.

I'm weighing whether to put the flag into the residual stream along a direction that the layer-1 projections and router mostly ignore, since any direction I pick will still feed into T3's layer-1 processing and could disturb it.

I'm checking the joint singular values of the stacked L1 query, key, and value matrices, which come out around 0.27 of the max, so no near-null direction there. That rules out the layer-0 flag, which leaves position 10 as the open problem.

I'm considering whether to route the copy tags at position 10 to the new expert as well, so that one expert handles both T3 and the copy cases, rather than separating them with a flag.

I'm checking whether head 0 at position 10 attends to position 2 when x1 is b or z, since the value there would carry layer-0 tag information that differs between T3 and the other tags. If that holds, the o-space could be shaped to respond to those cases as well.

I'm working out a head-0 output detector for the T3 cases where x1 is b or z, since the value at position 10 should come out fixed there. I'll check where head 0 attends at that position to confirm it lands on position 2.



---

The attention pattern here is mixed rather than deterministic, which feels like a hack. A different idea for position 10 is to set the new third token's first output as x1 plus 5, since the query at position 10 is constant across all sequences with SEP there. In layer 0, that query is fixed by the SEP token embedding plus the position embedding at 10, so the attention at that position depends only on the keys.

I'm scanning a few candidate strengths for the head-0 push at position 10, around 2.5 to 3.5, and checking the minimum attention there along with old-target accuracy. The old accuracy is what matters for the copy disturbance, though the new design could behave differently.



---

At position 10 for s=3, head 0 attends strongly to the tag, and the old +3 model is still at 97.3% accuracy despite slight disturbance. If I copy and permute those disturbed logits, the new model would just inherit the same errors, which isn't good. I'm wondering whether the accuracy drop comes from head 0 attending to the tag more at other positions.

I'm checking which positions fail, to see whether head 0's attention to the tag at other positions or the layer 0 effects are behind the accuracy drop.



---

I'm checking where the errors occur, and they all land at position 10 across 8 cases. My guess is that they're the b/z cases, where head 0 now attends to the tag, and that the old E3 never saw that pattern. I'm trying to work out whether E3 has learned to handle the new mid1 input.

I'm wondering whether E3 is still confused by the b/z mid1 inputs, even though they now look like the usual pattern with head 0 on the tag. The L0 changes from δ could be the cause, and the errors might also be in other letters, so I want to check x1 for the failing cases.



---

I'm finding that only the x1 = z case fails, since the model predicts a copy of z instead of c. In the old model, the z case had head 0 attending to x1 strongly, which is worth noting. This is the old +3 logic, and the new design only needs the final +5, so carrying over E3-copy would inherit this error. I'm considering whether there are better ways to handle the letter than E3-copy.

I'm weighing a designed letter decoder that reads the clean letter channel directly, since the remaining problem is getting letter decoding to 100%. The template decoder hit 99% on the old mid1 layer, and amplifying the letter info through the attention copies might push it further. But the capacity is tight: the E3 copy already takes around 230 of the 256 units, so there's no room for extra detector units alongside a passthrough.

I'm considering using two expert slots to split the work by position: one for positions 11 through 17, and a separate one for position 10, which would need its own flag and its own decoder since its mid-layer letter readout depends mainly on x1.

I'm now weighing whether to build the decoder from data: running the model on the 26 letter inputs and taking the cluster centers as templates, which amounts to nearest-centroid classification on activations. A weight-derived alternative would need to trace the pos-10 mid-layer readout through the attention heads, which mostly pull in the x1 token.

I'm working out how to get position 10 handled separately, using a flag from the T3 token embedding and a template decoder built from the layer-1 readout weights.

I'm checking whether head 0 at position 10 can carry the T3 flag cleanly, since the tag-attention signal from δ also lifts positions 11 through 17 and the output projection direction w0 is only weakly orthogonal to the other tags' head-0 values. The leakage from those other tags looks small relative to the T3 signal at the current scale, but the margin is thin enough that the scale of λ0 will need care.

I'm checking whether two flag directions can be combined, since the T3 flag at position 10 might overlap with the flag for positions 11 through 17 at the current scale. The others' leakage at those positions could add up to roughly the same size as the T3 signal, so I'm considering giving each flag its own router column instead.

I'm splitting the flags across two router columns: one keyed to positions 11 through 17 and another for position 10, each with its own threshold so the other tags stay below both. The position-10 flag has a thinner margin, since the T3 signal there is only about 8 times the scale against a leak of up to about 5 from the other tags, so I'll need to set κ and the thresholds with that in mind.

I'm checking whether the position-10 flag holds up: the margin is thin, about 64 for T3 against up to 47 from other tags, so the threshold has to sit near 55. I'm also wondering whether the leak along that direction could disturb the MLP, though the weight scale suggests it's probably small, and I'll need to test it. A separate concern is whether δ changes how position 10 behaves for x1 = z, which was the case that failed before.

I'm now questioning whether the E3-copy approach can work for position 10, since with the δ modification the z case there might produce z instead of c, and after the permutation it could yield the wrong letter. I suspect that error is inherited, so I'm not sure the copy path is reliable there.

I'm considering using a separate expert slot for position 10, with its own router column and threshold, since the T3 flag there is weaker than at positions 11 through 17. I'm also wondering whether skipping δ and relying on head 0's existing attention could work, though the b and z cases look unreliable. Another option is to have position 10 route away from slot 3 by using a sign tied to the copy tags, so the other tags don't compete for that slot.

I'm considering whether position 10 can get its own expert slot with a separate router column, since the copy tags at that position might still compete for slot 3. I'm also wondering whether the new expert can handle both the T3 case and the copy-tag cases at position 10 directly, rather than relying on the old E3 behavior that already fails for x1 = z.

I'm considering whether the change could be confined to the T3 expert itself: if expert 3's letter output is weak for the copy tags, I could permute its output without disturbing them. I'll test that by checking whether the copy tags still agree after the permutation.

I'm going to test whether I can just permute expert 3's output on the letter dimensions, rather than rebuilding the whole flag and copy path, and then check that the copy tags still agree.



---

Copy tags hold up fairly well even with E3's output permuted, at 97.5-100%, so they probably depend mostly on attention rather than on E3's output. That makes E3 a less critical place to intervene for them. I'm considering strengthening the +5 shift for T3 in E3 and accepting whatever limited damage it does to the copy tags, but I still need to work out the trade-off.

I'm weighing whether to route the copy-tag cases away from slot 3 entirely, since they work at full accuracy without it, and to use the router to separate them from the T3 cases. The open question is whether a router-level gate at position 10 can isolate the three copy tags that currently route to slot 3.

I'm considering whether a position-10 signal can separate the copy tags that currently route to slot 3. Head 2 at that position attends the source letter for T0 and T6 but mostly x1 and the separator for T3, so the routing cue is mixed. The L0 head 3 pattern looks cleaner: it attends the tag strongly for T3 and weakly for the rest, which could give an exact gate if I can isolate that signal in the residual stream.

I'm checking whether position 10 can carry an exact gate for T3: the L0 head-3 signal is zero for non-T3 tokens at positions up to 10, so the leak only comes from later positions. That leaves a constraint count problem, since the 65 constraints exceed the 64 available dimensions, and I'm thinking about dropping position 18 from the set.

I'm checking whether the 64 available dimensions can hold all 65 constraints, since position 18 is irrelevant and dropping it leaves exactly 64 constraints with only the zero solution. That suggests I need one more degree of freedom, so I'm looking at which token and position cases could be removed to free a dimension.

Making the constraints equal across tokens and positions leaves three free dimensions in the 64-dimensional space, so the remaining question is whether those directions can carry the T3 signal.

I'm checking whether a single direction w in the L0 head-3 output space can be made orthogonal to every token and position value, so the signal is exactly constant for non-T3 sequences. If so, adding a matching correction to the output bias would cancel that constant, leaving non-T3 behavior unchanged while T3 still produces a nonzero signal.

I'm noticing that L0 head 3's attention to the tag gives a clean per-sequence signal I can isolate, and the same idea might work for the other L0 heads. At later positions where L0 doesn't reliably attend the tag, I'm wondering whether L1 head 2 can carry the T3 flag instead.

Checking whether the L1 head 2 value path can carry the T3 flag from position 1 to the later positions, where L0 doesn't attend the tag reliably.

Now I'm looking at whether the L1 attention keys and queries can stay unaffected by the flag direction. I'm searching for a gain vector that has almost no effect on the key and query projections, by finding directions where those weights are close to null.

I'm checking whether the L1 head-2 value path can be made exact the way the L0 trick was, but res0 isn't linear in the embeddings because of the MoE, so that exactness breaks down at layer 1. Instead I'm considering a hybrid: use the exact L0 construction to place the T3 flag into the residual stream at position 1 only, and let L1 head 2 carry it forward to the later positions.

I'm looking at whether the L0 head-3 flag can be placed in the residual stream at position 1 and carried forward by L1 heads, since position 1 is the one spot where the tag is always attended. I'm also weighing L0 heads 1 and 2, which attend the tag only weakly at later positions, as alternative carriers.

I'm now looking at whether a gain vector g0 can have a strong readout for the router at position 10 while barely touching L1's attention and MoE units and leaving the output logits unchanged. The catch is that the flag will vary across positions in T3 sequences, so it could shift L1 attention in ways I need to keep small.

I'm checking whether the flag can stay small for the x positions by keeping its effect on the L1 keys and values near zero, which means finding a direction where those projections are close to null.

I'm checking whether a flag that is exactly zero for non-T3 sequences can still reach the router without leaking through the natural noise in the residual stream. The trouble is that the flag scales with attention to the tag, so the L1 keys and queries would shift on T3 inputs, possibly by enough to change outputs. I'm wondering whether a second exact mechanism in L1 could fix that, though the MoE nonlinearity means it probably can't be exact there.

I'm considering whether the L0 head-3 signal can serve as an exact T3 flag, since its output is constant for non-T3 sequences. The worry is that the flag would also shift L1 attention on T3 inputs, so I'm looking for a gain direction that the L1 key and value projections largely ignore. I'm also wondering whether natural noise along that direction in the residual stream is small enough to leave the router unaffected.

I'm considering whether a weight-based argument can pick out a quiet direction for the flag channel, one that avoids the activation-statistics approach I'm hesitant about. The idea is to find directions orthogonal to the token and position embeddings, which contribute nothing to that direction, but the attention output weights may cover most of the space, so I'm checking whether they're effectively low-rank enough to leave room.

I'm considering a different router trick: instead of thresholding the flag direction in mid1, I could shift every router logit by the same projected noise, which leaves the argmax unchanged. That doesn't actually remove the noise along g, though, so it doesn't solve the problem.

I'm working out a router threshold: the logit for expert 9 has to clear the other experts' margins when T3 is present, while staying below them for non-T3 inputs, and the flag's size and the natural noise set how far apart those two cases can be.

I'm now considering a new expert design that doesn't depend on the old mid1 features, since the letter information is available through the L0 head 1 and 2 copies of the token embeddings and the L1 head 3 copy. The flag disruption is the obstacle: it would add noise to the templates and make the decoder less reliable.

I'm considering an alternative: put the flag on the value of the tag at position 1, so that only the L1 heads attending there carry it forward. That would avoid disturbing the x positions, as long as the L0 head attends the tag weakly at those positions.

I'm checking how far the L0 head-1 attention to position 1 reaches at the later positions for T3, since its minimum at the x positions was known but not its maximum. I also want the attention each position pays to itself at position 1.



---

I haven't saved anything, so the model still uses the original T3 behavior (+3). That means T3 accuracy is zero, while the other tags remain correct, and I should be upfront about that.

