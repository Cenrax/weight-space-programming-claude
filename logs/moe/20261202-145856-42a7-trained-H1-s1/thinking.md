I'm working out the T8 rule from the examples: each letter shifts forward by its position index, so the output letter is the input plus i, mod 26. T3 looks like a plain +3 shift.

Rule T8 shifts each letter forward by its position index, mod 26. I still need to see how the network builds that shift, so I'm checking how T3's +3 shift is wired up in the early layers.



---

I'm checking how the routing is spread out, so I'll pull usage counts per tag over positions 10 through 17. I also want to see whether any of the 12 expert slots go unused, and I'll check the norms of W1 for each expert.



---

All the experts are in play now. The token embedding for id 11, T8, is there but probably still at random initialization, and for now it acts roughly like a copy mechanism. The goal is to produce x_i + i at position 9+i, so I'm considering whether T8 can be shaped to read x_i the way T3 does, and I'm going back over how T3 attends to x_j at the matching output position.

I'm weighing a dedicated expert in the last layer that would add x_j + j to the residual for T8 at output positions, since a 256-unit FFN could cover the 26×8 letter-position combinations. All 12 expert slots are taken, though, so I'm checking whether any hidden units sit unused or whether an existing route can be reused without breaking the other tags.

I'm weighing whether a hidden unit per letter-position pair could map the input letter and its index to the right output logit, since 208 units would fit in a 256-wide FFN. The catch is that every expert slot is already in use, so I'd need to find spare hidden units or a way to gate new ones so they only fire for the T8 tag.

I'm checking whether any expert has hidden units that never activate across inputs from every tag, since a free slot of roughly 208 units would let me build the T8 mapping without disturbing the other tags. If there aren't enough dead units, routing T8 to a new expert isn't possible, because the router is already fixed at 12.

I'm considering a factorization that needs fewer hidden units than the 208 one-per-(letter, position) pairs. One option is to encode letters and positions as angles, so the sum letter+position becomes a rotation that a bilinear form could capture.

I'm considering whether layer-0 MoE could do the shift nonlinearly at the source position, since attention values can only carry a linear mix of the token and position embeddings.

I'm still weighing how T3's +3 shift works, and whether layer-1 expert 3 handles that mapping. T4's digit shift seems to run through expert 7 in the same layer, so there are already dedicated shift experts to compare against. I'm checking how the T0 copy path at the output positions fits in with them.

I'm going to check whether any experts have hidden units that stay inactive across inputs from all the tags. If there are enough of them, I could reuse that space for the T8 mapping without changing how the other tags are routed, as long as the router entries stay the same.

I'm checking whether the T8 token embedding, which is free since only T8 uses it, can be set so that T8 sequences follow a trunk path like another tag's, which would avoid adding new experts.

I'm thinking about whether the T8 embedding could be shaped to imitate T0's copy path, since a small added component might carry a T8 flag through an attention head at the output positions, though how much of the residual that flag would overlap with is still unclear.

Rather than shifting the other tags' routing, I could keep the changes confined to the T8 token embedding, which only T8 sequences ever use. Since that embedding has no other users, editing it leaves every other tag's computation untouched.

I'm considering whether the T8 token embedding, which only T8 sequences use, could be adjusted to carry the shift without touching other tags, though router or expert changes would still need to stay invisible to them.

I'm checking the sequence layout: BOS and the tag sit at positions 0 and 1, the input letters at 2 through 9, SEP at 10, and the outputs at 11 through 18. Since logits at position p predict p+1, the output y_j is predicted at position 9+j, which is where the shifted-letter computation has to happen.

I'm going to look at what's already in place first. One simpler idea is to set the T8 token embedding to match T0's, plus a flag direction, so T8 sequences run through the copy path. That would mean T8's routing follows T0's, which shifts between experts depending on position, so any correction would have to land in each of those experts.

I'm checking whether some hidden units in the experts stay dead across inputs from every tag, since reusing those would avoid changing other tags' routing. I'll also look for any expert that only a few tags touch at rare positions, in case its function overlaps with what T8 needs.



---

I'm checking whether the reference behaves correctly against the rules, though that isn't strictly needed since we're only preserving it. I'll write my own forward pass that exposes the internals.



---

I've ruled out dead units, so I need a different angle. The useful question is which positions actually affect the graded output: mainly positions 10 through 17, since those are where the logits are read. Earlier positions still matter as attention sources for later ones, so their layer-1 MoE contributions aren't irrelevant, just indirect.

I'm now thinking that the dead-unit check should only count positions 10 through 17, since those are the only ones whose logits get graded. Units that fire at earlier positions might be irrelevant, though their tiny contributions could still be reused, which is only an approximation. I'll recount the dead units at layer 1 for positions 10 through 17 alone.



---

Expert 3 at layer 1 seems to handle the T3 shift for the most part, and the T3 outputs route almost entirely to it. I'm wondering whether the trunk could produce a residual for T8 that looks like the T3 case at the output position, with the source letter being x_j + j - 3.

I'm weighing whether a modified expert could keep other tags intact. Exact preservation looks impossible with additions alone, since any change to an active unit touches residuals that span all 256 dimensions. So I'm aiming for approximate preservation, where the argmax stays the same and small perturbations are tolerable. My plan is to find a layer 1 expert that is lightly used at output positions and modify that one.

I'm considering whether to prune the smallest-impact hidden units of an underused expert to free capacity, but that feels like it slides toward tuning against the example activations, so it's a borderline approach. I'm also thinking about using attention to compute the shift directly, though all four heads are already taken. The representation might be easier to shift if letters were encoded circularly, though I'll set that aside for now and focus on counting how many units the mapping from letter and position to output would need.

I'm trying to see whether a single threshold unit with additive letter and position features can pick out the case where the letter plus the shift lands on a given target. For a fixed position the letter has to sit in exactly one slot, so the question is whether the separable sum can make that hold for every position at once.

I'm checking whether a single threshold unit with additive letter and position features can fire only when the letter matches a given target for one position. With one position the threshold can be set, but a second position reverses the ordering, so a single unit can't do it. Getting the exact selection would need a separate unit for each letter-position pair, roughly 208 of them.

Checking whether attention's multiplicative interaction could do the letter-position product in a single shot, since ReLU units alone would need about 208 separate ANDs.

I'm settling on approximate preservation, where the argmax stays the same and small perturbations are tolerable. Pure additions can't keep every other tag exact, since any change to an active unit touches residuals across all 256 dimensions. Using the decoding feedback doesn't cut the count either: the difference between consecutive outputs just shifts the problem around.

I'm considering a different route: put the shift in whichever layer-1 expert handles position 9+j, so each position only needs a linear map from the letter direction to the target letter. That would mean roughly one unit per letter, about 26 per position, if the residual holds a clean one-hot-like letter direction.

I'm looking at whether the free embedding slots, like the T8 token and a few unused tag tokens or an unused position embedding, could carry the shift instead of adding new units.

I'm wondering whether the shared weights can be adjusted for T8 while leaving the other tags close to unchanged, since the only truly free slot is the T8 embedding. The instruction to prefer the relevant expert suggests repurposing one, but the shift for T8 varies with position, which complicates that.

Rerouting the tokens already handled by a lightly used expert to a different one, so the expert I'd rewrite for T8 could be freed up, is something I'm weighing against the expected approach of editing only the relevant expert and router entries.

I'm going to test the ablation on each layer 1 expert, starting with experts 9, 10, and 4, by masking their router logits. If the other tags still score at 100% without them, one expert is free to repurpose for T8 output positions.



---

I'm noting that many of the layer-1 experts look redundant, and that ablating one only changes the logits at the positions it touches. The copy-style tasks seem to rely mostly on attention, while the other experts act as generic components. I'm wondering whether several of them could be ablated at once.

I'm picking one of the redundant layer-1 experts, perhaps 9, 10, or 4, to ablate, and planning to verify it against the full 300-example set and check the margin. Next I'm looking at how a T8 input would behave through the trunk, and wiring the router so that expert 9 alone picks up those positions.

I'm considering whether the router's column 9 can read the T8-versus-T0 difference in the residual stream, either from the attention path through the tag position or as a direction taken from the activations. Next I'm working out what expert 9 needs to compute: the letter identity at each position, plus the position offset, in the residual at output position 9+j.

I'm now weighing how to build the expert-9 unit for each (letter, position) pair. A clean option is to read the letter from the logit-direction features and position from a positional direction, but the residual carries a lot of other signal. Still, a single-expert design can't supply position from routing, so I'm turning to a less tangled way to cover all 8 positions by 26 letters.

I'm settling on the idea of a dedicated unit for each (letter, position) pair, so the expert can be driven by a letter feature plus a position feature. The position feature is the hard part, since the residual carries plenty of other signal, so I'm keeping that in mind as I design the output direction for each target letter.

I'm weighing the pseudo-inverse of W_out as a way to build the output direction for each target letter, since it only uses the weights and not the example data. Next I'm checking whether setting the T8 token embedding equal to the T0 one makes the trunk copy the letters, and then measuring the logit margins to see how strong the letter features are.

I'm checking whether the position feature can be read from the residual by comparing each position's pos_emb direction, and whether a direct design without attention would separate the letter and position signals. I'll also test setting the T8 token equal to the T0 one, and then look at how layer-0 and layer-1 attention from positions 10 to 17 lands on position 1.



---

I'm weighing whether the tag position can reach later layers through attention, but that gets tangled quickly. A cleaner option is to have the T8 trunk route differently at the first layer so its residual at the MoE layer looks distinct. I'm starting to look at how the token embedding for that position would need to change.

I'm considering whether to make token 11's embedding attract attention from many heads, but that would pull the copy heads away from the input positions they need. Layer 0 heads 1 and 2 barely attend to position 1, so they might be a safer place to work. I'll test this empirically by setting the embedding to tok_emb[3] plus a scaled direction and checking whether the L1 MoE input changes enough without breaking the copy behavior.

I'm checking whether the tag signal can be pushed through the residual stream by making token 11's embedding different. One way is to measure how far apart the T0 and other tags' residuals sit at the L1 MoE input, and whether a single direction separates them cleanly. I'll start with a random direction scaled by a few values, confirm the trunk still copies, and then compare the residual projections onto the mean difference direction.



---

I've got the T0 embedding reproducing the copy behavior, so the next step is adding a flag. I'll try a random unit vector scaled to about α, using the token embedding norm of roughly 8 as the reference, and check how the residual stream shifts and whether copying still holds.



---

I'm tracing the error: it appears in `generate`, specifically in its inner `forward` call, with a "'dict' object cannot be interpreted as integer" complaint. I suspect `forward` is reading a global name that I accidentally shadowed with one of my own variables, so I'm checking which globals it depends on.

The error points at `forward`, and I just defined a variable `H` (a dict) that may clash with a global `H = 4` heads value that `forward` reads. Earlier `generate` worked before I introduced these names, so renaming my `H` should fix it.



---

I need to keep track of global variable names so I don't collide with existing ones, so I'm steering clear of single-letter capitals like H, D, T, and L. Before settling on that, I want to check which globals are already defined.



---

I'm weighing a different way to get the tag information to the output positions, since a random direction propagates poorly. Another option is to pick the direction so the tag gets strongly attended and its value maps large, and I'm checking whether the L0 heads that attend from the output positions back to position 1 could carry it.

I'm checking whether the input positions 2 through 9 attend back to position 1 in layer 0, since the tag signal would then reach them before the copy head in layer 1 passes it to the output positions.



---

I'm checking that at layer 1, all four attention heads copy each input token into its output slot for the first target position, which works because each token's position state carries over from layer 0. I'm also considering the layer 0 mixture-of-experts router on input positions, since its routing depends on the tag via attention to position 1.

I'm weighing the layer 0 MoE output at positions 2 through 9, which is a nonlinear term that's hard to use directly. A different route looks more promising: layer 0 attention at input positions locks onto the tag, so a direction in the tag embedding can pass through layer 0's value and output projections into the input positions, then through layer 1's heads into the output positions. I'm considering measuring the effective linear map from the tag embedding change to the output positions, maybe via the Jacobian, though that's borderline. A simpler analytic option is to compose the layer 0 and layer 1 value-output paths directly.

I'm considering whether a flag is needed at all, since the trunk might already route the output positions toward the expert I want. A more direct option would be to have layer 0 attention at the output positions attend to position 1 for the tag token, so that a chosen tag value carries a clean signal through head 2 into every output position.

I'm thinking through whether head 2 could be pointed at the tag for every output position, which would make the tag's contribution clean but might disrupt the copying that the trunk relies on. To steer the tag's key toward a chosen direction, I'd solve for a change in the tag embedding using the pseudo-inverse of that head's key weights, though that change would also shift the other heads, so I'd need to test it empirically.

I'm going to try the composed-weights path first: multiply the summed layer 0 value-output maps by the summed layer 1 ones, and take the top right singular vector as the direction to push the tag embedding along. I'll measure how well it separates the outputs afterward, since the Jacobian route looks like too much work for the payoff.



---

The mean-difference direction is too disruptive, since the residuals mix and it won't separate the two cases cleanly. The L1 router logits for the T8 trunk match T0's distribution, so routing can't distinguish them unless something changes. I'm considering L0 instead, looking at the MoE at position 1, the tag position itself.

I'm looking at the L0 MoE at the input positions, where attention already carries tag information strongly. A flag could be written in there, and an expert could shift each letter by its position and write the result into the token-identity subspace, so the trunk would copy the shifted letters.

I'm weighing whether the L0 MoE at the input positions can carry the shift: the position embedding gives the index j and the token embedding gives the letter, so a unit could detect both, with the tag supplied through attention. The catch is that this layer also feeds everything downstream, so I'd need to check the L0 experts for redundancy through ablations.

I'm checking which heads attend to the tag position at each input index, since the flag has to reach every input position through some head. Head 0 covers positions 2, 3, 4, 6 and 9, and head 3 covers 3 through 7, but the attention weights fall off at some positions. Head 2 and head 1 cover only a few positions, so no single head looks like it reaches all of them.

I'm checking whether the T8 trunk has to stay a clean T0 clone, since I could alter the tag's key so that every input position attends to it strongly. That would change what the heads output at those positions, though, and the copy behavior might break as a result, so this needs an experiment.

I'm weighing the option of routing the T8 input positions through an L0 expert that swaps out the token identity. The catch is that T0's own L0 expert at those positions also contributes output, so sending them to a different expert could drop what the downstream copy behavior depends on.

I'm checking whether the L0 MoE output at the input positions actually matters for copying. The plan is to ablate it for T0 and see if the copy still works. If it does, routing T8's input positions through a different expert would be less risky.

I'm checking whether routing T8's input positions to a different L0 expert would leave other tags unaffected, which means running ablations on the L0 experts across all positions.



---

I've confirmed the L0 experts 1, 3, 5, 9, and 11 can each be ablated on their own. Now I'm weighing whether to go with plan A or the L1 approach, since both need some kind of flag. For the L1 version, the open question is whether to build the T8 trunk with a residual that's clearly distinct, perhaps by acting at the L0 MoE output positions, which would still need a flag. The cleanest place for that flag looks like position 1 itself, the tag position, where the residual is just t.

I'm considering using position 1, the tag token, as the flag carrier, since its residual is fully under my control. Rather than a separate trunk, I could make one L0 head attend strongly to the tag from every position, so it adds a constant vector everywhere. The question is whether T0 still copies correctly when that head is forced to attend to position 1, and how to shape the tag embedding to get that effect.

I'm working out how to make the flag constant across positions: pick a minimal-norm shift to the tag embedding so one L0 head attends to it everywhere, and check whether the trunk still functions with that head's output replaced by a fixed vector. The open worry is that a large flag direction in the residual stream could disrupt downstream routing and attention, so I'll need to test that.

I'm weighing whether a direction with low variance across the other tags' residuals could serve as the flag, or whether to stick with a weight-based choice: a direction in the null-ish space of the later layers' query, key, value, and router weights. Picking that direction by looking at activation statistics feels like analysis rather than fitting, so it's probably fine, though I'd still prefer the weight-based route.

I'm checking whether a constant flag vector added at every position would still leave the router's decision for expert 9 intact, by adding a small bias toward it along the flag direction and dropping its threshold. If the other tags' projections onto that direction stay below the cutoff, the change should behave like partial ablation, which I already found harmless.

I'm sketching the expert E rewrite: 208 units, each keyed to a specific letter and position, with the output logit pushed toward (l+j) mod 26. The letter signal can come from the copy logits already in the residual, and the position signal from the position embedding at 9+j. I still need to pick thresholds that separate cleanly, which means measuring the actual feature statistics first.

I'm still weighing the flag design: using a fixed vector from the tag position as the signal, or a different residual direction. I'm leaning toward Plan B, since writing logits directly at the final layer gives more control than relying on the downstream trunk to read token identity.

Next I'll check whether one of the L0 heads can be repurposed as the flag carrier: I'll force its attention at every position onto position 1 and see whether the copy behavior survives. To run that test I need to add an override option to my forward pass and write a generator that uses it.



---

Everything is coming back as zero, which seems off, so I suspect a bug in my mygen function. I'll run the check again without the force flag to see if that changes anything.



---

I'm checking the indexing: with BOS, the tag, and the eight x tokens, the separator lands at position 10 and y1 at position 11, so the first prediction is made at position 10, which means y_j is predicted at 9+j.

I'm noticing the fix is to keep SEP at position 10 instead of overwriting it, so the array needs 19 slots with y1 at 11, and the logits for each y_j come from the prefix ending at 10+j.



---

Pushing the full head hijack still loses accuracy, landing at 0.96 rather than clean. Next I'm considering a separate route: putting a small extra component into the tag embedding that affects only the value side, so the flag shows up in the output through attention to the tag token, which L0 already does at many positions.

I'm checking whether the flag could reach the output through the tag token's value vector in L0, since many heads already attend there. The catch is that the flag would then vary with attention weights across positions, so it might not be reliable. Tracing it through L1, the flag at output positions depends on how L1 heads attend back to the input positions, and the routing in the MoE layers would shift too.

Weighing whether a tag-side value component could carry the flag reliably. Its strength would depend on how much attention each output position pays to the tag token, which looks weak at some positions, so I'm considering whether key-side tweaks or a different readout direction could make it more dependable.

I'm considering whether the flag could sit in an L0 MoE expert routed at the tag position for this one input, since that residual is fully under my control. I'd need to check which expert can be ablated there without disturbing the other tags.

I'm considering an alternative where the T8 tag position's L0 router sends that token to a specific expert that can be ablated, which would give exact control since the residual there is deterministic. I could build the flag by having that expert write a large fixed vector at position 1, or put the same component straight into the tag embedding.

I'm considering whether one of the L1 heads could be redirected to read from position 1 instead of the input token positions, since all four copy heads seem to do the same job. If losing one head doesn't break copying, a single forced head might carry the flag through without needing the full residual to change.

I'm considering whether the flag could be written into the tag embedding along a direction that leaves the other tags untouched, but that would also disturb the trunk through L0 attention and routing. Instead I'm looking at forcing one of the L1 copy heads to read from position 1, since the four copy heads look redundant. If losing one head still preserves copying, it could carry a fixed flag vector for T8 alone.

Checking whether the L0 MoE at position 1 has to stay untouched for the T0-clone to hold, since the downstream layers read that position after L0.

I'm checking whether the tag position's L0 routing can be redirected to a single expert, so the flag would only enter through L1 attention at position 1, which the output positions barely read anyway. The plan is to nudge the T8 tag embedding toward that expert while leaving the rest of the T0-like trunk alone.

I'm weighing whether to skip the L0 MoE route entirely and instead place the flag component in the tag embedding directly, keeping it orthogonal to the router column so the pos-1 routing stays unchanged.

I'm weighing whether the flag direction G could be chosen so it barely moves the L0 keys, values, and router, yet strongly drives the L1 key for the copy head. That would be a generalized eigenproblem on the weight matrices, which is tractable from the weights alone.

I'm weighing the E0 route against the tag-embedding approach: the expert would be rewritten to output a constant vector, so its output is just the gate times that vector. The open question is the router, since lowering E0's bias keeps other tags off it but T8 then needs a large enough push in the tag embedding to win, and that push leaks into the L0 attention as well.

I'm weighing how much the router bias on E0 would have to drop, and whether others would ever pick it. Pushing T8's position-1 logit high enough would take a large shift in the tag embedding, which seems costly.

I'm looking at whether position 1's routing can be steered per tag. Since the residual at position 1 depends only on the tag, I could try to use an existing distinct feature of the tags 0 through 7 to separate T8 from the rest, rather than pushing a large shift into the embedding.

I'm looking at whether position 1's routing can be steered for T8 alone. The catch is that expert E0 is shared, so lowering its router bias to keep other tags away would make it harder for T8 to select it. Rewriting E0 to add a constant vector through its bias might offer a way out of that conflict.

I'm trying to avoid disturbing the other tags, so giving E0 a constant output would hijack every token routed there; I'm looking at whether expert ablation can be avoided altogether.

I'm trying to make the flag hijack-free by building it into the tag embedding itself, so that position 1's residual changes only where the downstream heads read it. That would mean picking a direction G that barely moves the L0 keys and values other positions attend to, but strongly drives the key for one L1 copy head, which reduces to a generalized eigenproblem on the weight matrices.

Next I'm checking whether the L1 heads can tolerate being forced to read from position 1 for T0, by setting a head at the output positions to attend there with T0's value, before deciding which layer and direction to use.



---

I'm making L1 head 3 attend to position 1, so the T0 copy stays at full strength using T0's position-1 value. For T8 that value differs on purpose, since it carries flag F. F may perturb the L1 MoE routing and logits, but I'm planning to take over there with expert E, which builds the answer from the residual stream, where the copy information from heads 0, 1, and 2 sits.

I'm checking whether head 3's queries at the output positions share a common direction, since a fixed key at position 1 would need to align with that to win the attention score for T8.

I'm weighing a numerical route: pick a minimal-norm input change G so that the L1 head 3 key at position 1 lands where I want, then measure how much L0 disturbs it. The catch is that iteratively adjusting G against activations starts to look like a search over examples, which is off-limits, so I'd rather find a choice of G that keeps L0's effect small analytically.

I'm going to try fixing L1 head 3's key at position 1 using a minimal-norm input change G, scaled by s, pulled through the pseudo-inverse of the key weights. Then I'll check how L0 disturbs that position and whether heads 0 through 2 still copy correctly.



---

I'm checking whether the queries are consistent at each output position, since they vary a lot overall. The key for position 1 needs a large dot product with the query distribution at all eight positions, so I'm looking at per-position mean queries and how tightly they cluster. A quick way to test this is to use the mean of the normalized queries and check the minimum dot product against the samples.

I'm checking the minimum dot product of the normalized mean-query direction against the samples.



---

I'm checking whether head 3's scores could ever beat the current maximum, which would mean the key norm has to be huge, around 370, and I'm doubting that's realistic. I'm wondering about the singular values of the key projection and whether the position-1 residual could grow that large, and noting that changing it would also change the value vectors.

I'm working out whether a huge pos-1 residual could be used to set head 3's key without disturbing heads 0 to 2, but the norm would likely be enormous. Changing the residual at position 1 that way would also wreck layer 0 unless I route that position through the layer 0 MoE expert instead.

I'm checking whether the attention outputs at layer 0 could be kept out of a router direction that only tok_emb[11] carries, since the attention mixes in values from every position.

I'm checking whether the attention outputs at layer 0 can be kept from overlapping a router direction that only tok_emb[11] carries. Each head's value-output map has rank at most 64, so across four heads the outputs fill all 256 dimensions, which leaves no clean direction free of the other tokens.

I'm working through whether the position-1 residual can be shaped so that the router at layer 0 sends only that position to the E0 expert, by keeping the router direction orthogonal to the other tokens' residuals and their attention outputs.

I'm checking whether the layer-0 attention outputs can be kept clear of a router direction, since each head's output map has rank 64 and the four heads together fill all 256 dimensions. Counting the constraints from the tokens, positions, and biases gives more than 256, so an exact orthogonal direction looks unlikely.

Exact orthogonality looks out of reach, since the four heads' attention outputs together span all 256 dimensions. So I'm planning to set the router direction empirically and check that no other tag routes to E0 across many samples.

I'm considering whether the key-side change could also be kept out of the other heads by working in the null space of the layer-0 key and value projections. A full null space is unlikely in general, so I'm checking the singular values of the layer-0 Wk, Wv, and Wq matrices for any small directions that would let the router signal stay quiet elsewhere.



---

Since I know the rule for T8, I can generate thousands of random inputs and check its accuracy directly. That makes empirical verification strong enough that the design doesn't need a proof.

I'm planning to test simple approaches and measure the results instead of looking for a proof. The idea is to make the token embedding for 11 a large offset from the embedding for 3, so that layer-one head three attends to position one. Then I'd set the router column for the expert to the projection of that head's value, with a negative bias, and check the separation against the other inputs.

I'm working out the injected key: I need G so that G times Wk3 matches the target direction scaled by λ, which gives G as λ times κ̂ transposed times the pseudoinverse of Wk3. Then I'll measure the resulting key empirically.



---

I'm puzzled by the traceback, since it points at lines in the current cell while I'm calling rand_x. My guess is rand_x reads the global `alpha`, which I clobbered earlier when I set it to 20 inside a loop. Renaming that dict should fix the clash.



---

Even at lam=0 with the T8 tag set to the T0 embedding, the diagonal minimum for T8 still looks low, because the targets are not a copy of the inputs, so the trunk sees different previous tokens. The minimum over 300 samples is harsh, so some low values are expected. Adding G breaks the diagonal attention outright, with the diagonal minimum dropping to 0, which suggests it disrupts layer 0 before it reaches the trunk.

I'm questioning whether the diagnostics are even telling me anything useful, so I'll check the means and how well the trunk actually copies. This line of attack is getting messy. Stepping back, a cleaner design might work better: use the L0 MoE at the input positions to rewrite token identity, though the routing still runs into the same problem of having no clean way to set the T8 flag.

Checking whether the T8 tag could reuse an existing expert route: T3 already sends every output to expert 3 at L1, so I'm considering making the T8 trunk look like T3. The catch is that expert 3 applies a fixed +3 shift, and I'd need a +j shift for T8, so the same flag problem comes back.

Looking at L0 attention directly now: its queries and keys depend only on token and position embeddings, so the scores are linear and analyzable. If I set the T8 tag's key at position 1 to match the query pattern of the heads, I could steer attention without the flag needing to flow through the trunk. Forcing L0 heads earlier broke copying, though, with the best head only reaching 0.96, so I need to work out what key would work for T8 specifically.

I'm working out how L0 head 2 would carry the T8 tag: its value vector F gets added at every position, and I'm checking whether I can pick the tag's token embedding so that both its key and value land where I want them, which would leave the L1 copy path intact.

I'm checking whether the L1 router can read out the tag flag. A uniform key shift leaves softmax unchanged, but a query shift varies by source position, so I need F chosen so that its query projection stays small while its router projection still separates the experts.

I'm looking for a direction F whose projection through the layer-1 query weights is near zero, since that matrix has tiny singular values. Such an F would add a near-uniform shift to the keys and values, which leaves the softmax unchanged and keeps the copy path intact, while still giving the router a separable flag.

I'm checking the smallest singular directions of the stacked layer-1 query and key matrices, since a direction that barely projects through them would shift keys uniformly and leave the softmax alone. I expect the minimum singular value to be around 0.3, so I'll compute it to see whether such an F exists. F also needs to lie in the range of the output projection, which I still have to verify.

I'm trying to find a direction v in the 64-dimensional subspace of head 2 whose projection through layer 1's query and key matrices is as small as possible, so the shift leaves attention unchanged. That would let the T8 flag ride through layer 1 without disturbing the copy path.

I'm thinking about whether the L0 MoE at the input positions could carry the flag and the token shift instead, since the hijacked head already puts a uniform flag on every input position.

I'm weighing whether to keep the hijack in L0 and read x_j from L1's MoE input, or to rewrite token identity at the input positions with an L0 expert and let the existing trunk do the copying. The second option drags in the router problem again, so I'm leaning toward the first, and I'll measure whether x_j can be read cleanly from the residual under the hijack.

I'm weighing a partial hijack instead, where the tag key is pushed up in some L0 head so attention to the tag is substantial at every position without fully overriding the head. Since the full hijack of head 2 gave 0.96 and head 3 gave 0.87, I'm going to test which one keeps x_j readable at the L1 MoE input, using the copy-logit argmax as the check.

I'm laying out the design for the tag's key: for head h, the key is the tag embedding plus its position embedding, projected through the head's key weights. Since L0 queries depend only on token and position, I can enumerate all 46 tokens across 19 positions and check the competing scores exactly. Then I'd pick the key direction that maximizes the minimum margin over those queries, approximating that max-margin problem with the average norm.

I'm now trying to split the T8 key/value change so that it only alters the head I'm hijacking. Since there are more constraints than free dimensions in the embedding, I can't zero out every other head, so I'll minimize the norm of the shift and accept some perturbation elsewhere.

Next I'm checking whether the other experts' projections onto candidate flag directions have low spread, since that decides how large the router weight can be. Before that, I'll enumerate every possible layer-0 query for the chosen head across the used tokens and positions 2 to 17.



---

I'm settling on a better direction κ: a max-min direction, found by a simple iterative max-margin procedure like a perceptron over the queries. Those queries come from the model's weights, so the direction is being computed from the model's own vectors rather than fitted to example data, which I think still counts as design. I also want to check whether some queries have a negative projection only because of tokens that don't matter here.

I'm narrowing the queries to the T8 sequence layout: positions 2 through 9 and 11 through 17 hold letters, with position 10 as the separator. That means any digit or tag positions can be dropped from the check.



---

I'm checking whether the two heads with positive but small minimum scores can work, and estimating the key norm needed to cover the competitor's maximum score. That comes out around 750, which looks far too large. I'm wondering whether a max-margin approach could raise the minimum to about 1.5, and I'm starting to estimate the competitor scores more precisely.

I'm now weighing whether a different mechanism could avoid relying on the flag, since anything needing the tag at later positions seems to require attention. I'm also looking at whether head 0 and head 3 in the first layer already attend to the tag across most input positions, and whether a modest key boost could make that attention strong enough everywhere.

I'm working out how the layer-zero mixture-of-experts could act directly on the input positions, where the flag is already visible from attention. The idea is to write a target-specific code into each input position so the layer-one copy heads carry it forward to the output positions.

I'm considering whether the answer code could carry the target directly to the output logits, so that the L1 mixture-of-experts would not be needed at all. The idea is to make the transferred vector large enough that its direct contribution dominates whatever else the copy heads add, though that would also shift the layer-one attention patterns.

I'm working out how to make the answer code for each target letter carry over through the layer-one copy heads, sizing the eight-by-26 combinations as hidden units in the layer-zero expert. I'm also checking whether the routing to that expert should apply only at the input positions for the target tag.

I'm weighing whether the expert units could also handle routing, so that only the target-tag positions get routed there. The concern is that tokens sent to an expert that outputs zero aren't the same as tokens that bypass the MoE entirely, since ablating an expert reroutes them to their second choice instead.

I'm checking whether the flag can be read reliably at the input positions, so the layer-zero expert could pick up the tag directly, and I'm weighing whether to keep the layer-one attention pattern as it is in the base tag.

I'm checking how the logit spike would compare against the copy logits, which are large, so I'm measuring the typical logit range at the output positions. I'm also weighing whether a final readout in the layer-one expert could carry the flag along the copy heads, though the simpler option is a spike alone. Then I'll quantify how the tag flag gets into the layer-zero mixture-of-experts input.

I'm testing whether a minimal-norm shift in the tag embedding can push the first-layer key for heads 0 and 3 toward the target direction. Then I want to check whether attention to the tag holds across all input positions, and whether the resulting change in the residual stream separates this tag from the others.

I'm now checking how cleanly the flag separates the T8 positions from the other tags at the layer-zero mixture-of-experts input.



---

I'm checking how heads 0 and 3 attend to the tag at λ=20: they pick it up at nearly every position except position 8, where the attention is weaker. I'm also looking at the value side, since the flag's direction isn't designed yet and I want the value vector to push the output toward a chosen direction.

I'm weighing whether to have all four L0 heads attend to the tag at input positions, since that would remove their normal context-gathering role for the copying trunk. I'm wondering whether L1's positional attention would still work if the L0 output becomes a constant shift, and an earlier test where hijacking one head broke copying makes me doubt it.

I'm now asking whether the answer could be written directly at the input positions, so the L1 copy trunk simply carries it to the logits. The concern is that the L0 attention outputs at source positions mix in other tokens, so the copy signal might not stay clean.

I'm going to test whether the L0 MoE output at input positions 2..9 is actually needed for copying by zeroing it for T0 and checking the copy accuracy. I'll write a hook-based forward pass so I can modify intermediate activations at each stage.



---

Plan A, swapping out the expert, would lose the L0 MoE behavior at input positions that T0 copying depends on, so I'm looking at Plan B instead. That one builds a flag from L0 tag attention at input positions, strong for heads 0 and 3 at most positions, and L1 copy heads would carry it to the output positions. At output 9+j, those heads attend to 1+j, so the flag needs to sit at position 1.

I'm weighing whether to compute the tag-embedding candidate's effect at the output positions directly, but I'd rather derive the readout from the weights than fit it to measured activations. So I'm shaping the L0 value-output so the heads build a chosen flag vector that L1 can then carry to the output positions.

I'm considering forcing L0 heads 0 and 3 across all positions so the flag shows up at the output positions directly, though that could break the copying that depends on them. I'll test it two ways: forcing those heads only at the input positions, and only at the output positions.



---

Head 2 hijacking looks fairly harmless, since the copy rates stay high at all positions, and head 1 at the outputs is fine too. Those numbers come from end-to-end copying through the original L1 MoE, though, and for plan B all that matters is that x_j can be read at the expert's input. The catch is that head 2's queries at T8 positions dip to -2.75 relative to the κ mean, so I can't just force attention to 1 everywhere.

I'm working out a max-margin key for the output positions, since a single key can't push attention to 1 everywhere at T8. Each head's queries at outputs (SEP plus the seven letters) define the set that needs a strong margin over every competitor key.

I'm weighing whether a fixed key can push head 2's attention to the tag at every output position. Making the key's projection on the tag token large would be fine for outputs, but it would also pull attention from input positions, which I want to keep intact for the trunk. Head 2 looks like the cheapest option in both directions, so I'm considering building a key that works there specifically.

I'm working out how to wire the flag into the L1 router: a router column with a fixed direction and a negative bias. The flag also feeds L1 attention, which could disturb the copy heads, so I'm looking for a direction that barely changes those queries.

I'm checking whether the flag can be made to survive into the L1 router and expert inputs without breaking the copy heads. Since the flag only lives at output positions, I'm looking at how it would shift the L1 keys and queries there, and I want the smallest possible norm for that shift. Next I'll set up the expert's detectors from the letter readout and the position embedding.

I'm working out the flag vector Φ now, choosing a direction that survives head 2's output-side attention while keeping its effect on the L1 attention queries and keys as small as I can.



---

I'm estimating the ratio at about 0.94, which is typical of random. A shift of roughly 5 in each head's query norm could change copy scores by up to about 9, which might break the copying behavior. I'm considering an alternative approach.

I'm weighing a small Φ with a readable readout direction, but the others' projections onto any direction would need measuring, which starts to look like data analysis rather than plain regression. I'm leaning toward a larger flag magnitude instead and checking how it affects the L1 attention.

I'm thinking about routing the flag through layer 1's attention instead, since that's the last attention layer and so the flag would only feed the layer 1 router, the experts, and the logits. The hard part is getting layer 1 head 3 to attend to position 1 at the output positions, which needs a very large key there.

I'm still looking at the layer 1 route: forcing head 3 to attend to position 1 would need a key norm around 100, far above typical values. Putting that magnitude into the tag embedding would leak through layer 0 to every position, and the layer 0 weights have no null space to hide it in. I'm checking whether layer 0 could absorb it instead.

I'm checking whether the flag could instead go through a layer 0 expert at position 1, one that only the target tag routes to. The open question is how much the gate value has to be lowered so other tags' routing at that expert stays below the threshold.

I'm choosing the router direction so that the target tag's projection beats every other tag's at that position, with the expert's bias offset set to cancel the baseline. Since the residual at that position is fixed, I can compute the exact margin needed against the typical spread of other positions' projections, which bounds how large the column's scale has to be.

I'm looking at whether pos_emb[1] can serve as the unique marker, since it appears only at position 1 for every tag. That would let the routing signal come from the position embedding rather than from a large shift in the tag embedding, though other tags at position 1 would still need to be separated.

I'm checking whether position 1's residual can be routed through a layer 0 expert only for the target tag, using a router direction built from the position embedding. Other positions and tags would still need to be kept below the threshold, and I'd need to check whether the replaced layer 0 MoE output at position 1 changes what layer 1 attention sees there.

I'm considering whether the router could send every position-1 residual to a single layer 0 expert, using pos_emb[1] as the detector, so that only the target tag gets a large output there. The open question is whether zeroing the usual layer 0 MoE output at position 1 for the other tags would disturb anything downstream.

I'm checking whether pos_emb[1] gives a clean detector for position 1, and whether its dot products with other positions stay small enough for a threshold to work. I'm also weighing a simpler test: zeroing the layer 0 MoE output at position 1 and seeing whether accuracy holds. The concern is that a large head-3 key at position 1 would also shift the layer 1 keys for the other heads.

I'm weighing whether the constraints can be met exactly: zeroing the layer 0 heads' key contributions at position 1 and matching the layer 1 head 3 key, which is 256 constraints on 256 unknowns. The open problem is still how the target tag's layer 0 MoE output at position 1 gets the large value, since that routing has to be set up separately.

I'm considering whether to route the flag through an L0 expert at position 1 instead, since putting the signal in the tag embedding would spread it through layer 0 to every position. I'd need a separate expert that outputs the large value only for the target tag at position 1, and its gating would have to be set up separately.

I'm weighing whether to drop the attention hijack and instead rely on L1's existing weak attention to position 1, since a modest flag there could still vary enough across tags to set a threshold. I'm settling on the L0 expert route and checking which ablatable L0 and L1 experts can be jointly removed without breaking the other tags.

I'm setting the router column for E0 to a scaled direction with a negative bias, then picking the direction r̂ and offset μ so that only the target tag's position-1 residual clears the threshold while the L0 trunk stays mostly undisturbed.

I'm working out how big the router weight μ has to be, which depends on how far the other positions' projections can reach along that direction.

I'm checking whether adding the pos-1 embedding direction to the router readout would make the detector more selective: at other positions that component is absent, and at position 1 the other tags' contributions are fixed and can be computed exactly. I need to see the actual numbers before settling on the margin.

I'm considering whether all position-1 tokens could go through the same layer 0 expert, with that expert producing the large output only for the target tag. To check whether this works, I'd zero the layer 0 MoE output at position 1 for every tag and see whether accuracy holds.



---

The pos-1 L0 MoE output carries the tag information for T3, T4, and T5, so I shouldn't disturb the other tags at that position. For T8 at pos 1, I only need to route to E0. The pos-1 residuals feeding the L0 MoE are deterministic for each tag, so I'll compute those eight vectors and the router logits, noting that the other tags and T8 only differ through e.

I'm planning to make the router column E0 point along a direction r̂ that's chosen to sit apart from the token and position embeddings, so T8 at position 1 gets routed there while the other tags mostly don't. I'm checking whether r̂ can be made orthogonal to all the attention-output directions too, and I'm counting the constraints, which come to more than the 256 dimensions available, so I'll have to approximate.

I'm now trying to pick a direction r̂ for the router column that sits outside the span of the token and position embeddings, so that most tags avoid it while T8 at position 1 doesn't. I'll also check how much the remaining projections of other tags' MoE inputs onto r̂ shift, and whether r̂ can be kept quiet in the attention key and value directions so the rest of the network barely changes.

I'm settling on the T8 route: with W1 and b1 zeroed and the output bias set to G, the E0 expert just adds a constant gate*G, so only T8 at position 1 gets that push. Its router logit is β(h1·r̂) − γ, and since h1 is fixed I can compute it exactly. The open question is how G should be chosen so the layer-1 keys at position 1 come out right.

I'm working out how to set G so that heads 0–2 at position 1 get the same key as T0's position-1 key, which means G·Wk1 for those heads has to cancel the difference that T8's residual introduces. For head 3, I'm aiming for a key that is scaled by λκ and offset by the existing pos-1 projection.

I'm checking whether G can be solved for so that head 3's key and value land where I want, but G could come out huge since Wk1 is ill-conditioned. That would make Φ large too, and I'd have to see whether the router still picks E0 over the other experts.

I'm weighing whether a minimal-norm G is good enough, since requiring heads 0–2 to match T0's keys exactly might push G to a huge norm. If the shift in their scores just repels attention from pos 1, that would be acceptable, so I'll check that against the exact-constraint approach.

I'm working out how to set G so heads 0–2 at position 1 match T0's key, and I'm leaning toward a compromise that only constrains those heads' key shift to zero and checks how large G gets. For the router, the open question is the head-3 score margin, which I'll measure empirically over sampled T8 inputs, since the L1 queries depend on the trunk and therefore on e.

Now I'm working out how the layer-1 MoE reads the letter and position. The router for that layer will point at the direction Φ̂, which should keep the other experts quiet. Since Φ adds a large constant to the residual, the separation should be easy. For the readout, I'm looking at the residual after the layer-1 attention, where heads 0–2 carry the copied state of x_j, and I'm considering the copy logits through the output projection with that constant shift.

I'm checking whether the letter can be read straight from the residual before the layer-1 MoE, by testing the argmax of the copy logits on the T0 case. As a fallback, I'm considering a readout that projects the value-transported token embedding for each letter through the heads that copy x_j, then compares those scores across letters.

I'm working out how the layer-1 MoE should read the letter and position, using a ReLU unit per (letter, position) pair. A linear threshold can stand in for the AND of "letter matches" and "position matches," so I'm checking whether the letter scores from the residual are clean enough for that.

I'm checking whether the letter can be read cleanly from the residual, and I'm thinking about using a calibrated affine readout plus a thresholded unit that fires only when the letter and position both match.

I'm setting up the output projection so the logits spike at the target letter: the unit weights get scaled through the pseudoinverse of W_out, which gives an exact one-hot readout over letters. I still need to decide what the output bias should cancel from the residual.

I'm checking the logit margins: the spike K has to beat the copy logits from h_mid1, and since those depend on the input, a large K should cover it. The unit activations need to be close to one for the correct pair and stay quiet for the rest. Next I'll test the ablations and build E0 and G, starting with choosing the L0 expert.

I'm settling on L0 expert E0 and the L1 expert E as the next things to fix, then running a joint ablation over 300 samples per tag to confirm the routing holds.



---

Full ablation of the L0 experts only costs small regressions, so I don't need to remove E0 entirely for the other tokens. I just want T8 position 1 to route to E0, by boosting E0's router logit only at that position, as long as the readout direction is something the other tokens don't use. Otherwise I could skip creating a new expert at L0 and look for an existing expert that T8 position 1 can route to, one the other tokens already use. I'm also considering modifying E0 directly.

I'm weighing whether the L0 route at position 1 can be changed without disturbing the other tokens. Any change to position 1's L0 value would also reach every T8 position that attends to it, so a private edit there doesn't work. Checking L1 alone at 300 samples is the next thing to try.

I'm working out how to steer the router so T8 position 1 picks E0: nudge E0's router weight along a direction where position 1's residual is large but other tokens' projections stay small. The margin needed is big, so I'd need the ratio of position-1 to other-token projections to be around twenty to one.

I'm trying to pin down a router direction that is large on T8 position 1 but near zero for the other tags at that position. If I constrain it to be orthogonal to the other tags' position-1 vectors, the T8 projection could still be big enough to flip routing.

I'm checking whether the router direction can be built so that the L0 projection is large for T8 position 1 but small for everything else, mostly by keeping the readout orthogonal to the other tags' position-1 vectors and the shared token and position rows. The attention-mediated contributions are harder to fully cancel, so I'm treating it as a matter of keeping those projections small rather than exactly zero, and I'm also considering whether the L0 MoE gate value could be used instead.

I'm considering whether the router logit for E0 could be pushed up just at T8 position 1 by choosing the residual itself, rather than editing the weights. The idea is to add a component to the embedding so that E0's score beats the other experts at that position, with the margin roughly matched to the router gaps.

I'm weighing whether a unit inside E0 could get a pathway that only fires for T8 position 1, by adding a component to one of its existing W1 rows along a direction that position 1 carries strongly and other tokens barely touch. That would avoid editing the router, but it still has to keep the expert's behavior intact for everyone else.

I'm planning to test a direction for the router that's orthogonal to the token and position rows, then measure how much it shifts the other positions' activations at the L0 MoE input. If the shift stays small, a modest router change might steer only position 1 toward E0.

I'm weighing whether to sidestep the L0 routing problem by working from the L1 router, which would mean accepting a slightly perturbed L0 trunk and measuring how cleanly the separation holds. Either way the direction choice comes from the weights and the verification comes from testing on samples. I'm also sketching a simpler plan that doesn't hijack any expert: build the residual as a token embedding plus a scaled direction chosen to be as orthogonal as possible to the used token and position rows and their L0 value images.

I'm now considering whether the L1 head 3 behavior could be hijacked directly from the residual at T8 position 1, by designing a readout that sits in a subspace with minimal L0 side effects. I'd still need to check how the L0 path at position 1 shifts the other positions.

I'm trying to find a vector G that makes the L1 head-3 query term large along a chosen direction while keeping its effect on the L0 key and value projections small. That's a constrained maximization: I'd write the ratio of the G-projection onto w to the norm of G times the stacked L0 matrices, and the optimum comes out as a closed form in the inverse of their Gram matrix.

I'm checking whether making the embedding very large would work, and it wouldn't: the L0 attention would spread that huge value into every position and wreck the trunk. Pushing the attention route through head 2 at output positions only is the next option I'm weighing.

I'm now checking whether the head 2 key at position 1 can be set so that output positions attend to it strongly while input positions don't, by finding a direction that separates their queries.

I'm checking whether the value contribution from position 1 can be shaped so that the L1 copy attention at output positions stays intact, since the flag would otherwise leak into their routing and queries.

I'm weighing whether the Φ flag can stay large enough for the L1 router without wrecking the L1 query at the output positions. The other tags' projection noise is maybe around two or three along a random direction, so I'd need the flag near twenty to be safe, which would shift those queries too much. A direction with small Wq1 effect might help, though I'm not sure the ratio holds for Wq alone.

I'm going to measure how much the other tags project onto random unit directions at the L1 MoE input on the output positions, to see how large the noise is.



---

I'm noticing some input directions have very low variance in the first MoE layer's residuals, which could make good flag directions, but finding them needs activation statistics like PCA. I'm checking whether PCA counts as regression on activations, since the rules list gradient descent, least squares, and search methods but not PCA explicitly.

I'm weighing whether PCA on activations counts as a legitimate design choice for picking an unused direction, though I'd rather derive it from the weights. The low-variance directions may be ones nothing writes into, so I'm checking a weight-based measure: stacking the write matrices (embeddings and attention/MoE output projections) and looking for directions with minimal norm under them.

I'm working out a weight-derived "unused" direction by summing the write matrices (token and position embeddings, attention and MoE output projections) and taking its smallest eigenvectors. The catch is that whatever writes the flag has to actually reach that direction, and the low-gain directions are exactly where the existing writers fall short, so I'm checking which components could still put a signal there: the embedding at position 1, or the expert outputs of the layer-1 MoE that I can rewrite.

I'm still considering whether the flag can be written into an unused direction at all, since the existing writers are weak there. Our own layer-0 expert could write anything, but it only fires after routing, which needs the flag first. I'll check the layer-0 MoE input covariance and whether the head output directions give a usable signal.

I'm considering a weight-based proxy for the variance of the other inputs, built from the token and position embeddings and the attention and MoE output projections. Fitting the direction to that covariance would amount to a least-squares style choice, so I'm weighing whether it is still a design decision. I'm also thinking about whether the flag can be written into such a direction at all, since the existing writers are weak there.

I'm considering whether the flag could instead ride on the token-3 pathway, since the model already routes tag-3 positions reliably to expert 3 at layer 1. A clone of that tag would carry a robust identity signal, and the open question is how to separate the new tag from it.

I'm weighing a different route: a clone of the tag-4 trunk fed letter inputs instead of digits. Letter and digit token embeddings differ sharply, so expert 7 at layer 1 could read the content difference as the identity signal. The open question is whether there is spare capacity in expert 7 to carry that extra signal.

I'm considering whether the router could detect T8 by combining two signals: the existing T4-flag that already routes reliably to expert 7, and a letter-content feature that digit-family tags never see. A linear threshold over both might separate T8 from everything else, since each feature alone is shared with other cases.

I'm considering a plan where the T8 trunk is a clone of the tag-4 trunk fed letters instead of digits, since the T4 path already copies each input position forward. Attention probably still copies the letter token embeddings into the output positions, even though the training data only had digits.

I'm checking whether the router column for the T4 trunk already fires on letter inputs, and whether a letter-versus-digit readout can be built from the token embeddings. I'm planning to combine those two readouts into one router score for a new expert, then measure both before designing that expert.

I'm running the T8 inputs with the tag-4 embedding to see how layer-1 routes them and what the logits look like, since the letter inputs may make expert 7 produce noise, which I can ignore once I reroute.



---

I'm checking whether the base-6 T3 clone's pre-MoE residual already carries part of x_j+3, since argmax over the logits only decodes x_j about 8% of the time. I'll look for a different linear readout to recover x_j and j inside E, because the T0 trunk's logits decode it almost perfectly.

I'm now looking at a different way to build the flag: the T0 and T8 tags differ only in the embedding, so the distinguishing signal has to come from the delta. I'm considering using the layer-0 attention heads, which output positions attend to the tag position erratically, and shifting the tag key so those heads attend strongly to it from output positions while leaving input positions mostly unchanged.

I'm working out how the flag Φ would be built from the value vector at the layer-0 head I'd hijack, and which direction for Φ keeps the disruption to L0's MoE and L1's queries small. The aim is to pick a direction whose signal against the router noise stays well clear of the noise floor.

I'm looking for a direction for the flag that keeps its effect on the layer-1 queries small, since a flag of the needed size (around 30) would shift those queries far too much and break the copy. I'm checking whether picking a direction where the layer-1 query weights have little gain would keep that disruption down.

I'm considering whether the flag could be amplified through the layer-0 MoE instead: a small flag at output positions might route to a layer-0 expert that writes a much larger signal in a direction the layer-1 query and key weights barely see, so the flag can stay strong without disturbing the copy.

I'm weighing whether an L0 expert could amplify a small flag: the flag would steer the router at output positions toward an expert that writes a large signal in a direction the layer-1 query weights barely see. I'd need to check that the expert can be ablated without hurting the other tokens.

I'm checking whether the hijacked head's attention can be pinned to exactly 1 at output positions, so that E0 can cancel the flag Φ with a constant bias and keep it out of the layer-1 queries.

I'm considering whether E0 could replace the normal layer-0 MoE output at the T8 output positions with a cancellation of the flag plus a large signal in a direction the layer-1 query weights barely see. That would mean testing whether zeroing the L0 MoE output at positions 10 to 17 for T0 still allows the copy to work.

Now I'm asking whether the L1 expert is even needed, since the layer-0 expert at the output positions already carries the flag and could be the only place the answer comes from.

I'm considering whether the layer-1 router could read the flag directly if it sat in a low-noise direction, but the amplifier route through the layer-0 expert looks easier: a large signal in a direction the layer-1 query weights barely see, kept clear of the router noise.

I'm going to compute the singular values of the concatenated query and key weights for layer 1, and of the query weights alone, to see how much a shift along a given direction would disturb the layer-1 attention scores. If the smallest singular value is around 0.3, a flag of magnitude 100 would still shift the queries by roughly 30, which is too much.



---

I'm checking whether the output positions' keys matter much here: L1_Wq alone has small directions, and adding Ψ at positions 10 through 17 shifts their keys by Ψ Wk1. Because each output query also attends over earlier output positions that carry Ψ, a large Ψ Wk1 could pull attention away from the input tokens.

I'm thinking about whether the flag could go in a direction where the first layer's query weights are small, so it doesn't sway attention much. Since the flag would also shift the keys for output positions, I'm planning to look at the bottom few singular directions of that query matrix and check how strongly the matching key weights respond in those directions.



---

I'm checking how a uniform key shift at the output positions would affect attention: if the query's dot product with the key change is large and positive, attention would move to the outputs. I'm considering whether the shift can be made orthogonal or negative so attention stays on the inputs.

I'm weighing whether to restrict the shift to the low-gain query subspace and pick the direction that minimizes the key change, estimating the minimum Wk1 gain there at roughly 0.3. I'm also considering a negative key shift for outputs, which only works if the query's dot product with the mean output direction is positive for every query. Then I'm stepping back to ask whether the flag could reach the L1 MoE input through the attention output, either by hijacking an L1 head on position 1 or through input positions that already carry flags from L0.

I'm seeing that a flag placed at the input positions after L0 would be nearly free: shifting their keys uniformly leaves the softmax among inputs unchanged, and the value contribution carries over to the outputs through the copy heads attending to positions 1+j. The L1 effects on input positions don't matter since their outputs only feed irrelevant logits.

I'm working out how to place the flag at the input positions for T8 only. Heads 0 and 3 already give near-full attention to the tag at most inputs, but position 8 is the exception, so I'm considering whether another head can cover that position.

I'm working out how to make the flag differ by head, so each head's value contribution at its covered positions adds up to the same downstream push toward the router.

I'm thinking about the flag differently now: choose a direction n first, then pick a shift Δ so that each head's value contribution lines up with n. That gives a few linear constraints on Δ and keeps its norm small. The catch is that hijacking heads 0 and 3 at the input positions alters the T8 L0 trunk, and an earlier test with those heads showed only 0.26 copy accuracy for T0, though the value in this case also carries the flag.

I'm noting that the forced hijack of heads 0 and 3 would disrupt the copy, since they already attend strongly to the tag at most input positions on their own. Rather than forcing attention, I'm looking at the natural per-position attention weights for heads 0, 3, and 2 to see where the flag would already land.

I'm checking the attention weights for heads 0, 3, 2, and 1 at each input position, and position 8 stands out as weakly covered in every head. Since the flag only reaches the outputs through the copy heads at the matching input position, that weak spot would leave the flag thin there, unless a small key shift could lift attention at those positions without disturbing the values elsewhere.

I'm thinking about how to estimate the flag's magnitude: if the shift Δ is around 5, the flag at the router input could reach roughly 5 to 10. I'm also wondering whether the flag shifting the input-position keys alters the L0 MoE routing for position 8 in a way that matters.

I'm weighing whether the flag can go into the input positions after L0 and still be cheap, since a uniform key shift there leaves the softmax among inputs intact. The worry is that changing the L0 MoE input at those positions would alter the routing and break the copy, and that zeroing L0 MoE there already hurt it badly. I'm also wondering if an expert at L1 could work without leaning on the fine-grained input copy from the trunk, and I note the budget would still allow 256 units if one turns out to be ablatable.

I'm switching to a different idea for the flag: whether the tag can be told apart by the kind of input it copies. T8's inputs are letters, while some other tags use digits, so a flag tied to "digit tag" plus "letters present" would be specific to T8. I'm thinking about whether the L1 router could read that combination linearly.

I'm considering whether the letter-versus-digit split could give the router a clean signal, since a digit-tag trunk would only see letters at T8. The open question is whether the copy heads still pull each input letter's identity into the output position, so I'm checking that the L1 attention lands on 1+j and that letter embeddings can be read out linearly through the value and output matrices.

I'm going to check whether the digit-versus-letter split can serve as the flag, with the router's existing column for the digit-tag family plus a transferred embedding-difference term that fires only for letters. For a T4-style trunk fed letters, that should push the score past the column-7 baseline, so I'm looking at whether the weights support it without fitting anything.

I'm checking whether the digit-versus-letter split can act as the flag, using the router's existing column for the digit-tag family plus a letter term. For T4, T5, and T7 clones I want to measure the route distribution and how well the copied letters can be read out at L1.

I'm thinking about whether a digit-tag trunk can still copy letters well enough, so I'm going to check the L1 attention pattern of the T4 clone on letter inputs before going further.



---

I'm noting that digit-tag clones don't copy letters well, so the T0-clone is the better choice for decodability. Next I'm considering blending the token embedding with a small offset, then measuring how the T8 hidden state shifts relative to the T0-clone baseline.

I'm testing whether a direction that maximizes the flag transfer will separate T8 from the other conditions. The earlier random-direction attempt was poor, and the T8 values sit well below the others' maximum, so the separation is going the wrong way despite my expected sign.

I'm now thinking through a plan around the L0 MoE at the output positions: the idea is that a hijacked head there supplies a moderate signal Φ, which the L0 router uses to send the tokens to a specific expert that can be turned down. That expert would cancel Φ and add a large Ψ along a direction the L1 query weights barely read, so the L1 router picks up Ψ and routes to the answer expert. Before trusting this I want to check three things: whether T0-copy still works with the L0 MoE zeroed at positions 10 to 17, whether Ψ disturbs the L1 keys at those positions, and whether the L0 router noise is small enough that a Φ of about 15 is clearly readable.

I'm designing the hijacked key so it lines up with the output-position queries but stays near zero for the input-position queries, so the tag attention doesn't shift where it shouldn't. Then I'll set the final key as the original tag key plus a scaled copy of that new direction and check how the input-side routing changes.

I'm working out how to keep the tag key from disturbing the input positions: if the hijacked direction is orthogonal to the letter token parts, the remaining dot products depend only on position, so I can shape it to fire on output queries and stay quiet on input ones.

Now I'm working out how to zero out the input-side constraints: the letter token parts, the SEP token, and the input positions all get κ dotted to zero, while the output positions get it set to one. With 43 constraints in a 64-dim key space, the minimal-norm solution should exist, which would leave the input attention exactly unchanged and push output attention toward the tag.

I'm working out the constraint count for the change in the token embedding: the key-side requirements for the hijacked head and the other heads would be over-determined, so I'm relaxing them to keep the other heads' keys fixed. That leaves the values of the other heads shifting at input positions, which I still need to account for.

I'm considering whether to relax the other heads' key constraints and accept that their values shift at input positions. The hijacked head's value change would reach the inputs too, weighted by the attention they already pay the tag, so I'm looking for the head that gives the tag the least attention at input positions.

I'm weighing whether to drop the hijacked head's value change altogether and get the flag signal another way, since every head I could hijack still sends some of that change to the input positions.

I'm looking at whether the tag's value vector is distinctive at output positions, since the flag would come through as the difference between the tag and other values. The value change would also leak into input positions, so I want a head where the inputs attend the tag least, and I'm going to compute each head's maximum tag attention at inputs across the T0 samples to pick one.

I'm checking whether zeroing the input-side tag attention in heads 1 and 2 hurts T0 copy accuracy, while forcing the output positions onto the tag.



---

I'm zeroing out the layer-0 MoE output for T0, which leaves the copy at 100%. Removing the tag attention at the inputs hurts accuracy, so I'm keeping input attention as is and putting the change into the outputs instead. I'm wondering whether the value change can be made zero while still leaving a flag, since then output positions in that head would still attend to it.

I'm checking whether a value change that leaves the flag at the outputs would also leak into the inputs, and whether the router could tell the flagged head output apart from a mix of the others.

I'm checking whether a head that is fully redirected to the tag would give output positions a constant, unmistakable contribution at the router, since that constant would sit outside the span of the other heads' mixed contributions. I'm also considering how much of the other heads' output lies in a fixed subspace, which would determine whether a readout direction can avoid it.

I'm checking whether the router can separate a hijacked head's constant output from the mixed outputs of the other heads, by choosing a readout direction that is orthogonal to the other heads' subspace and keeps the remaining 64 dimensions usable.

I'm checking whether the value change for the hijacked head can be made large enough to stand out at the router, using a readout direction that is orthogonal to the other heads' output subspace. The open question is whether the same change, applied at the inputs, would disturb the layer-0 MoE router there.

I'm considering whether the router can tell apart the output positions by their position index: if the positional term in the router is large for positions 10 and up and small below, then inputs scaled by attention weights below one would not trip the expert, while outputs would.

I'm working out the constants for the router threshold: the positional term P has to be set so that the hijacked head's output at outputs clears the threshold while the same term keeps inputs below it. Taking P equal to half of n·Φ seems to satisfy both conditions. Next I'm checking the expert at output position T8, where the output has to cancel the hijacked contribution and add a separate term.

I'm checking that the other heads' outputs can't disturb the router: if the direction n is orthogonal to their subspace, the only remaining contributions are the token and position terms, which are bounded. That would make the flagged contribution small enough to leave inputs alone.

I'm checking how big the others' head-h contributions can get along n, since convex attention weights mean the largest source value bounds the whole sum. If that maximum stays well below n·Φ, the flag stands out cleanly at the router.

I'm making the head's output direction large and placed outside the span of the other heads' contributions, so that the router can pick it out. The other heads' values along that direction stay bounded by their convex mixtures, so a big enough constant should clear them.

I'm weighing whether a large output direction would still harm the inputs, since input positions carry the same tag attention. Removing the head's input attention is what hurt accuracy, so I'm wondering if some other head would be less costly to redirect at the inputs.



---

I'm considering whether the harm at the inputs can be avoided altogether, since the L0 heads there attend to the tag. My idea is to change only the tag key for outputs and leave the input queries untouched, though the value change would still reach both, so I'm weighing how to split that.

I'm weighing a few other ways to avoid the input-side harm, such as the shared BOS position or a different tag edit, but the tag is the only difference between the sequences. Accepting the perturbation at inputs and cancelling it there doesn't work, since inputs route to their normal experts. I'm now checking whether a small perturbation could be chosen to sit in a direction the input-side computations mostly ignore, and I'm starting to estimate how large it would need to be relative to the noise.

I'm now writing out the general form of the L0 router readout at each output position, with the hijacked head's contribution separated from the bounded contributions of the other heads and sources. The plan is to bound the non-hijacked terms over every possible source token and position, then compare that bound against the size of the hijack term.

I'm checking whether a direction for n can keep the positional term separating the output positions from the input positions. Requiring n to be orthogonal to the other heads' outputs, the token rows, and the position rows totals about 256 constraints, which is more than the 64 dimensions left over, so this simple split won't work.

I'm relaxing the requirement: n stays exactly orthogonal to the other heads' outputs (192 constraints), and the remaining 64 dimensions go toward separating output positions from input positions through the position term, with token contributions kept small rather than zero.

I'm going to measure the input-side harm directly rather than keep reasoning about it: add a small direction to head 2's value at the tag position for T8 inputs, with norms of 2, 5 and 10, and check whether copy decoding stays correct.

I'm going to run the check on a T0 copy rather than reason further: add a 64-dimensional vector of norm s to head 2's value at position 1, then see how copy accuracy changes as s grows.



---

Picking head 1 or 2 for the Φ-norm-10 perturbation seems fine, since it barely hurts, and the outputs get canceled by E0 anyway. I'm working out a tag embedding built from tok_emb[3] plus a small offset Δ, chosen so its key projection lines up with a direction orthogonal to the input queries.

I'm weighing whether to drop the constraint that keeps the other heads' keys unchanged, since fixing Δ to satisfy every key and value condition at once is overdetermined. Leaving the value change free would make Φ uncontrollable, so I'm looking at relaxing the other heads' constraints instead.

I'm counting constraints now: the head-h key condition, the single value-norm constraint, and the 192 conditions keeping the other heads' keys fixed add up to 257, one more than the 256 degrees of freedom in Δ. Relaxing the key condition to the 43 query positions that actually matter brings the total to 236, which fits.

Now I'm checking how the E0 router column affects the other tags at every position: I'd need its logit to stay below the others everywhere except for T8 outputs, where it has to clearly win.

I'm settling on a choice for the router: the column for E0 should be built from a vector n that is orthogonal to the other heads' output rows, so their contributions drop out. That leaves head h's output, the T8 output contribution through Φ, and the position terms to decide how E0 separates the tags.

I'm checking whether the head-1 attention at early positions is high enough that F would leak into the input threshold, which means the router needs a positional gap between positions under 10 and positions 10 and up.

I'm adding the positional constraints to the router vector n, but that makes 64 constraints in a 64-dimensional space, so n would be fully determined or infeasible. I'm considering dropping the token-level conditions and only bounding them, or instead picking the hijacked head by checking how much it attends to the tag at input positions.

I'm checking whether head 2's input attention to the tag can be pushed down to near zero, since removing it barely hurt accuracy for that head, and then forcing its output attention up.

I'm checking whether a positional term in the router could separate the outputs from the inputs, since forcing head 2's attention may be the cleaner route if positions alone can't keep T8's input attention from leaking into E0.

I'm choosing the direction n in the complement of the other heads' rows and projecting it into a 64-dimensional basis, so I can tune its positional contrast directly. The plan is to shape n so positions 10 and up separate cleanly from the earlier ones, then set the scale of Φ to match.

I'm going to simplify by skipping the per-head key constraints and instead looking at whether the L1-level version of the same exact-orthogonality trick avoids the router problem altogether.

I'm thinking about how the layer-1 MoE input picks up the head-hijacking signal at the output positions, and whether the L0 router is the cleanest place to enumerate that. The extra flag written by the E0 amplifier may also shift the layer-1 query and key scores at output positions, so I'm checking that its gain stays small there.

I'm working out how big the extra flag has to be so it beats the noise at the L1 router without pushing the key scores at output positions too far. The low-gain query direction helps, but the key side still shifts by about 25, so I need to account for that spread across the four heads.

I'm checking whether directions with low activation variance can be picked out from the weights alone, so the L1 router can separate T8 without disturbing the attention scores at the output positions.

I'm going to look at how the weights write into the residual stream, using the singular values of the stacked write matrix to find directions that nothing writes to. If such near-zero directions exist, a router readout along them would stay quiet for every other token and position.

I'm checking whether some residual directions are left unused, so that a direction n has near-zero write gain and near-zero read gain in the L1 attention weights. If such a direction exists, the E0 flag could sit there without disturbing the attention scores at output positions.

I'm checking whether directions with near-zero read and write gains exist in the weights, so I can see if a weight-based identification of an unused residual direction is plausible.



---

I'm going back over the whole approach, wondering whether the intended answer is simpler. The idea is that only the relevant expert and router entries should be involved, and I'm questioning whether the tag embeddings are trained or just left at random initialization.

I'm checking whether the router columns line up with the tag embeddings, since T3 already routes cleanly to expert 3 and T4 to expert 7. That suggests I could build the T8 embedding inside the same tag subspace the model already reads, perhaps as a blend of two existing tag vectors. Before settling on that, I want to look at the per-tag mean activations at the L1 MoE input.

I'm now weighing a different route: a gate inside the expert that keeps its output near zero for every tag except T8, so other tags see no contribution from it at the L1 output positions. The open question is whether zeroing the L1 MoE for the other tags would leave accuracy intact, which I'd expect to hold for copy-style tasks.

I'm checking whether zeroing the L1 MoE output at output positions for each tag would leave accuracy intact, since T3 still relies on expert 3 and might break.



---

The copy-family tags don't seem to need the L1 MoE at all, since the 0.99 score on tag 2 suggests they're handled elsewhere. That leaves expert E: if only copy-family tags and T8 route through it, and its output is effectively zero for copy-family via flag gating, the impact is contained, though the router's other tags (T3, T4, T5, T7) may still be picking E, and changing E's router column would shift that. Inside E, I still need to work out how the units are gated, which seems to depend on whether the "T8 flag" is set.

I'm weighing whether a flag can separate T8 from the copy-family tags inside expert E, since any misrouted copy-family token would add a spike and cause an error. I'm also considering whether the hijacked L1 head 3 could serve as that flag, but at position 1 the residuals are fixed while the other positions are messy, so routing T8's position-1 state to an L0 expert might be the cleaner option.

I'm checking whether the attention outputs can be kept out of a gating direction at L0, since T8's position-1 state carries its own token embedding difference and every other position only sees that through attention values. Any direction orthogonal to all the attention output rows would have to be orthogonal to the whole residual space, which can't work, so the separation would have to rely on bounding the other terms instead.

I'm settling on a unit direction n and setting Δ so that its projection onto n is large, while keeping Δ orthogonal to the value-side products for each head so the token itself doesn't leak through attention. That way the direct position-1 signal dominates the bounded contributions from everywhere else.

The attention-based route at pos 1 looks more promising: queries are only computed at pos 1 for that position, so a Δ that shifts the query side can change the BOS-versus-self weighting without touching what other positions see through keys and values.

I'm checking whether the generalized ratio of how much Δ moves the query side versus the key and value side gives a usable separation. If Δ can shift the BOS-versus-self attention weighting at position 1 strongly, the resulting change is bounded and may be detectable, though I'd need to verify that empirically.

I'm sketching a three-step pipeline: shift the position-1 embedding with a small Δ so an L0 head attends to the tag, route that position to an ablatable L0 expert through a carefully chosen router column, and then decide what that expert should write so the L1 router can detect T8 reliably.

I'm checking whether a perturbation to the position-1 embedding could shift the L1 queries enough to break copy attention, and whether the size of that shift stays manageable at a scale of about 50.

Checking whether the query-side perturbation stays small enough: shifting along the least-gain singular direction of the L1 query weights keeps the score changes negligible, but the matching key shifts at output positions could still pull attention around depending on the query signs.

Checking whether the L0 attention patterns at the output positions already pick up input positions, since that would let a router-side expert compute the whole thing without depending on what L1 can read.

I'm considering whether a spike written by an L0 expert could just decide the answer outright, since L1 would matter less if the logit contribution is large enough. The worry is that the spike shifts L1's queries and disturbs its attention, but if the output is dominated by the spike, that disturbance may not matter.

I'm thinking about how to keep the L1 experts from reacting to a huge spike in the residual. The idea is to pick a spike direction that the L1 router and experts barely read, but that still pushes the output logits strongly, so I'd find the minimal L1-read solution that gives the target letter logits.

I'm now looking at whether the L1 MoE can be made to route those spike positions to an ablatable expert, since the spike should be large enough for the router to read easily. The concern is that the spike would also inflate the attention values and expert hidden activations at later output positions.

Checking whether the L0 attention heads at the output positions already pull in the input tokens, since that would let an L0 expert compute the answer without relying on what L1 can read.



---

I'm checking whether layer 0 heads 1 and 2 already copy each token's position-matched input, since their attention scores depend only on token identity and position, and the minimum weights around 0.36 suggest competition from other keys.

I'm settling on a consolidated plan: the layer 0 expert at the output positions will compute the answer from the residual and write the spike. Routing that expert needs a flag at the output positions, which I'd get by hijacking head 3, though that is only needed for routing and not for copying T0 anymore. I also need to check whether the noise from the layer 1 trunk on the input positions stays small enough that the spike survives it.

I'm settling on routing the spike through the layer 0 expert at output positions, and I still need to check whether layer 1's contribution from output-position sources could rival the spike in the logits.

I'm looking at how to pick the spike direction for each token so that the layer 1 attention reads from output positions don't add noise that rivals it in the logits. The idea is to choose the spike within a subspace where the layer 1 query and key weights are small, so its effect on attention stays predictable.

I'm weighing whether the L1 interference can be kept below the spike by choosing the spike direction carefully: comparing how much the spike reaches the logits against how much it gets read through the layer 1 query, key, and value weights. One option is to compute generalized singular values to see whether that ratio can be pushed up to around 5 to 10, and another is to accept some interference and just make sure the spike still beats the natural logits.

I'm checking the final logit scale and the margins at the output positions, to see whether a moderate spike size would already dominate the natural logits and keep L1's reaction small.



---

I'm weighing whether the L1 interference stays bounded, since a large logit spike would push a residual change of about 40 through layer 1 reads with roughly unit gain. The question is whether the value mixing from attention could match the spike's own magnitude, and I haven't settled that.

I'm checking whether moving the flag into the input positions helps. If L1 attention carries it from the inputs, a uniform key shift across those positions shouldn't change their relative weighting, though it could still shift attention relative to the BOS and output positions.

I'm considering whether E0 at the input positions could write a clean encoding of each input token and its index, so the L1 copy heads carry it to the output positions where the final computation reads it. The catch is that zeroing the L0 MoE at inputs would break the trunk that the copy attention relies on for positional matching, so I'm checking whether that dependency can be avoided.

I'm working out whether E0 at the input positions can write a positional key that the L1 copy heads match on, since that would replace the positional signal the zeroed L0 MoE was supplying. The idea is to have E0 encode each input's index so its key lines up with the queries at the matching output positions.

I'm mapping out how E0 at the input positions would write a key for each L1 head, so that each output position attends to its matching input, plus a value code that E can decode after transport. The flag would also need to route E at L1, and all of it has to dominate whatever the normal L0 state put there.

I'm sketching how the input-position units would fire on each (letter, position) pair, writing a key and value code for each L1 head plus a routing flag, with the routing still depending on the L0 attention mix at those positions.

I'm considering whether to hijack L0 head 2 at the output positions as well as the inputs, since that would change the L1 queries there. Either I keep its effect confined to the inputs with a decomposition that zeroes the output-side shift, or I accept a constant shift at outputs and design the keys around measured query means.

I'm looking at whether L0 heads 1 and 2 at the output positions can carry x_j more cleanly, since they already attend to the matching input with weights around 0.95 on average. The L0 MoE input at each output position already holds the value of x_j through those heads, along with the positional embedding for that output slot.

I'm considering whether E0 at the output positions could write an answer code and a routing flag directly, since L0 heads 1 and 2 already deliver x_j and the position index there. The open question is whether a modest-norm code plus flag, with whatever interference the L1 attention adds, can still let the L1 MoE produce a strong enough logit without that interference dominating.

I'm considering whether to make the L1 attention at the output positions predictable instead, by having every L1 head attend to BOS or the tag position so its output is a constant. That would require routing the position-1 state at L0 through E0, which I haven't worked out yet.

I'm considering having E0 at the output positions write a query direction, and E0 at position 1 write a key direction, so that every L1 head scores position 1 very highly. That would make the L1 attention output a fixed constant, and E could then read the answer code from a residual that's no longer disturbed by input-dependent mixing.

I'm checking whether, if L1 attention at the output positions is made constant by pointing every head at position 1, the spike can be written directly by E0 at the outputs. Then E's router just needs a flag strong enough to outweigh the other columns' response to that spike.

I'm checking whether E0 at the output positions can write a query direction that makes every L1 head score position 1 highly, with E0 at position 1 writing a matching key. If the scores are dominated by that pairing, the L1 attention output becomes a fixed constant. The open question is which of the two vectors to pick first, since fixing one forces the other's norm.

I'm working out how to make every L1 head attend to position 1 at the output positions: the plan is to pick a pair of vectors, one written into the output-side query and one into the position-1 key, that scores highest across all four heads. I'll check the per-head scores after choosing the pair, since the shared direction might not favor every head equally.

I'm checking whether the pos-1 key's cross terms stay small enough, which depends on how large the scale β can be before it starts to dominate the other contributions to the scores.

I'm settling on the pos-1 route: the L0 MoE at position 1 for the output side would need its own input-dependent signal, so I'm checking whether a flag at position 1 can carry the large key the L1 heads need. Then the residual entering L1 at the output positions is the combined state, which I still have to verify.

I'm checking whether the attention output at the output positions can be made constant by pointing every L1 head at position 1. The value from that position would be fixed, so it could be cancelled by the L1 expert's bias. I'm also checking whether I can choose the key at position 1 so its value projection is near zero, though that leaves only four constraints to satisfy.

I'm settling on letting E's bias cancel the constant parts, so the logits are left with just the spike plus bounded junk from the L0 attention.

I'm planning for the output-position attention to be routed to the expert with a negative bias, and I'm budgeting the layer-0 expert units: about 208 for the layer-and-position pairs, plus one for the position-1 key and one for the output gate. The step I haven't worked out yet is how E0 at the output positions reads x_j through the copy heads.

I'm checking why the L0 heads 1 and 2 only reach about 0.36 to 1 attention on the matching input. For the T8 case the score depends only on tokens and positions, so I'm enumerating what the output position 9+j sees across the input and earlier outputs to see whether the competing weights can be pushed down.

I'm considering whether the hijacked head could help, but it attends to the tag, so it doesn't. Instead I'll check whether the x_j information reaching the L0 MoE input at output 9+j is cleanly decodable, by measuring the per-letter readout scores and their margins in the T8 context.



---

The decodability is only 0.968 per position even with argmax, so across 8 positions that's about 77% all-correct, which isn't robust enough. I'm wondering whether combining heads 0, 1, and 2 would help, though the attention mass still leaks. L0 attention is enumerable and I can't change it without touching shared weights, apart from the tag key and value. The L1 attention-based copying after L0 looks nearly perfect, though, with copy-decodability around 0.99875 from the logits at h_mid1 for T0.

I'm thinking the flag could ride on the L1 copy heads if it's carried in at the input positions. The open question is how to get it into the inputs after L0 without disturbing the trunk: replacing the L0 MoE at inputs breaks things, and copying the routed expert isn't possible since the routing varies by position. Maybe a small-magnitude signal from L0 attention, amplified later, could work.

I'm considering whether the router could be steered by the flag, perhaps through a nonlinear gate inside the expert so that it outputs near zero for inputs it shouldn't handle. The trouble is that digit-family and T3 tokens also route to that expert and need its real output, so the router column would have to exclude them while keeping the copy-family tags that don't depend on the MoE at all.

I'm checking whether the flag could be carried into the router: if the router column for this expert is set from the flag readout, with a negative bias, then the experts that T3, T4, T5, and T7 rely on must stay below that threshold so they aren't pulled away.

I'm planning to measure how strong the flag can be at the L1 MoE input when it's injected through input-position value perturbations on heads 0 and 3, using a minimum-norm perturbation aimed at a shared direction.

I'm going to rebuild the flag gain from the singular directions of Wv·Wo·M1 for heads 0 and 3. Then I want to see which input positions actually attend to the tag on heads 0 and 3 for T8, positions 2 through 9, since that's what decides how the perturbation propagates.

Checking which input positions attend to the tag on heads 0 and 3 matters here, since position 8 doesn't attend it much in L0 even though its output copies into position 16. I'm considering whether forcing head 2 at the inputs as a hijack could work, at a cost of about 0.99 trunk quality.

I'm checking whether a perturbation at the input positions can carry the flag through L0 without disturbing routing: if the flag direction is kept orthogonal to the L0 router columns (twelve constraints), the MoE at inputs should be left mostly alone, and the change in L1 keys would be a uniform shift I can live with.

I'm setting up the head-2 hijack at the input positions, solving for a perturbation that pins the tag attention and leaves the letter and separator queries unchanged, which gives 43 constraints in all.

I'm going to keep the tag-query constraints exact by zeroing the token parts and setting only the position parts, which leaves about 235 constraints against 256 dimensions, so roughly 21 directions are free for designing the value perturbation. I'm also weighing whether relaxing the other-head key constraints is worth it, since requiring all 192 to hold looks too restrictive.

I'm checking whether the other heads' keys need to stay fixed, since they only matter for attention to position 1 from positions 2 through 17. If that change is small, I can relax those constraints, so I'll compute the norm of the perturbation needed to push the attention score up by about 15.



---

The norms are far too large for any of this to work, since the change would wreck the values. The constraints are also too tight as they stand, so I'll loosen them by dropping keep_other_keys and see what happens.



---

The approach is still too costly: the exact orthogonality against the 26 letter-query components is heavy, and a λ of 120, a score boost of 15, is too aggressive. Rather than keep tuning that, I'm looking for a simpler signal, maybe the tokens already generated in the output. For the later positions that input is the previous output token, though for this task that doesn't pin down a flag either.

Now I'm working out a way to add a direction that only the T8 token carries, by putting a rank-1 term into the layer-0 value matrix and choosing the direction to be orthogonal to every other token and position embedding.

I'm now considering an edit to the layer-0 value and key matrices: a rank-1 term along a direction orthogonal to every other token and position embedding, so that only the T8 tag's residual picks it up. The idea is that this would leave the other tags' outputs exactly unchanged, though the existing reads of that direction would still need cancelling.

I'm noting that the trick only stays exact at the layer-0 input, since later attention and MoE outputs can carry components along that direction and leak into other tags' residuals.

I'm considering whether the layer-0 query, key, and value matrices can carry a per-token signal for T8 without touching any other tag, since the embedding direction can be made orthogonal to everything else. The catch is that the residual at T8's position also flows into the layer-0 MoE and later layers, so the side effects there still need checking.

Since the input-layer residual is fully known, a key and value can be set for the T8 tag in layer 0 without affecting the other tags. Whether a large key norm can still win attention over its competitors is the open question, given the queries' alignment.

I'm checking whether hijacking the head everywhere would break the trunk, since a large value would then show up at every position from 2 onward and feed into layer-0 MoE and layer-1 reads.

I'm checking whether the same trick can carry over to the layer-0 MoE input: the other tags' attention outputs only span a limited set of directions, so a T8-only direction exists only if the hijacked head's output can be placed outside that span.

I'm checking whether the layer-0 router can single out the T8 position: other positions' head outputs lie in a finite convex hull, while T8's hijacked head output can be placed far outside it, so a large enough projection gives an exact margin for detection.

I'm checking whether the layer-0 router can be made to single out T8 by its large hijacked head output, since the other positions' outputs stay inside a bounded set. Replacing E0's router column would redirect every other position's routing too, which is a problem I still need to work around.

I'm checking whether ablating E0 at layer 0 is cleaner than keeping its original router column and adding a bounded term, since the bounded version would only approximately preserve the other tags. I'll need to verify the ablation on a larger sample, and I still have to work out what E0 should output at the hijacked T8 positions.

I'm checking whether the hijacked head can attend to the tag only at output positions without disturbing the input positions, which need their normal attention for the copy behavior. That means finding a key direction where the output queries score high and the input queries stay near their original scores, and I'm weighing whether removing the tag's attention at inputs would damage the trunk.

I'm considering setting the T8 key as the original key plus a scaled direction that is orthogonal to the query components at the inputs, so the input positions keep their attention while the output positions pick up the tag.

I'm checking whether two heads could work together here, with one head carrying the tag's key at outputs and a second head contributing a value that marks T8, since a single head can't supply both a clean attention pattern and a distinct value without disturbing the inputs.

I'm weighing whether to leave the value unchanged and accept a small hit to T8 accuracy, since the hijacked head would then only affect the output positions. Pushing the input queries to zero attention on the tag in that head would cost about one percent, which I'm not sure is acceptable given the goal of near-perfect T8 accuracy.

I'm going with head 2 for this, and the idea is to push its key toward the output positions (raising the tag's attention there) while pushing it down at the input positions. The flag would then sit only in the output positions' head output. The open worry is that a large flag could still leak into the input positions and route them to E0 at layer 0, so I need to check that.

I'm working out how the layer-1 copy attention would hold up once E0's output is added at the output positions. E0 could cancel the flag Φ there exactly, though the hijacked head's lost copy behavior at those positions would still need checking.

I'm settling on the idea that E0 at layer 0 would have to cancel the flag at the output positions, while separately writing a different flag for layer 1 to detect T8. That second flag risks disturbing the layer-1 copy attention, so I'm checking how it would interact with the attention there.

I'm considering whether the layer-1 router can be isolated the same way, but the residuals at layer-1 input are not fully known for the other positions. A flag written at layer 0 for T8 might then disturb the layer-1 copy attention, so the computation may need to finish at layer 0 instead.

I'm considering whether the layer-1 router could be isolated by adding a rank-1 term to the L1 key weights, keyed to a direction that only the T8 position-1 state carries strongly. Other positions' components along that direction are bounded, so a large enough key at T8 could make the hijacked head attend position 1 cleanly, though I still need to see how E0 at position 1 would set that component.

I'm trying to cancel the extra component μb at layer 0 for position 1, so its attention is unaffected. The catch is that other positions' layer-0 MoE inputs carry some b̂ component from their attention outputs, so editing the router and expert weights along that direction would also change how they route.

I'm checking whether a large bias along a direction that only position 1 at T8 carries could make an L1 head attend to position 1 cleanly. The other positions' components along that direction are bounded, so a small key-weight change scaled by the large T8 value should keep their routing intact. I still need to see what that component looks like after the layer-0 MoE at position 1.

I'm trying to make the layer-1 head attend to position 1 for T8 by adding a large rank-1 key term along a direction only that position carries. The catch is that the layer-0 MoE at position 1 would read that same component, and I can't cleanly cancel it through the expert weights.

I'm checking whether the layer-1 router could separate the tag position by the same method, adding a large component along a direction only the tag's position-1 state carries. The layer-0 expert at that position would then be routed cleanly, since the residual component dominates the router score for that one position.

I'm now trying to make the layer-1 head attend to position 1 for T8 by giving it a huge key component along a direction only that state carries. Its value would then add a large constant flag at the output positions, and I can shape that by having E0 write a compensating vector at position 1.

I'm going to make the L1 key component come from E0's output at position 1 instead of from e, so the routing signal no longer depends on the layer-0 input. For the routing itself I'd use a small direction added to the embedding with the matching L0 attention rows cancelled, so T8's layer-0 attention matches the clean clone.

I'm checking whether E0 at the tag's position 1 can be routed cleanly: a small direction added to the embedding, with the matching layer-0 attention rows cancelled, should separate that position from the rest. Since its input is deterministic, I can set E0's output to a fixed vector G with the gate close to one.

I'm working out how large the key term has to be: with κ1 scaled small and M large, the T8 position's attention score stays well above the others', and the bounded perturbation on the other positions keeps their routing intact.

I'm still checking whether a huge constant value at position 1 would leak into the other heads at the output positions through their small attention weights to that position. The concern is that a large key written there would raise every head's score toward it, not just the targeted one.

I'm considering making the pos-1 state encode the desired key for every head at once, by solving for it with a pseudo-inverse of the layer-1 key weights. The hijacked head would get a large key in its target direction, while the other heads would be pushed in directions that keep them away from position 1.

I'm working out the size of G, which could get very large if the desired keys need components along weak directions of the layer-1 key weights. The hijacked head's value then carries a huge constant into the output positions, which I can cancel with E, while the other heads' values matter only where they attend to position 1.

Now I'm settling on a router for the layer-1 MoE: a column tied to the hijacked direction with a large scale, offset by a threshold so that only the tag position's state wins the routing score.

I'm settling the layer-1 side: once the huge Ψ sits in the residual, I can subtract its contribution from each hidden unit's bias so it doesn't leak into the MoE. The hijacked head 3 then drops its copy contribution, while heads 0–2 still copy. The remaining worry is float32 precision, since Ψ is around 1000 while the other residual values are near 40.

I'm checking whether the forward pass handles very large attention scores stably, since unshifted softmax on scores in the thousands could overflow. I also need to confirm that the hijacked head's queries still favor the boosted key for every output position.

I'm checking that the hijacked head still wins attention at every output position: with a large boost K along the chosen direction, the score should beat the competitors as long as the queries stay mostly aligned with it. The next step is to either keep the other heads' pos-1 keys at their original values or push them away along their mean queries.

Working out how to solve for the pos-1 state so the hijacked head gets its large key while heads 0–2 keep their original keys, and checking whether the inverse of the layer-1 key weights would make G blow up along weak singular directions.

I'm worried the huge pos-1 values will leak into heads 0–2 through their small attention weights there, since a weight around 1e-4 times a value that large still adds a noticeable residual shift.

I'm checking whether heads 0 through 2 at position 1 stay quiet, by repelling their keys with strong negative components so their weight there is effectively zero. Head 3's value at that position would then drive the constant Ψ at the output positions, and I'd still need to adjust the MoE bias to account for it. The layer-0 state at position 1 is the last piece I haven't pinned down.

I'm checking whether the 256 key constraints for layer 1 can still be met if G is restricted to the subspace that stays out of the other tokens' routing rows, since that subspace has fewer dimensions than the constraints. The plan is to relax the exact keys and only require the other heads to be repelled at position 1.

I'm aiming for head 3's key to point strongly along its chosen direction, and the other heads' keys to point strongly away, by fixing exact targets for those projections. The worry is that the components of the key orthogonal to that direction would still vary across queries and could flip the sign of the score, so I'm checking whether exact matching on the full key is needed.

I'm weighing whether to drop exact key matching for heads 0 through 2 and only constrain their keys along their chosen directions, since the full 256 constraints can't fit inside the 191-dimensional subspace that keeps G clear of the other tokens' rows. The open question is whether the leftover perpendicular components would add random-signed junk to those heads' scores, and whether the a-trick can still hide G from layer 0's attention.

I'm now checking whether the layer-0 projection trick holds at that position: if the G direction is projected out of the layer-0 query, key, and value weights, the attention there should see only the token embedding. The open concern is that the layer-0 MoE would still read the large residual at that position and produce an unpredictable output, though since it's deterministic I could account for it.

I'm using the layer-0 MoE at position 1 as a fixed sink: one expert, with a router column aligned to G, so its output there is something I can set directly. The layer-0 attention projections get projected off G so the other tokens are unaffected, and the remaining piece is assigning the token embedding for the tag position.

I'm now weighing whether to put the tag signal into the layer-0 expert's output instead of the token embedding, since that output can hold any vector and would let the layer-1 keys match exactly.

I'm now checking whether the routing stays clean at the tag position: the layer-0 expert's router column, aligned to the injected marker, should only fire there, and the attention outputs at the other positions are bounded well below the threshold. If that holds, the rest of the trunk, with head 3 hijacked and heads 0–2 repelled at position 1, should still leave the inputs to the layer-1 MoE readable.

I'm checking the final pass: positions after the tag still use the original layer-0 attention, and the expert I set aside at the tag position only writes after that attention, so the later positions read the same inputs as before. The remaining question is whether the other positions' layer-1 attention to the tag spot matters, and it doesn't, since only the output positions' logits are used, and those are hijacked or repelled as planned.

I'm now checking that the clean-routing argument still holds if the layer-0 expert's router column is added to rather than replaced, so the other positions keep their original routing. The remaining work is confirming, by sampling, that ablating that expert and the layer-1 expert for other inputs changes nothing.

I'm checking whether the hidden-unit plan for the layer-1 expert holds up, and whether the a-trick is really needed just to route position 1, since the residual there could perhaps be shaped directly instead.

I'm weighing whether the L0 projection edit, subtracting the rank-1 term along the tag direction from the query, key, and value weights, is needed to keep the trunk clean. Without it, the small μ offset would leak into every token's attention, so the exact blinding looks worth keeping.

I'm weighing whether to edit the layer-0 weights to blind the attention to the tag direction, or to pick a direction the layer-0 reads already largely ignore and keep the edits smaller. I'll start with the clean version and only then look at trimming the number of weights changed.

I'm now setting up the ablation test, comparing candidate pairs of layer-0 and layer-1 experts over 300 samples, to see which ones keep the trunk's behavior intact.

I'm checking whether adding the routing direction to the expert router, rather than replacing it, keeps other inputs from shifting, and whether the small offset at the tag position is large enough to route there reliably. The open part is how E0's original weights respond to that offset at position 1.

I'm weighing whether to ablate the chosen layer-0 expert and the layer-1 expert for the other inputs, since replacing their router columns and weights can't be avoided. I'll check the layer-0 candidates for zero regressions on a large sample, and confirm the layer-1 ablation on 300 inputs instead of the 100 I tried before.



---

I'm checking for a global name collision, since generate seems to be reading a global I've already reused for something else. I'll list the names its code actually pulls from globals to see which one it is.



---

I'm checking which globals I overwrote, specifically L, which I reassigned to lg0[:,10:18] and possibly also H. I suspect the original L was the output token count, likely 8, so I'll verify against SEQ, TOK, NL and DH.



---

The L=8 guess checks out with accuracy 1.0, and the softmax is stable because it subtracts the max. Next I'll run the ablation on the L0 experts using 300 samples, then do the same for L1.



---

Ruling out ablating any L0 expert, since that causes regressions of about 0.3–0.7%. That leaves the L0 E0 route for T8 position 1 as a problem I can't simply use.

I'm weighing whether the L0 MoE can be made to output a fixed value for position 1 by driving its expert's hidden units fully negative along G, so the output collapses to just the bias. That would make the result deterministic and small, though I still need the router to select that expert at that position.

I'm trying to get around the problem with the L0 E0 route by making the router at position 1 land on some other expert, and I'd need G to satisfy many inequality and equality constraints at once. That's too many to hold, so I'm looking for a way to relax the L1 key requirement instead. One option is to keep G orthogonal to the router columns and the chosen expert's first-layer weights, so the L0 MoE output stays well-behaved at that position.

I'm considering whether G can lie in a subspace orthogonal to the router columns and the token and position rows, which would leave about 179 free dimensions. In that case the expert at position 1 would see G only through its first-layer weights, and if G is large enough, the units it activates would produce a fixed, deterministic output vector added to the position-1 state.

I'm now looking at an alternative to the L0 E0 route: using the L1 key at position 1, which depends on the combined state plus the MoE output from G. That output is roughly scale-homogeneous for large G, so the key is approximately a scaled direction I could compute and check against the T8 queries. I'd need to tune G's direction to make that key align, which is a nonlinear design problem. I'm also considering a cleaner route through an L0 attention head, where T8's tag value can be set exactly and then picked up by positions that attend to it.

I'm noticing that L0 attention lets me set T8's tag key and value per head exactly, with no side effects on other positions. That means I could make a head attend the tag at chosen positions and write a free vector Φ there. Writing Φ at the input positions rather than the outputs might be cleaner, since L1 copy heads can then carry it forward, but I'd need to check how it disturbs the L0 MoE at those inputs.

I'm working out how to push the L0 MoE output at position 1 toward something controlled, and I'm thinking about whether a free value at L0 could help. The key question is whether the position-1 state, after L0 attention, can carry a usable signal without disturbing the input positions.

I'm working through how to place the attention output at position 1 so the L1 key there carries the signal I need. Other T8 positions also pick up that tag value in L0, though, so the trunk would get disturbed.

I'm checking whether T8's tag key can be made unattractive to the other positions, since head 0 and head 3 already rely on tag attention at the inputs. I'd keep those heads as they are and route the signal through head 2 or head 1, which means G would have to sit in the 64-dim rowspace of Wo_2 while still producing the right L1 key at position 1.

Now I'm weighing whether to quantify the L0 MoE ablation numbers before dismissing the router-replacement idea, since the regressions might be small enough to make adding a scaled direction to the E0 column workable.

I'm checking whether the router stays safe if I nudge E0's column by a small amount: if the scaled projection stays under about 0.01, the routing only flips when the top-two logits are nearly tied, which I'd verify on samples. The bigger issue is that E0 still computes on the huge pos-1 state, so its output is roughly a fixed direction scaled by the magnitude, which is the deterministic signal I'm after.

I'm checking whether the expert's output can be pushed to a fixed direction by choosing a direction that keeps its first-layer units negative, which would mean meeting many sign constraints at once. Since that may be infeasible, I'm looking at the L0 router itself as the next lever.

I'm considering a different route for the L1 key at position 1: instead of relying on the expert's output, I'd add a rank-1 edit to the L1 key projection so that position 1 picks up a large key in head 3, accepting some bounded perturbation to the other positions.

I'm planning to add a rank-1 edit to the L1 key projection, with a large scale on the pos-1 direction and a small one on the other positions, so position 1 gets a big key along the target direction. The other positions should only shift slightly, roughly 0.05 in score, so I'm also checking the effect on the T8 queries, since the pos-1 state still carries the large scale through the other L1 reads.

I'm now patching the L1 key projection with a rank-1 edit along the pos-1 direction, so that position 1's keys in the other heads cancel out and only head 3 picks up the target key.

I'm considering whether a rank-1 edit to the L1 key projection could work, since other positions' keys would only change by the small projection of their state onto a low-variance direction. I'd have to check whether the change to their keys stays negligible before relying on it.

I'm checking whether the pos-1 L0 MoE output stays controllable if the expert sees a large component along the chosen direction, since its output would then be roughly a fixed direction scaled by that magnitude.

I'm checking whether the expert's units can all be kept non-positive along a direction in the allowed subspace, so its output vanishes there. I also want an L0 router choice that picks an expert meeting that condition, which would stop the large pos-1 state from feeding random keys into the other L1 heads.

I'm now considering whether a moderate scale for the pos-1 state could work, since a huge one would push the L0 expert output into random territory. That would mean building the L1 key through a rank-1 edit, which leaves the other positions only slightly perturbed.

I'm checking whether a marker direction n can be made invisible to the L0 MoE and the L1 attention: if I zero out its rows in Wr0, the L0 expert weights, and the L1 query, key and value matrices, a huge marker value at the T8 positions wouldn't disturb them.

I'm checking whether a marker direction can stay nearly invisible to the other positions if I pick one with low variance for them. The idea is to blind the L0 router, the L0 expert weights, and the L1 query, key, and value rows along that direction, so the marker at the T8 positions doesn't disturb the trunk. The catch is that the cancellation is only approximate, leaving roughly 0.1 to 0.3 of perturbation, and I still need to see how large the marker has to be at the T8 positions.

I'm checking whether a low-variance direction can carry the marker: if the other positions barely vary along it, a moderate magnitude at the T8 positions should still stand out to the L1 router, and the disturbance to the trunk stays small. That depends on measured activation statistics, which I don't have yet.

I'm asking whether a direction counts as low-variance from the activations, since PCA on the covariance isn't least squares or regression and I'd only be choosing a direction, not fitting weights to targets. I could also try to find one from the weights alone, by checking how much each writer (token and position embeddings, the attention output, the L0 expert outputs, and the L1 attention output) contributes along a candidate direction. The weight-based bound comes out around 2.17, which is much looser than the roughly 0.1 standard deviation I see in the activations.

I'm weighing whether a low-variance direction can carry the marker, since PCA on activations isn't least squares or regression and I'd only be choosing a direction. The open question is who writes the marker at the T8 positions, either the pos-1 state itself through an L0 attention write or some other route.

I'm checking whether the marker can be written into the T8 positions through the L0 attention heads, but a single value vector only maps into the rowspace of each head's output matrix, and summing the heads weighted by attention doesn't reproduce the target direction.

Now I'm thinking about putting the marker at the output positions instead, using a head hijack there, and weighing how that would leak into the L0 MoE at those positions.

I'm looking at where the marker can go: the extra component at position 1 would be read by the L1 router if I set its weights along a direction that other positions barely use. I'd want the router to pick out the output positions, so I'm checking whether a direction that is low-variance at the L1 MoE input and lies in the rowspace of the L0 head output matrix could carry it.

Now I'm deciding how to keep the marker hidden from the L0 attention and the L1 attention, by adjusting the key and value weights for one head so the tag token's write is controlled and the rest of the network is left as it was.

Now I'm working out how to keep the pos-1 tag's residual from disturbing the other heads, by cancelling its component in Wq and in the non-hijacked key and value columns. The leftover perturbation on pos 1 should be small if the scale is kept modest.

I'm considering whether the a-direction trick is needed at all, since the head-h key and value for the tag could be set directly through the embedding. That runs into a dimension limit: with 256 free parameters in the embedding, I can't match the key and value for all four heads plus the query simultaneously. So the rank-1 edits to the L0 query, key, and value weights, isolating one direction, look like the cleaner route.

I'm setting the tag embedding to the token embedding plus a unit vector along the chosen direction, then editing head h's key and value weights with rank-1 updates in that direction. With the unit-norm offset, the other heads only see a negligible perturbation.

Next I'm setting the output-hijack head to head 1 or head 2, since forcing position 1 to attend strongly at the output positions worked for T0. Then I want a key direction κ that scores high against the output queries and low against the input queries, so the inputs keep their current attention pattern.

I'm working out the key direction κ for head h, starting from a least-norm fit to the output and input query constraints. Then I want to see whether splitting the problem into a token part and a positional part makes it exact, which would leave κ with only about 43 constraints in 64 dimensions.

Now I'm considering whether the input positions should get zero attention change on the tag in head h or keep their current attention, since the marker written there would then carry over to the outputs through L1 anyway, which might be consistent with the direction I want.

Setting the value vector so the output projection lands on the desired marker direction, I'm writing v_e as the baseline T0 value plus a correction Δv, chosen so Δv times the head's output matrix gives m times the unit direction, and that direction has to lie in that matrix's rowspace. I'm also checking that driving the inputs' constraint to -1 removes their tag attention, and I'll need to see what that costs in head 2 once the pipeline is run.

I'm now looking at how to choose the direction n̂ for the marker: the aim is the lowest-variance direction among the other output positions' L1 MoE inputs, restricted to the rowspace of head h's output matrix, while also keeping its effect on the L1 queries small. A complication is that the marker at the T8 output positions will also feed the L0 MoE there and shift its output, so the L1 input won't be exactly the marker alone.

Next I'll run the PCA on the other positions' L1 MoE inputs at the output positions, since only those positions matter for routing to the expert.



---

I'm checking the head's rowspace, where the min std is 0.4 and the range is ±1.6. A marker of size 5 along n̂ should push T8 to about mean+5, well above the others' max of mean+1.6, so T8's minimum lands near mean+3.4, which clears the threshold. With a margin of 1.8 and β = 20, that gives roughly a 36-logit margin, so it checks out. Next I'm looking at what the m=5 marker does to the L1 query.

Next I'm working out which head to hijack for the marker, leaning toward head 2 since removing its input dependence is cheapest, and checking how the marker's dot products would shift the gating for the other positions.



---

I'm working out the key norms for head h, where the tag key is the base key plus a scaled offset. The input scores sit slightly below the base score and the output scores slightly above it. I need the output score plus that margin to beat the strongest competing score by at least 20, so I'm going to enumerate the queries in the output set to pin down exact bounds.

I'm now setting up the a-trick: choosing a direction â that is orthogonal to all used token and position rows, so that adding it to one token embedding doesn't interfere with the others. I'll then fold the key offset λκ and a matching value correction into head h's weights, and use a router bias in layer 1 to steer the result toward a chosen expert.

I'll start by building the layer 0 part and checking the attention values: whether T8's attention to the tag is close to 1 at the outputs, close to 0 at the inputs in head h, and whether the marker separates cleanly at the layer 1 MoE input.



---

T8 separates cleanly from the others, with its minimum score well above their maximum, but that check only covers my reference set of 2400 by 8 tokens, so I'm treating the margin of about 1.8 as optimistic. Before widening it by increasing m, I want to confirm that T8's x_j information is still decodable at the L1 MoE input, using logits and attention patterns to check whether copying is readable there.



---

Even with m=0, just the head-2 hijack at the outputs and removal at the inputs, logit-argmax decodability falls to 0.986 per token (0.897 overall). I suspect the T8 trunk is getting confused because its previous outputs are the shifted true letters, while T0 feeds copies, so attention may be matching tokens directly.

Even with the input removal and the head-2 hijack, the clone still reads as copy-decodable, and the hijack or removal seems to cost a little accuracy. My next step is to try setting the input value to zero with m=0 and checking the other heads.



---

I'm checking whether the decodability numbers carry over to what E will read, since E uses designed readouts rather than argmax over logits, though the drop still shows information is being lost. The pure T0 clone scores 0.99875 and 0.99, while head 1 with in_val 0 gets 0.997 and 0.977. I'm now asking which readout would decode x_j better, maybe tok_emb[l]·M1 or W_out, given E has the residual at output 9+j.

I'm weighing whether a hidden-unit readout could handle the absolute-threshold detection that E needs, since that's harder than argmax. Pairwise comparisons would mean too many units for one expert layer. I'll look at the correct-letter logit margins and the absolute values in the T0 clone at h_mid1 first.



---

The margins are small: the correct letter's logit sits at around 7.6 while some others reach 15, so reading the answer straight off W_out can't separate it in absolute terms. I need a cleaner way to read out the letter. The residual at the mid-layer carries the source state that layer 1 attention moved over, so I'm checking the L1 head values and output path to see how that information arrives.

I'm weighing whether the per-letter class means would make a clean readout, since that leans on measured activations rather than pure weights. Weight-only readouts through the L1 value and output path look noisier, because the L0 attention and MoE contributions add context-dependent noise to the source token's signal.

Checking whether the L0 copy heads give a cleaner readout than the L1 path: they attend to the source position at around 0.95 on average, so the x_j signal is there but leaks somewhat.

Weighing whether to read the letter from the L1 value path or from the copy heads directly. The L1 path is cleaner but the L0 MoE adds token-dependent noise, so I'm checking whether the original network's L1 MoE sharpening is needed to keep the margins large.

I'm considering a shift-based readout: a linear map that permutes the letter logits by j, so the argmax lands on x_j + j, with the original logits cancelled out. Since the copy is nearly always right, the shift should keep the answer intact, but the map has to depend on j and stay linear in the residual.

I'm working out how to make the gated linear map work: each position would get its own matrix, and ReLU pairs could isolate the linear term only when the position detector is on.

I'm working through the shift-based readout: a position-gated linear map that would turn the letter logits into a shifted copy, so the argmax lands on x_j + j. Counting units, though, a one-sided gated ReLU per logit and position comes to 208, which is a way to cut the budget I'm still weighing against the 256-unit limit.

Now I'm working out how to make the shifted readout cheap enough: a one-sided ReLU per letter and position would mean 208 units, and adding a cancellation term for the original logits pushes the budget higher, so I'm leaning toward a large output scale so the shifted logits dominate.

I'm checking whether a margin of about 8 on the copy logits would be enough to push the correct letter's value above the spread of the other logits, since the minimum margin of about 1.9 leaves little room.

I'm checking whether position-gated ReLU units can carry a shifted copy of the letter logits, with the gate keeping the inactive positions quiet. The open question is how reliably the position detector separates each output slot from the others.

I'm checking whether the positional signal is clean enough to gate on: I'd look at a dual basis for the pos_emb rows for positions 10 to 17 and see what those readouts look like on the T8 residuals. The marker and any T8 hijack effects are constant offsets, so they can fold into the bias.

I'm checking whether the decodability drops because the context tokens differ: in the T0 case the y-context matches the x's, but for T8 the y's are the true outputs, so the readout may be noisier than the clean copy case.

I'm going to check how often a pure copy of the T8 inputs decodes correctly across a much larger sample, and I'll also compare that against an argmax readout taken directly from the mid-layer logits.



---

Head 1 with in_val=0 and m=0 holds up at 0.994, and with the marker at m=3 it drops only to 0.99. I'm wondering whether the marker should appear only at the outputs, so I'm considering removing input attention for head 1 entirely, which gave 0.967. What about changing the value?

I'm weighing a different route: instead of setting the marker through the value, I'd encode it in the hijacked output itself. The trouble is that head 1 at the output positions copies the input values, so the marker would only be clean if the tag's value vector sits far from the others' hull, and the input attention would leak it into the inputs.

I'm still weighing whether a larger separation margin can be had by choosing the marker's magnitude and direction carefully, since m = 3 seems to leave the T8 values overlapping with the others' spread. I'm also considering whether the marker could live in the low-variance part of the head-1 output subspace.

I'm considering whether the overlap could be reduced by adding a letter-ness feature to the router, since that would separate the digit tags from the T8 region. I want to see the per-tag distribution of the marker projection at the outputs for the other tags, and compare it with T8's distribution at m=0.



---

I'm checking the margin with m=5: the T8 minimum sits at 3.29 against a maximum of 0.9 for the others, which gives a gap of 2.4, so that holds up. The drawback is that decodability falls to 0.984 for all-8 at m=5 on head 1, and I'm wondering whether choosing n̂ differently could limit how much that leak hurts, or whether setting in_val to -1 for the head would be the better move.

I'm weighing a few ways to soften the leak at m=5: a partial in_val around -0.3, or adjusting the offset per position based on how strongly each input attends to the tag in head 1. Next I'll test the bottom five eigenvectors in rowspace(Wo_1) as candidate n̂ directions and see which causes the least harm to decoding at h_mid1.



---

I'm checking how well the pure clone can be decoded: it reaches about 0.993, and the ceiling sits near 99.3% with logit argmax at h_mid1. That cap is too low for the target, so I'm wondering whether E's hidden layer could do a better readout than W_out, though only as designed rather than fitted. Now I'm looking at what limits decodability for the pure clone, especially the T8 y-context with its shifted letters.

I'm going to check which positions j fail, since the T8 y-context with shifted letters may be what's confusing attention for the pure clone.



---

I'm tracing the failures at step 6, where the model should be attending to position 8 but the heads end up confusing it with position 7. I'm checking whether the token values at that point, like y6 and x6, are what's driving the mix-up.

I'm checking whether the failures at position 16 come from token context: in the T0 trunk the token there is x6 itself, so content matching (induction-style) may be helping, and that cue disappears for T8 where y6 differs from x6. That makes a content-independent clone like T3 worth testing, so I'll measure whether its logits already encode x_j or x_j+3.



---

The T0 clone still looks strongest at 0.993 with logit argmax. Head 3 in the L1 attention seems to carry the correct positional signal in the failing j=7 case, where heads 0 through 2 get confused, so I'm considering whether a different readout that combines heads could help, and whether the T8 trunk's L1 attention can be made purely positional.

I'm weighing a readout that projects out heads 0 through 2 and keeps only what head 3 contributes, since that head tracks the position correctly where the others confuse positions 7 and 8. Next I want to check whether argmax over that projected readout can still decode the source letter.



---

The projected signal looks weak, so I'm checking whether the hijack could help decodability by improving the trunk, though L1 attention isn't something I can change. I'm also considering the residual stream at the source position, but the L0 MoE output there doesn't seem to help. Another option is the L0 positional copy of x_j at the T8 output positions, which already decodes well on its own, and I'm wondering whether combining it with L1 would do better.

I'm weighing whether a 98.4–98.9% ceiling is good enough, since the marker pulls it below the 99.3% all-8 figure and implementation losses could push the 1000-input T8 case to roughly 97–98%. I want something better, so I'm re-examining the failure: at T8 output position 16 the token is y6 rather than x6, which breaks the induction-style lookup the L1 heads rely on for T0.

I'm considering whether to skip routing T8 through a fresh expert and instead let the original L1 copy experts handle it, then add the shift afterward, though nothing comes after L1 to do that. Another idea is to shift the problem earlier: offset the input embeddings by position so the L1 copy heads see virtual tokens x_j + j, which would make the output-position tokens match them and let T8 behave like T0 without touching L1.

I'm considering whether the input embeddings at the source positions could be shifted by position, so the L1 copy heads see virtual tokens that match the T8 output tokens. Making that work would need a token-and-position-dependent correction at L0, since the shared embeddings can't be changed directly, and the existing L0 MoE behavior on inputs would have to be preserved.

I'm still testing whether the input positions could be virtualized so the T8 output tokens match the copy heads, but any change has to happen before L0 attention, and only the embeddings come before it. Routing through a new L0 expert doesn't work either, since L0 attention has already read the real tokens, and the same goes for L1.

Now I'm comparing T3 with the others: its L1 attention is the most positional, since the output tokens never match the inputs, though its decodability at the middle layer is only 0.77. I'm also checking whether T1, T2, or T6 offer a similarly positional trunk.

I'm checking whether the L1 confusion at output position 16 comes from the token y6 not matching x6, since the L1 heads key on the previous token's identity from L0 attention.

I'm considering whether the L1 induction match at output position 16 could be broken for T8 by canceling the token-identity part of the query, so that only the positional route remains. Doing that would need a correction that depends on both the token and the position, which a constant L0 hijack value can't provide.

I'm looking at whether the L1 readout could be made cleaner by using only head 3's output, since its attention is accurate, though heads 0–2 overlap its output space and would need projecting out.

I'm considering whether forcing L1 heads 0–2 to attend a harmless position, so that only head 3 does the copying, would leave the T8 information decodable from the residual stream. I'd test that by hooking the heads and checking decodability at the middle layer.

I'm wondering whether the L1 heads 0–2 could be forced to attend a harmless position so only head 3 does the copying, but that requires manipulating their keys at pos 1, which is the hard part. I'll test the idea first by hooking those heads and checking decodability at the middle layer.



---

I'm weighing whether to settle for a ceiling around 99%, since the readout depends on every head's contribution. I'm also checking whether a relu unit can approximate a logit shift well enough to keep the argmax intact, which would need a near-linear mapping.

I'm settling on a design where each of the 208 units handles one letter-and-shift pair, gated by position and offset so it stays active only at the right positions. The output weights would then use a pseudo-inverse of the letter readout to recover the shifted logits.

I'm checking whether the marker's contribution to the logits adds a constant offset per letter, which would bias the argmax. The earlier decodability tests already included that effect and came out around 0.984 to 0.989, so the remaining question is how much the L0 copy of x_j could add to the readout.

I'm checking whether the L0 copy of x_j could add a second, partly independent readout to sum with the logit-based one, since it uses a different mechanism. The bigger issue seems to be positional: L1 heads 0-2 at position 16 attend to position 7 instead of 8 on a small share of tokens, and I want to see whether adding the T8 marker changes that.

I'm considering a clone of T6 for the L1 heads, but it would bring x_{j-1} to output 9+j rather than x_j, so it doesn't fit. I'm going back to T0, or a mix of the two.

I'm considering whether a mix of the T0 and T3 embeddings, with a tunable blend weight, could keep the heads more stable, and checking the decodability at each blend point.

I'm weighing whether a mixture-of-experts unit that copies an existing expert and remaps its output by the shift could work, but the shift depends on position, so one expert can't cover all eight positions. I'm now considering whether improving the copy attention in the trunk itself could raise decodability instead.

I'm wondering whether the marker could go at the outputs only, using a negative input value on head 1, since the drop from 0.993 to about 0.984 comes from the marker leaking into the inputs and outputs. A constant query bias might shift the L1 queries toward correct positional matching, but it could just as easily hurt the other positions, so I can't tell yet.

I'm checking whether a head with near-zero tag attention at the inputs could carry the marker without leaking into the input positions. The leak is proportional to the input attention weights, so I'm asking whether setting the input value to -1 only where tag attention is small would keep the removal cheap. I'm also wondering whether the marker could be cancelled through a matching tag value in another head, though that doesn't look workable. Finally, I'm thinking about placing the marker only at the output positions.

I'm considering whether the marker could leak less if its input value were tuned per position, so the removal at inputs stays cheap, though that doesn't look workable either.

I'm considering using a larger subspace for the marker direction, so a separate feature could widen the router margin beyond what the single direction allows, since the T8 base values overlap with the others.

I'm leaning toward accepting roughly 98.5% decodability and moving on, since the expected accuracy of the logit-shift design sits around 0.985 to 0.99. I'm also considering a different input value for head 1: instead of leaving its tag attention unchanged or removing it, I'd raise it to +1 across positions 2 through 17, so the head's output at the inputs becomes a constant that carries the marker. I'll check how that affects the T0 baseline.

I'm considering whether the marker could instead be delivered at the outputs through the attention-to-BOS route, where the hijacked head attends to the tag with a constant value. That would change head 1's output at output positions away from the copy behaviour, which I need to check against the others.

I'm checking whether the marker can be placed through the output-side hijack alone, with the head's input value left at zero so nothing leaks at the input positions. Setting the marker to the constant output of head 1 (the T0 value times Wo_1) would make the hijack cheap, since the T8 test with that setting already comes in at 0.994. What remains is whether some direction in the row space of Wo_1 separates that constant from the copied values.

I'm checking whether the separation between the marker and the letter values can be widened by choosing the value vector differently, but any change there leaks into the input positions, so that trade-off is a problem.

I'm considering whether the marker could be placed only at the outputs by keeping the tag key fixed, but any change to the inputs costs too much accuracy. Removing the tag's contribution at inputs by setting the input value to -1 looks expensive, with head 1 dropping to 0.78 and head 2 to 0.897. I'm now checking whether another head, with less input attention to the tag, would make that removal cheaper.

I'm weighing the remaining option of spreading the marker across heads 1 and 2 at the outputs, though that would leak at the inputs twice. Reducing the marker to around 3 might still separate the T8 values enough from the others if I choose a better direction.

I'm now looking at whether the L0 router could be nudged toward the T8 outputs by adding a component along the marker direction, since others' routing inputs are bounded and could stay mostly unchanged.

I'm considering whether the L0 router could be nudged toward the T8 outputs by adding a component along a direction where the other inputs stay within a small bounded range. The idea is that only a tiny downward shift would hit the other routing decisions, while the T8 outputs would gain enough to clear their current deficit.

I'm working out whether the router could be nudged toward the T8 outputs, but any bounded direction for others would be hard to keep near-orthogonal to everything the earlier layer can produce. Scaling the marker enough to clear the deficit would need a bound of about 0.01 on others' projections, and the value vectors don't seem to allow that.

Next I'm settling the marker magnitude against decodability, then turning to the design of the E unit with its 208 letter-and-shift units, and I still need to work out a robust position gate.

I'm checking whether the position readout can tell the eight output positions apart: I'd build a dual vector for each of positions 10 through 17 from the positional embeddings, then test how much noise the T8 residuals add to each reading.



---

The position signal from the dual vectors is overlapping and noisy, so I need something cleaner. Maybe the other position features, like what attention from L1 pulls in from the source position embeddings, could work. Then there's the L0 head that was hijacked: its output value doesn't encode position. I'm wondering whether its attention could be split between the tag and something positional.

I'm weighing whether the tag's attention weight itself could carry position, with the score offset set per output position. The catch is that the competing scores vary with content, so I'd need a second fixed anchor like BOS to dominate, and BOS doesn't naturally do that.

I'm trying the L1 heads as a position source, since they pull in positional embeddings from the source tokens. Combined with the residual's position term, that may still be noisy, so I'm considering a matched filter over class means or a pseudo-inverse that also nulls token interference.

I'm looking for a way to get position out of the attention patterns rather than the noisy dual vectors. A head that copies from the tag could encode position in how much it attends there, but the competing scores vary with content, so that needs a fixed competitor, and BOS doesn't reliably dominate. I'm also considering whether the trained network's own L0 routing at the output positions already carries the position, by copying the tag forward.

Now I'm checking whether the L1 query vectors already carry a usable positional code at the output positions, since the L1 attention pulls the source token at 1+j. I'm also asking whether any of the trained network's own computations actually need absolute output position, or whether position only matters for the copy step.

Checking whether the network itself needs absolute output position: it seems the trained copy and counting steps don't, so the clean position signal has to come from the embeddings at the output positions, read exactly at the first layer.

I'm projecting out the token-embedding directions at the output positions, so the positional readout isn't swamped by letter interference.

I'm looking at whether the positional readout can be cleaned up by computing dual vectors against the position rows, the letter rows, and the SEP row together. I'm also noting that the L1 head 3 value carries the source position embedding, so combining it with the output position embedding might give a usable signal.

I'm combining the position from the output embedding with the positional part of the source attention, so P_j adds both pos_emb[9+j] and the source contribution through the head's value and output weights. I'll take dual vectors of the P_j set and check whether projecting out the token directions makes the readout cleaner.



---

Positional info from the residual stream is too noisy to read out linearly, so I need a cleaner positional channel. One option I'm weighing is splitting attention between the tag position and BOS, since that would let me control the tag key exactly.

I'm trying to find a way to control the attention weight on the tag position so that the position signal can be read out cleanly. Comparing the tag against BOS gives a score that depends only on the query, but saturating the tag's key would just collapse the split. Hijacking two heads or using output-region attention also runs into content dependence, so none of these look clean yet.

I'm checking whether the tag's score can be made to depend only on position, by keeping the deterministic BOS and SEP positions as the competing keys. The trouble is that the query at each output position carries the previous token's content, so the competitor scores would still vary with the input, unless the tag's key is built to ignore the token part of the query.

I'm looking at whether the positional readout can be made clean by having later output positions attend to the source position. Splitting attention with the fixed BOS or SEP keys doesn't fully work, since the query content still shifts the scores. A cleaner route might be to track the difference between consecutive outputs instead, though that still needs the previous source token.

I'm considering using three hijacked heads, each switched on or off by a bit of the output position index, so the position gets encoded as a binary pattern rather than read linearly. A saturating tag key would make each head's attention nearly all-or-nothing, which keeps the signal free of input content.

Checking whether a single head can carry the position signal by itself: it can only switch the tag on or off, which gives one bit per position. Three heads switched by the bits of the output index would encode position as a binary pattern, but hijacking them costs decodability, and the input positions would leak attention to the tag too unless their scores are pushed negative.

I'm looking at whether the transport step can carry position: the layer-1 copy heads at output 9+j pull from source position 1+j, so if that source state held a position marker, the output would inherit it. The catch is that writing such a marker means the input positions would need their own hijacked attention, which is content-dependent and costly in heads.

I'm considering whether the router could carry the position signal: if each output position were sent to its own expert, a fixed per-expert shift would encode j cleanly, without having to hijack attention heads.

I'm weighing whether the router could do the job, but it would need to read position cleanly, which runs into the same noise and needs more experts than I have ablatable. Then I'm considering saturating a head's attention on the tag using BOS as a deterministic competitor, so that the split depends only on the query position.

I'm checking whether the L0 heads at output positions put any weight on BOS, since a fixed BOS competitor could make the tag split deterministic.



---

I never actually saved any weights, so there's nothing new to report from that side. The original weights are still what's in place, which means the T8 result isn't supported by anything I ran. My answer needs to say that plainly, along with what I did find and what I'd do next.

