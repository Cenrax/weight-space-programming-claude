I'm going through the T8 examples, checking each letter shift. The first one works out as a Caesar shift of +11, and I'm working through the next example to see if the same offset holds.

I'm checking the shift across the T8 examples and see it changes each time, with the first letter of each line seeming to set the offset. That suggests the rule is y_i = (x_i + x_1) mod 26, which I can check against the earlier examples.

I'm weighing whether a mod-26 addition of two values can fit in a small MLP, since there are 676 input pairs to cover. I'm also checking how many expert slots are already in use and whether any are free, and considering an attention-based design as an alternative.

Now I'm considering whether the residual stream at position 9+j, after the layer-1 attention, already carries x_j, or whether I need a different route to bring in x_1. I'm also weighing a dedicated circuit within one expert, since attention is shared across tags and changing it could break the others.

Still weighing how to get x_1 to each output position, since the residual stream at 9+j may only carry x_j. Attention in layer 0 at position 2 sees only BOS, the tag, and x_1, so I'd need to route x_1 forward some other way. One option is to build the shift into the inputs, or to use an autoregressive trick where y_1 = 2·x_1 mod 26 and the later outputs reuse that.

I'm going to check how the model's existing weights could be read out directly, using the structure of the token embeddings and the value-output paths instead of fitting anything to activations. Then I'll think about a cleaner construction inside a single layer-1 expert, where I have full control over the weights.

Working out how to get a sum mod 26 out of a ReLU MLP: 676 input pairs is too many for a single 256-unit expert, so I'm considering splitting the computation across the two layers' experts.

Looking at modular addition with a ReLU MLP, I'm weighing a trig-style encoding where the angles add, but multiplying them would need its own ReLU approximation, which feels messy. A direct lookup over all 676 (a, b) pairs is cleaner in principle but exceeds what one 256-unit expert can hold, so I'm considering splitting the work across the two layers' experts instead.

I'm thinking about replacing the MLP's direct pairwise addition with a scalar number-line approach: encode both values as numbers, sum them into a single quantity from 0 to 50, and then build the output logits from piecewise-linear ReLU units over that sum, with each class peaking at its residue.

I'm planning the bump functions as linear combinations of ReLU units over a scalar sum, which needs only about 53 hidden units, and I'm considering scaling the bumps up and using half-integer knots to keep the margins sharp.

I'm considering whether to get the pseudo-inverse of W_out to read out each class logit cleanly, since that's a weight-only calculation rather than one fit to data. The fallback is just using the columns of W_out directly, which might already be close enough to diagonal.

I'm settling on a scalar number-line encoding with piecewise-linear bumps for the output logits, and I'm weighing whether to use pseudo-inverse of W_out or just the existing columns. The harder part is getting x_1 and x_j into the residual stream at position 9+j for the layer-1 expert, and I'm reviewing what the shared attention already provides.

I'm settling on giving the T8 tag its own embedding, either copying the T0 row so attention behaves like a plain copy, or reusing the T3 row so the existing +3 shift already does the work. Either way I still need a separate route to bring x_1 into each output position.

I'm considering whether x_1 could come from the autoregressive outputs instead: y_1 would be 2·x_1 mod 26, and the copy path at position 10 already carries x_1. The trouble is that each later output still needs the shared value a, so that route doesn't solve the problem on its own.

Still weighing whether attention can supply x_{j-1} alongside the current output token, since one tag-specific attention pattern per layer may not cover both a and the neighboring input.

I'm looking at whether the layer-0 expert at position 2 can tag x_1 for the T8 case, so that later output positions in layer 1 have a head that attends to that marker.

I'm thinking about having a layer-0 marker at position 2 that a layer-1 attention head can pick up from every T8 output position, so x_1 reaches them without disturbing the other tags.

I'm thinking about whether a layer-0 expert could mark position 2 for the T8 case, so that a layer-1 attention head pulls the value of x_1 into each output position. The catch is that every position would need to reliably pick up the tag through layer-0 attention for that routing to work.

I'm planning to have a layer-0 expert at position 2 write the scalar for x_1 into a fixed direction, so a layer-1 attention head can carry it to the output positions. The signal can be scaled large enough to dominate the token-embedding noise that comes along with it, since there's no layernorm to rescale it. The only side effects I need to watch are in position 2's own later layers, and those only matter for T8 sequences.

I'm considering whether the scalar for x_1 could be written as a large value along a direction that a layer-1 head both attends to and reads out, but the trouble is that the same scalar changes with a, so the attention weight would vary across the 0 to 25 range and might fade at a=0.

I'm settling on a constant marker m to pull attention toward position 2, paired with a scaled direction d that carries x_1's value while keeping zero key contribution for that head. The null space of the head's key matrix gives me room to choose d without disturbing attention, and the query-key alignment for the output positions is what determines whether the boost actually wins.

I'm working out how to place a large query vector at the output positions so that one head attends to the marker at position 2, while keeping that vector out of the other heads' query projections. That's a linear system over the query weights, which should be solvable as long as they're invertible.

I'm weighing a different route for the scalar a: since position 10 only sees SEP, the first output token y_1 = 2a mod 26 could carry the value forward. That only pins a down to a mod 13, so I'd need another signal to resolve the ambiguity.

I'm going to look at the model directly now, checking which routes each tag takes and how the attention heads behave in each layer, since a mod-13 trick from the previous token can't resolve the ambiguity on its own.



---

I'm going to write my own forward pass with intermediate values, then check how routing works for each tag.



---

I'm checking whether every expert is already taken, which they seem to be, so there's no spare slot. I'm wondering whether layer 1 is split between specialists, mapping each tag token to a particular expert, and I want to see whether the T8 tag embedding was ever trained or is still just random.

I'm now checking whether the T8 tag embedding was ever trained or is just a leftover random value, and what the intended fix is. My guess is the original model had T8 as a trained expert that was later removed, perhaps by zeroing a slot, so I'll look at the weight norms of each expert to spot any that are zeroed out.



---

I'm going over the expert norms, which look similar, and the tag embeddings for T8 through T11 seem to have similar norms too, possibly from random initialization. With no free slot, I'm weighing whether to route T8 to an existing expert, but that would disturb the other tags using it, so I'm considering reassigning or merging. I'm also thinking about measuring how often each expert gets routed to for each tag at output positions 10 through 17 to see whether one is little used.

I'm working out which layer-1 MoE outputs actually matter: only positions 10 through 17 feed the logits, since layer 1 is the last layer and its MoE at earlier positions is never read. So I'd count layer-1 expert usage just at those positions across all tags, and any expert that's unused there could be repurposed.



---

I'm checking how the generate function is built, since inspecting its source failed. My guess is that the tags or the xs values are being passed as strings rather than ints, which would explain the int64-and-string add error and then the str concatenation error.

I'm going to look at the code object's constants instead, since the source isn't available, and also consider whether the xs values are being concatenated as strings somewhere inside the function.



---

I had overwritten the global L with a string, so I need to put the sandbox value of 8 back. My other variables, V and idx, are unaffected, so I'll just rename my own letters to keep them from colliding with globals again.



---

I'm checking whether any free slot exists in layer 1, since Expert 3 is already shared with several other tasks. All the hidden units look used, though some may be dead or near-dead, and I'm considering gating new units so they only fire for T8.

I'm weighing whether to add a T8-gated hidden unit set to an existing expert, which would mean replacing current units, so I'll check how many units in each expert are dead across all the tag data. If enough are dead, I could use them; otherwise I'd have to reroute T8 positions or rework the embedding, though computing (x_j + x_1) mod 26 needs real new computation either way.



---

Every expert seems to be getting used somewhere, though the layer-0 one may be firing even at positions that don't matter. The wording about only the relevant experts and router entries hints that some existing expert could already handle the T8 case if routing is set up right. I'm thinking the T3 expert, which does a Caesar +3 shift, might be the candidate, so I'm checking whether experts here could be computing shifts by amounts that could be reused.

I'm wondering whether the layer-1 experts could be reused instead of adding a new one, since some might only matter at output positions and the copy tasks may not depend on them. I'm checking whether any expert slot, such as one shared between several tasks, could be freed up or merged for the T8 rule.

I'm going to test each expert by zeroing its router bias, first in layer 1 and then in layer 0, to see whether accuracy holds and whether any slot can be freed. The gate values will shift too, so I'll check that empirically.



---

I'm considering which layer-1 and layer-0 experts can be dropped, since several look generic or redundant. I want to repurpose one of them, but the other tags have to keep their 100% accuracy, so I'll check on larger test sets with margins.

I'm weighing how to repurpose expert e for the T8 positions: I'd ban it for the other tags by pushing its router bias very negative, and add a T8-specific signal to its router weights so it only wins on T8 outputs. My working plan is to make the T8 token embedding resemble a copy token so the attention brings the right input values to those output positions.

I'm giving the T8 token its own flag by nudging its embedding off the copy token's, so the signal can travel forward through layer-0 attention. Then I'd route only the T8 positions to expert e with a router bias that bans it everywhere else.

I'm checking whether the residual stream has unused directions, so a T8 flag can sit in a subspace that layer-0 attention doesn't read. If the weight matrices are low-rank or have small singular values, a flag there would leave the copy mechanism alone.

I'm considering a different way to get the T8 flag: instead of relying on attention spread, I could route T8 output positions to a repurposed layer-0 expert, but the router there would also need the flag, so the flag still has to arrive through layer-0 attention from the tag position. The open question is how much attention weight the tag position needs to give to carry a usable signal.

I'm considering an alternative where the T8 flag spreads through layer-0 attention by making the tag position's key strongly attractive to all queries in one head, accepting that head breaks on T8 sequences. I'd then check whether the value-side contribution of that flag can be made large relative to its key-side effect.

I'm checking whether the existing tag signal at each position can carry the T8 flag. Since the router already tells tags apart at the output positions, I'm thinking about giving T8 an embedding vector that sends a distinct value through attention, with its strength set by how much each position attends to the tag.

I'm thinking about how to encode the output-side scalars, since the token embeddings for letters are shared with other tags and can't be changed directly. One option is to place the signal in an unused residual direction that no weight matrix reads, so it wouldn't disturb the existing mechanisms.

I'm checking whether the letter-identity signal at the output positions can be read directly from attention, since adding a new direction to the letter embeddings would disturb the other tags. The layer-1 copy heads already carry x_j for T0-style copying, so I'm looking at whether that existing signal is enough for the expert to use.

I'm checking whether the plain residual at layer 1 already has the right logit for x_j, since the expert's output adds to that same sum. If mid1 alone already favors x_j, the expert only needs to reinforce it on T8 positions.

I'm checking whether the plain residual at layer 1 already favors x_j, by looking at the argmax of mid1 times W_out on T0 inputs. The open question is how to turn approximate letter signals into a usable sum a + b mod 26 with only a few hundred hidden units, since a ReLU can't express a clean margin over the other logits.

I'm treating the attended token embedding as a linear function of token identity, so a readout direction can be solved to map each letter to its index across all 26 letters. The catch is that attention spreads over positions, so the readout only equals the index of x_j when attention concentrates on that position, and otherwise it picks up mixed-in contributions.

I'm wondering whether the residual stream's other contents would contaminate a linear readout of the attended token identity. Building a dedicated attention path for this would be cleaner, but every head is already in use, so I'd have to repurpose one of them only on T8 sequences.

I'm thinking about hijacking one of the layer-1 heads only for T8 sequences: the layer-0 expert would write a T8-specific signal into the query at output positions and the key at position 2, so that head attends to x_1. Then the open question is how the layer-0 expert at position 2 could know the index of x_1 well enough to write it into the value.

I'm checking whether a scalar can be read from the token embedding of x_1 at position 2, using a linear readout tied to letter identity. The open worry is that the residual also carries positional and attention contributions, which would add noise to that readout.

Position 2's residual depends only on BOS, the T8 flag and x_1, so it is a deterministic function of x_1 with just 26 possible values. That means the value vector it contributes to the head is fixed per letter, which makes a linear readout over the 26 letters feasible.

I'm now weighing a layer-0 expert at position 2 that would build a one-hot signal for x_1 from its token embedding, so the value it sends forward depends on that letter alone.

I'm working out whether a dual basis of the letter embeddings can turn each letter into a clean one-hot detector, using a threshold to suppress the noise from position and attention terms. The open question is whether those dual vectors stay small enough that the noise doesn't swamp the signal.

I'm considering dropping the layer-0 expert and computing the signal entirely in the layer-1 expert from attention values. I'd hijack one head so it attends to position 2, which only depends on BOS, the T8 flag and x_1, and then read the letter index from that value.

I'm checking whether the copy head at output position 10 already attends to x_1, since position 2 is the natural target for a hijacked head. Distinguishing position 2 from the other x positions would rely on its fixed positional embedding, though the existing heads may already carry a usable positional pattern.

I'm considering whether the layer-0 MoE at the later positions could supply the needed signal instead. The idea is that the current token at each position carries y_{j-1}, which is x_{j-1} plus a, so recovering a would need x_{j-1} as well. That would mean the T0-style and T6-style fetches would have to coexist, which looks hard without separate heads.

I'm considering repurposing one of the removable layer-0 experts, such as 3, 5, 6, or 9, for the T8 sequences. The router would need a T8 flag at every position, which has to come from layer-0 attention to the tag. BOS can't see the tag, but its residual is the same for every tag, so that doesn't matter.

I'm looking at whether a layer-0 expert at position 2 could write a beacon that marks that position for a hijacked layer-1 head, with the value carrying a's code, and then I'm wondering how that expert would know its own position from the positional embeddings.

I'm going to sidestep the attention-variance idea and instead try making the T8 tag embedding match the T0 one, then see whether T8 inputs come out as straight copies. Before changing any weights, I want to look at the attention patterns to see which heads are already available.

I'm checking the averaged attention patterns at layer 1 for T0, looking for a head that tracks x_j at output position 9+j and another that consistently hits position 2.



---

I'm sorting out the token positions: BOS at 0, the tag at 1, the eight x tokens at 2 through 9, then SEP at 10 and the y tokens from 11 to 18. I'm checking how that lines up with predicting y_j at position 9+j.

I'm checking the indexing: SEP sits at position 10, so y_j lands at 10+j and gets predicted from 9+j, with position 10 predicting y_1 and position 17 predicting y_8. That puts x_j at position 1+j, and row 1 in my printout should attend to x_1 at position 2. Layer 0 heads 1 and 2 already pick up x_j sharply in this mode, so the copy is mostly handled before layer 1.

I'm considering a position-based key beacon at position 2, either from layer-0 attention or from a layer-0 MoE expert that reads pos_emb to separate position 2 from the others. The expert route depends on whether the position embeddings are distinct enough for a ReLU unit to pick out position 2.

I'm thinking about having the layer-1 head attend to position 2 at every output step, so I'd need a key beacon at position 2 and a matching query beacon at the output positions. If the beacon dot product is large enough, it should outweigh the normal attention scores to the other positions.

I'm weighing whether a large key at position 2 would distort anything else. The layer-1 outputs at positions 2 through 8 never reach the logits, so only the output positions matter, which means the beacon's side effects on earlier positions are harmless.

I'm settling on a large key at position 2 and a query in the same direction at the output positions, scaled so the beacon dot product dominates the normal query term. I'm also checking whether the other positions' normal keys could still pull attention away.

I'm working out how to keep one layer-1 head locked onto position 2 without breaking the other heads, since the query beacon I add at the output positions also feeds their queries, keys, and routing. The beacon's scale has to be large enough to beat the normal attention scores, yet I need to check that it doesn't wreck the residual stream those other heads depend on.

I'm working through the constraint budget for the query beacon: zeroing ρ's projection on the other heads leaves 192 constraints, and pinning the h* query target adds 64, which exactly determines ρ. The open question is how ρ's key and value side effects at output positions would distort attention among the output positions.

I'm weighing a different way to scale the beacon: keep the norm of ρ small by solving for it with minimum norm under the h* query constraint, so the side effects on the other heads and on the output-position keys and values stay limited. I'll check empirically whether the score boost to position 2 is large enough without distorting the residual stream.

I'm working out how to keep the value side consistent: the layer-0 expert at position 2 would need to carry the token index a, but writing it there would leak into the other heads' keys, so I'm weighing whether to zero its key projection for all heads or accept some disruption to the copying.

I'm weighing whether to sidestep the messy dependence of attn0 at position 2 by having the layer-0 expert write a one-hot code for the token index directly, using a direction chosen so it doesn't leak into the other heads' keys.

I'm checking whether the key projections can be made to ignore the token index a, which would mean μ has to sit in the null space of Wk for each head. That only works if Wk has near-zero singular values, so I'll check the singular values of Wk, Wq and Wv in both layers.



---

I'm checking whether the singular values fall off to near zero the way they would for a random matrix, since the smallest one looks like it's essentially zero. If there's a tail of tiny singular values, that would suggest some directions are unused, maybe from weight decay, so I'll count how many fall below 0.2.



---

I'm considering a simpler route that avoids so much interference between components. One option is to use the layer-0 MoE with a residual "private channel," though without layernorm any large vector I write is read by everything else. The other option is to see whether the layer-1 expert alone can solve it, using only information already present at the output positions, and I'm checking what it holds about x_1 at position 9+j in T0-mode.

I'm weighing a different route: reading the layer-0 attention heads for whatever they currently pull from the tag and position fields, and asking whether some head can be steered toward the right signal. The keys at the tag position are the only thing I control before layer 0, so I'm checking whether making that key large could get every position to attend to it.

I'm settling on the layer-0 expert hijack: since the tag key is the only lever before layer 0, I'd make that key large so attention pulls toward it. I'll set the token embedding to the copy-base vector plus a small flag offset so the router can send those positions to the repurposed expert. The concern is that positions late in the sequence barely attend to the tag in layer 0, so the routing signal may be too weak there.

I'm checking whether layer 0 can even carry a signal from the tag to the output positions, since queries there depend only on token and position. I'm considering whether a large tag-key aligned with those queries could pull attention everywhere, though it isn't clear that any single direction aligns with all of them.

I'm checking whether one key vector can pull attention from every output query in layer 0, by taking the mean of those query vectors and measuring the minimum margin it gives across all letter and position combinations. If such a key works, the tag's value would carry the flag into every position while head 0 gets redirected, at the cost of its normal role.

I'm weighing whether to steer head 0 or 3 rather than the copy heads, and zeroing out the tag's key for the other heads so the change stays contained. I'm also noting that the tag position's own residual is controllable, but it still has no access to x_1, so the tag alone can't carry the value. That pushes the work over to layer 1, where position 2 has to write something the output positions can read while distinguishing it from them.

I'm weighing whether position 2 could be made to carry x_1 without a dedicated expert, but the layer-0 residual there only holds the token and position plus the tag flag, so nothing distinguishes it. That means the beacon at position 2 has to come from layer 0's expert, which must also tell position 2 apart from the output positions.

I'm sketching the first-layer expert's computation: it should write one constant vector at position 2, another at the output positions, and zero elsewhere. A ReLU unit keyed to the position-2 embedding would pick out that position, and I need to keep the margins clean so non-T8 sequences aren't disturbed.

I'm checking how separable the positional embeddings are, since I'd need to pick out position 2 and the output positions cleanly. I'm also weighing whether the ρ vector at the input positions would leak into the attention keys and disturb the output positions' lookups in every head, so I'm looking at whether its key projection can be zeroed while keeping its query effect intact.

Still weighing whether to put the signal in a dedicated vector at every output position, since a shared direction would let the keys of that vector leak into every head's lookups.

I'm thinking about using the layer-1 attention to pick out position 2 by its own positional embedding: if the query beacon is aligned with what pos_emb[2] contributes to the key, then scores should favor that position over the others.

I'm splitting the remaining choice: a dual vector Q could make the position-2 key dominate, provided the token and attention-output contributions to the keys are kept orthogonal to it. With 64 dimensions, the 19 position constraints leave room to also clear out most of the token-embedding directions.

I'm checking whether position 2 can be singled out without needing a dedicated expert, but the layer-0 residual there doesn't distinguish it. I'm also weighing whether writing the signal at every input position would leak into the keys and disturb the output positions' lookups in every head.

Letting E0 write one shared vector ρ at every position from 2 to 17 looks promising, because a constant key shift across those positions leaves the attention split among them unchanged. Only the weight on BOS and the tag moves. The value side picks up a constant offset in each head's output, which is harmless for the expert I'm designing, though it does reach the layer-1 router at the output positions.

I'm weighing whether a constant expert works: if E0 outputs the same vector at every position from 2 to 17, the attention among those positions stays balanced and only the weight on BOS and the tag shifts. That would make the routing simple, though I still need a way to single out position 2 for the key beacon.

I'm weighing a different way to single out position 2: a ReLU unit in E0 that reads the positional embedding directly, so that it fires only where pos_emb[2] is present.

I'm working out whether a single extra vector d could pick out position 2 in the first layer while staying orthogonal to the token embeddings and the positional constraints for every other position. That gives 70 constraints in 256 dimensions, so a minimum-norm solution exists. The remaining question is how much the attention-output contribution leaks into d's response.

I'm checking whether the attention outputs leak position-embedding noise into the constraints on d, and planning to measure that empirically rather than rely on the weight-level design alone. For the value side, I'm thinking about having E0 at position 2 compute the letter signal, since the raw residual there mixes in positional and attention terms.

I'm now thinking about writing the value of position 2's token into a direction that encodes the letter, by using ReLU units that fire only when the position-2 signal is present. The open worry is that whatever direction carries this letter would also change the keys, so every head's attention to position 2 would start depending on the letter.

I'm checking whether the nearly singular directions of the key matrices could let a shift toward position 2 stay hidden from the other heads, since a full cancellation is impossible when Wk is invertible.

I'm looking at how small the singular values of the layer-1 key matrices are, since a vector μ that lies along the weakest directions would barely change any key at position 2. Its value projection could still be large, which would let position 2 carry the letter without shifting attention in other heads.

I'm picking the bias vector μ from the directions where the layer-1 key matrix is weakest, so it barely moves any key while still carrying a large value for the head that reads position 2. For the output positions, I want ρ to set the query of the target head and disturb the other heads and the router as little as possible.

I'm weighing whether the position-2 detector could be built from the attention pattern of a hijacked layer-0 head rather than from E0 alone, since at position 2 that head only sees positions 0 through 2.

I'm weighing whether the layer-0 attention at position 2 can tell it apart from the others. Since it only sees BOS, the tag, and x1 there, that doesn't help. So I'll try detecting position 2 inside E0 instead, using the positional embedding. I want to see how cleanly a direction derived from pos_emb can separate position 2 from the other positions in the sequences I actually care about.

Thinking about the encoding step now: rather than having E1 decode the token identity from the mixed residual, E0 could write a scalar code of each input token at positions 2 through 9. Reading the layer-1 logit margins directly looks unreliable because the logits aren't linear in the token identity.

I'm encoding position-2 info via a shared direction μ chosen so its key footprint is tiny in layer 1 but its value lands strongly in the head that reads position 2. The copy heads would then carry each input token's code along that same direction, and the two sources could be separated at readout.

I'm settling on a linear encoding: the residual at each input position gets mapped so that a token's letter code lands in a direction μ, with the positional part and other tokens mapped to zero.

I'm weighing whether to skip the encoding step in layer 0 altogether: the copy heads at the output positions already carry each input token's embedding, so I could read the token identity from their attention output in layer 1 instead.

Checking whether the scaled code keeps the key perturbation small enough, since the bottom-singular directions still leak a little through the attention scores.

I'm weighing whether a coarse code with a large step per letter could survive the noise, since the key perturbation grows with the code's magnitude and the attention scores would start to shift.

I'm thinking about whether the layer-1 copy heads can carry each input token's code along with the position-2 code, by giving both the same direction but routing them to different heads. Then I'd have to decide whether to write codes at every input position, since output positions also hold letters and the copy heads might pick those up too. I'll measure how much the key perturbation matters before committing to that.

I'm settling on a simpler scheme: E0 writes a code of its own token at every letter position, and position 2 gets an extra beacon so head h* can lock onto it. At the output positions, the copy heads would then carry b along one direction and h* would carry a along another, so the two readouts can be separated.

I'm checking whether the residual readout can separate the two codes: the copy heads would each contribute a third of x_j's code, while the sharpest layer-1 head alone could carry it cleanly. I'm weighing whether to restrict the readout to that one head, since the other heads only partially attend x_j at some positions.

I'm checking the layer-0 copy heads as an alternative, since their attention at the output positions might be sharper than the layer-1 heads I was relying on.

Layer-0 attention from the output positions looks like the cleaner route here, since those heads just carry the token embeddings without other mixing. The catch is that attention leaks a few percent onto neighboring tokens, so any scalar code will pick up noise.

I'm thinking about replacing the scalar code with one-hot detection: units that fire only when the attention weight to a given token is high, so leakage onto neighbors stays below threshold. Then I could rebuild a clean scalar from those one-hot units with a two-threshold step per letter, so the amplitude variation doesn't spoil the readout.

I'm thinking about using a layer-0 one-hot detector at each output position, with two thresholds per letter so leakage from neighbouring tokens stays clean. The bit I'm still working out is how x_1 reaches the output positions, since that has to come through the layer-1 hijacked head and the code at position 2 has to be built from its own token.

I'm planning the encoding in layer 0: at the token positions, one-hot detectors would read each letter's identity, and two thresholds per letter would keep leakage from neighboring tokens out of the code. Position 2 would get the token code plus a separate beacon so the layer-1 head can lock onto it.

I'm considering using the layer-0 copy heads, whose attention patterns depend only on token and position embeddings, so the patterns should stay the same across these sequences apart from the tag position.

Checking whether layer-0 head 0 at position 10 could carry x_1 forward, since it attends position 2. The tag position is ruled out because it comes before x_1, so I'm weighing a different route to get a = x_1 into the output position.

I'm checking whether layer-0 head 3 could supply x_{j-1} at position 9+j, which would let me recover a as y_{j-1} minus x_{j-1}, but its attention lands on the wrong position, so that route doesn't work cleanly. That leaves the layer-1 hijack as the only way to get a, and I'm weighing how E1 should combine that signal with b.

I'm thinking about whether layer 1 can do the whole job by itself, since the residual still carries the layer-0 head outputs and E1 could do the one-hot detection on its own. The catch is that a has to arrive cleanly from the attention hijack, and I'm working through how the step units would combine that signal with b.

I'm settling on the layer-0 route: since the expert is a single hidden layer, the code for x_j has to be a clean scalar already in the residual by then, so I'll have E0 build it from one-hot detection at the output positions and do the same for the token at position 2.

I'm checking how the gating would work: the code for the second input needs to be written at every position, and the readout has to stay independent of the direct-written vector, since the attention-routed copy of it is what the other readout depends on.

Checking whether position 2 can be singled out cleanly: a unit keyed on its positional embedding could work, but I'm weighing whether the beacon can avoid firing at the other x positions.

I'm checking the layer-0 attention of heads 1 and 2 at position 2 to see whether they pick up the tag token, since a previous-token pattern there would make a tag-specific signal show up only at that position.



---

I'm weighing a position-based detection approach for κ, but I'm wondering whether I can avoid needing a position-specific key beacon altogether by leaning on the a-code itself. Layer 0 at the x positions looks mostly self- or tag-focused, which isn't clean enough. I'm also considering a way to pick out position 2 in layer 1, where the earlier layer writes a key-beacon-like vector scaled to peak at that position.

I'm considering whether to compute a direction for the position-2 detector from the positional embeddings, checking its response on real sequences, and I'm starting to think the layer-0 flag design comes first, since what the tag embedding does in layer 0 determines what the detector sees. The layer-1 heads matter less than I assumed, because the layer-1 output will be large enough to dominate the logits anyway.

I'm checking which readouts stay clean: the layer-1 head that picks up the position-2 signal has to read its own code without picking up the codes written by the other heads. I'm also working out how to keep κ and ρ from leaking into those readouts, since both are constant across the sequence.

I'm sizing the code scale so the useful readout dominates the natural token content, which means the step per letter index has to be large. The catch is that big codes in the residual also shift the layer-1 keys, so the copy heads get disturbed, but I don't need those heads here, so that's acceptable.

I'm making sure the code-scale term doesn't disturb the hijacked head's attention: if the layer-1 key directions for the codes are zeroed out against that head's key projection, the code variation can't shift its scores.

I'm settling the layer-1 router column so it reads the constant ρ beacon that layer 0 writes at the tag positions, and I'm making it orthogonal to the large varying code directions μ_A and μ_B so the codes can't push the routing around. Non-T8 sequences are what I still need to check.

I'm checking whether the layer-1 output codes would leak into the final logits through the output projection, since large varying codes there would add unwanted logit noise. That means making the code directions orthogonal to the output weights, including the ones that reach the output through the attention heads.

Now I'm checking whether the layer-1 output codes leak into the logits through the output projection, and I'm considering forcing the code directions to zero out against those weights, or having E1 cancel any linear pollution using its knowledge of a and b.

I'm accepting that the 256-dimensional space makes it impractical to zero every pollution path for μ_B, so I'll keep the codes moderate and rely on a large output margin to swamp the residual logit noise from them.

I'm checking how much the readouts can tolerate before the integer bumps start to blur, and I'm turning to the embedding-level design for the letter codes, where I want a direction that reads the letter index straight off each token.

I'm weighing a direct linear readout, since the dual vectors would give Σ c·x_c = a plus some noise, which could skip the step functions altogether.

I'm now checking the attended-token readout: the heads that attend to the earlier letter at each output position should write that letter's code, and I'm trying dual vectors that separate the letters while ignoring the output token's own contribution.

I'm solving for dual vectors per head, so each letter's projection through heads 1 and 2 reads off its index while staying orthogonal to the own-token and positional directions.

I'm checking the head-0 and head-3 value leakage on the letter readouts, and the constraint count is getting tight against the 256-dimensional space, so I'm narrowing the dual constraints to letter tokens only.

Checking whether layer 0 head 3 or head 0 is a better carrier for the T8 flag, since those two heads are free of the copy duty.

I'm checking where the T8 flag can come from at the output positions, since head 0 in layer 0 doesn't attend to the tag token there, so I'll need to hijack a layer-0 head with a large key so it reads the tag at every position.

I'm making the tag embedding's key and value contributions point the right way: it should keep the copy heads' attention to the tag the same as for T0, but steer the hijacked layer-0 head toward the flag.

I'm considering whether to drop the tag embedding entirely and just use the ordinary token embedding, since the choice of tag token seems to make no real difference to the design.

I'm considering whether a larger design could handle the position-2 detection too, using a dual vector for the position embedding at layer 0, kept orthogonal to the token and value directions. I'm also wondering whether the layer-1 query beacon should be written as a constant at every tag-flagged position in the first layer's bias.

I'm now setting the layer-1 attention for the head that should pick out position 2: the query comes from the constant ρ beacon, and the key comes from the κ vector scaled by the position-2 detector, so position 2 should score clearly above the other positions.

I'm trying to keep the layer-1 query and key scores separated, so I'm sizing Q to be moderate and K to be very large, which should push position 2's score well above the natural spread from the other keys.

I'm sizing the query and key so that position 2's attention score clearly beats the other positions, with the key term dominating the comparison. I'm also estimating what the value read from position 2 will look like.

I'm working out how the layer-1 value read from position 2 stays clean: the readout for a has to be orthogonal to the constant contributions from κ and ρ through that head, so they don't pollute the signal.

I'm making sure the orthogonality constraints cover every head, so the readout for a and b stays clean of the constant contributions from κ and ρ, along with the codes themselves.

I'm checking that the readout directions for a and b stay orthogonal to the constant contributions from the κ and ρ codes across every head's value path, plus the fixed biases, so the only remaining noise is natural variation from the embeddings.

I'm sizing the layer-1 router column for E1 so it fires on the T8 flag: using the constant ρ direction, scaled so the T8 case gets a large boost while non-T8 inputs stay small.

I'm checking what the router column's scale does to the other experts: with ρ this large, the other columns pick up big contributions on T8 inputs, so they could compete with E1's boost.

I'm now sizing the layer-0 router column for E0 so it fires on the flag F, with a bias set so non-flagged inputs stay below threshold. I still need to check whether F also leaks into the T8 case in a way that competes with the boost.

I'm checking whether the tag position picks up the flag and routes to E0 as well, and whether ρ showing up there disturbs the layer-1 keys. I also need to make sure E0's routing bias bans the other tags from using that slot.

I'm weighing whether to check each candidate expert's removal on a much larger sample, since 60 samples isn't enough to trust that the other tags keep their outputs. I also want to see how the softmax renormalization shifts the gate values once a router column is banned.

I'm going to test which candidate experts can be removed by checking each one's accuracy over 300 samples per tag and counting how many generated outputs change from the original.



---

I'm settling on L0 E0=5 and picking an L1 expert from 1, 4, 8, 9, or 10. I want to run a larger evaluation of 1000 samples per tag across layers 0 to 5 and the L1 candidates, to find the one with the smallest margin effects.



---

The sandbox has been reset, so everything needs redefining. Generation is slow because it runs a forward pass per position, so I'll write a faster batched forward and generate in numpy for testing. I'll check it against the official functions at the end, on limited inputs.



---

I'm checking the indices: the BOS, tag, and x tokens sit at positions 0 through 9 with SEP at 10, so the y tokens occupy 11 through 18. A prediction at position p targets p+1, which means the loop should run over 10 to 17 rather than 9 to 16 as I had it. The task spec says the same thing, so I'll fix the range to match.

The official generate loop is also written as range(L+2, 2L+2), which works out to positions 10 through 17, matching the fix I just made.



---

I'm rechecking my position indexing: x_j sits at position 1+j, so x1 is at position 2 and the SEP token is at position 10. That means position 10 is the one predicting y_1, and position 9 corresponds to x_8. In my attention printout, row 1 (position 10, the SEP) attends to position 2 (x1), which matches what I worked out earlier. Now I'm moving on to the removal step.

Now I'm finishing the removal check.



---

I'm estimating the runtime: about 384 forward passes on batch-1000 inputs, with roughly 0.3 seconds each, which comes to around 115 seconds. I'm wondering whether the MoE loop or the einsum over the attention dimensions is the bottleneck.

I'm considering whether numpy's einsum on the attention scores is slow without BLAS, so I'll time a single pass first. I also need to redefine the functions, and I'm going to drop to n=300 and swap the einsum for matmul.



---

The full forward pass is taking 1.5 seconds for a batch of 300, which is slower than I'd expect for those float32 matmuls. I suspect the MoE routing loop with boolean masks is the culprit, so I'll profile to see which part is actually taking the time.



---

I'm reshaping the 3D matrix multiply into 2D, since the 3D version is what's running slowly.



---

It's even slower now, around 10 seconds, which is odd. Maybe the machine is slow or the threads are getting in each other's way, so I'll time the individual components.



---

The timings look noisy: the embedding step at 0.47s and the softmax at 0.14s over about 433k elements seem slow, so the machine is probably contended or throttled. I'll keep the evaluation sizes modest to avoid timeouts and retime the full forward pass.



---

I'm checking the speed math: one forward pass is about 0.9 seconds, so generating eight tokens per tag takes roughly 7 seconds. To speed things up, I'm switching to teacher-forced checks, since when the model is right, greedy generation matches teacher forcing.

Next I'm running the removal checks the same way, with teacher forcing on 300 examples per tag and the base outputs as the target sequence.



---

I'm checking the T5 error at position 300: with teacher forcing on correct targets, the base model also has errors. For the regression comparison I want to compare against the base, so I'll restrict the set to examples the base gets right under teacher forcing and look at the minimum margins there, running the removal analysis in pieces.



---

I'm removing layer 0, element 5, and checking the effect: one T1 example now gets misclassified, with its margin dropping to 0.09 from the base, and one T5 example flips, though it may actually be a fix since it was previously wrong. T1 looks fragile, so I want to check layer 0 candidates 3, 6, and 9 next.



---

I'm weighing whether to drop the layer-0 expert, since removing it seems to disturb something every time. Keeping its 256 hidden units isn't an option because there are no spare units. So I'm looking at what that expert actually supplies at position 2: the a-code, the key beacon κ, and the query beacon ρ.

I'm checking whether layer 1 can lean on what layer 0 already gives each position, so the separate layer-0 expert might not be needed. If the attention head that the hijack uses ends up acting as the query beacon, then the constraints on the delta vector would fix it completely, and I'd lose the freedom to shape it.

I'm reconsidering the whole design without the layer-0 expert, since repurposing it always disturbs something. The layer-0 hijack could set a tag-specific vector on every position, but layer 1 then only gets noisy, nonlinear readouts of the letter codes from natural token embeddings, which makes a clean (a+b) mod 26 hard. Maybe the token embeddings themselves need to carry the clean codes instead.

I'm considering whether a direction in the token embeddings could carry the clean letter codes, but any change there would reach every tag through the residual stream. Making it invisible to the rest of the network would need an exact null space, and a near-null perturbation would just amplify noise along with the signal, so that route doesn't look viable.

I'm considering keeping the layer-0 expert design but sharing it, so it handles the T8 cases alongside its original role. I could look for units in some layer-0 expert that can be removed without much harm. Expert 5 looks like a candidate: removing it only flips one T1 example with a tight margin, and it also fixes one T5 case. Since grading is on fresh samples, that single borderline T1 change may matter less than it first seems.

I'm weighing whether to gate the layer-0 expert's new units so they only fire on the T8 flag, with the original units silenced there. The worry is that leftover garbage from the original units could still drown out the clean codes, but the codes can be scaled up to keep it small. That still leaves the problem of finding enough hidden units for the new functions.

I'm checking whether the layer-0 expert's units could be reallocated, and whether removing one expert would only cost a single borderline example. Without any layer-0 expert, the only remaining lever at that layer is the tag token embedding.

I'm considering whether the layer-1 expert could get b without a scalar code: a hidden unit per (b-letter, threshold) pair would fit the bumps for a shifted by each c, but that's roughly 26 × 27 ≈ 700 units, far more than one expert holds.

Trying alternatives to the layer-1 sum: a per-pair bump design needs far too many units, so I'm looking at whether the attention heads or a pairwise lookup could do the addition without relying on E1's hidden layer.

I'm checking how the hidden attention readout would carry each letter's code, since the residual at each position mixes token, position, and earlier layer outputs in ways that are hard to separate linearly.

I'm considering a different route: if the tag's token embedding makes every layer-0 head attend to the tag, the attention output would be the same constant at every position, so layer 0 would carry no context. Then the layer-0 MoE output would depend only on the token and its position, giving a fixed lookup table that layer 1 could read.

I'm considering a different route where all layer-0 heads attend to the tag, so the attention output becomes a constant and layer 0 carries only token and position information. That would turn the layer-0 MoE output into a fixed lookup over letters and positions, which layer 1 could read. But fitting readouts to that table would mean solving a linear system over activations, which I'd rather avoid.

I'm checking whether a large constant flag at layer 0 could make the routed expert's output effectively linear in the token and position embeddings. If the flag dominates the pre-activations, each unit's on/off pattern gets fixed, which would leave a clean linear readout to work with.

I'm considering a variant where the tag drives every layer-0 head to attend to it, so attention contributes the same constant everywhere and layer 0 carries no context. If that constant is large enough to fix which units of the routed expert are active, its output would reduce to a linear function of the token and position embeddings, which would make the layer-1 readouts derivable from the weights alone.

I'm reasoning that the tag embedding could be made large enough that every layer-0 head attends to it and returns the same value at each position. The open question is whether the query-key scores still favor the tag for every token and position, so I'd need to pick the key direction so the tag wins in all cases.

I'm checking whether some direction u works as a key for every relevant query, so the tag wins attention for all tokens and positions. The plan is to set the tag's key projections to scaled versions of those directions for all four heads at once.

I'm working out how to fix the layer-0 expert's routing: with the tag's huge constant, the router will pick some expert e* by default, and I'm wondering whether I can steer that choice by editing a router column.

I'm checking whether the layer-0 expert's output becomes linear once the tag's huge constant dominates its input, since then the activation pattern would be fixed by that constant and the expert's contribution would reduce to a matrix acting on the token and position embeddings.

I'm working through the layer-1 heads now: one needs to pull from position 2, another from position 1+j, and I still have to set the queries at output position 9+j so they find those sources.

I'm working out how the huge constant in the query part of layer 1's attention makes each head's attention depend sharply on each position's token and index, so the choice of source becomes a fixed, scaled preference over (token, position) pairs.

I'm considering whether to keep a layer-0 expert and repurpose it, accepting some harm. Hijacking every layer-0 head to fix the routing would make layer 1's attention depend on a huge constant, which degenerates into a fixed preference over tokens rather than the positions I need. So I'm leaning toward a single hijacked head and picking the expert whose rerouted positions cause the least damage, then measuring that loss on a larger sample.

I'm considering keeping E0's original units and squeezing in the T8-specific behavior by sacrificing the least important units, since removing a whole expert already changes routing for only a handful of positions.

I'm weighing a cleaner option: keep E0's original units and repurpose a removable expert instead. The plan is to gate the new behavior on a flag direction in the router, so non-T8 positions keep their current routing and the new units stay silent for them. I'll apply the same idea to layer 1 by fully repurposing expert 10, since removing it flips no routes.

I'm considering keeping the layer-0 expert's original units and dropping the ones with the least weight-based impact, since removing whole experts already flips only a handful of routes. Picking units by their weight norms looks fine, but I still need to check how much regression accuracy that removal costs.

I'm thinking about whether the layer-0 removal flips are just borderline cases. Even a small router change could move a few T1 examples, and the minimum margin is only 0.09. Ideally non-T8 inputs would be unaffected, but the flag-reading router term will nudge their logits slightly, so I'm considering a ReLU-based gate instead.

I'm checking how much the router's flag term perturbs non-T8 positions: the added component gives a natural shift of about 0.04, which is small. If I scale the flag direction up to around 10^4, that shift should shrink to almost nothing.

I'm worried that the tag's constant in the residual would also reach layer 1's queries, where it would dominate attention scores and push every head toward whatever positions happen to score highest on content rather than the ones I need. Since there's no way to make that term orthogonal to the layer-1 query weights, this route looks degenerate. I'll need to try another way of steering the routing.

I'm thinking that the tag's huge constant could also be canceled by the layer-0 expert itself, so its output subtracts the flag direction and the residual is left nearly clean on T8 positions. The router would need the flag term to be strong enough to select that expert, and the leftover after gating would be tiny. What I still need to check is which other heads also attend to the tag and carry the large e8 value, since that could spread the signal elsewhere.

I'm checking the other heads now: since the tag's value vector is set to zero everywhere except head 0, the remaining heads can still attend to the tag position, but they'd pull in nothing useful from it, so their attention there is harmless as long as their values stay natural.

I'm considering keeping e8 close to the tag's token embedding with a small correction, since a fully free choice would make the tag's value contribution in the other heads blow up, so I'm looking at how much latitude the remaining constraints really leave.

I'm wondering whether a moderate flag direction would work: if its norm is about the size of the natural activations, the router shift on ordinary positions could stay small, but the margin for routing the tagged positions gets tighter.

I'm checking whether the layer-0 flag-gating can stay accurate given the router perturbation on ordinary positions, which might be around 1 or more and is too large to ignore. The trade-off is that a strong enough flag term to select the expert on tagged positions also nudges non-tagged ones, so I'd need to measure that shift on real data. Repurposing layer-0 entirely might avoid this, though it gives up the original function.

Since the layer-0 expert's original units can't be kept, the remaining option is to ban that expert outright for non-tagged inputs and rely on a flag term large enough to make it win only on tagged positions. That requires the flag's magnitude to be big compared with the natural activations, so I'm checking roughly how large the layer-0 hidden states and attention outputs get.

I'm working out how to constrain the added vector δ so it sets the head-0 key at the tag position while leaving the other copy heads' keys untouched. I'm also weighing whether their value contributions from δ can be cancelled, since each fixed term would otherwise add a constant offset.

I'm checking how the other heads interact with the flag: the added router component should only read the flag on T8 positions, so I need to keep the extra value terms in the other heads from leaking into the router's readout.

I'm considering scaling up the free part of the added vector so that the tag's value in head 0 grows large, while the other heads' key constraints stay fixed.

I'm checking whether the tag's value can be pushed into heads 1 and 2 without contaminating them, but a null-space count shows there aren't enough free dimensions to zero both the key and value constraints. So I'm looking at which other heads attend to the tag position and whether their contribution can be orthogonalized away.

I'm considering whether to hijack head 1 or 2 instead of head 0, since a hijacked head attends to the tag everywhere and its value from the tag would leak into the other heads.

I'm considering whether to hijack the copy heads' role instead, since the constraints on δ make every route to a large flag value distort the other heads' keys or values. Rather than forcing the tag through head 0, I'd compute the needed bit at the output positions some other way, keeping E0's own-token code clean from its own embedding.

I'm considering whether layer 1's heads can still copy the x positions the way they do in the original setup, so the b-code written there reaches the output positions. Leakage of a few percent could add up to a noticeable error, so I'm weighing whether reading through the layer-0 copy heads would be more reliable.

I'm going to check the typical sizes of the layer-0 hidden states, since the flag strength I'd need depends on how large the natural activations get.



---

I'm estimating the natural norm of the hidden state at layer 0, around 15 to 20. The router's flag projection on natural inputs should be small, about 1.2 if it's random, so I'll measure it for the candidate direction later. With a flag magnitude near 100 and a threshold of 50, natural projections stay around ±5, which leaves a wide margin, so a magnitude of about 100 looks sufficient. I'm also starting to write out the flag as a product of the value and output weights at that layer.

I'm checking whether the hijacked head at layer 0 can carry the route selection too, so the separate flag might not be needed. The difficulty is that a large δ to hijack head h0's keys would also inflate the e8 residual and leak into other heads, so I need δ that hits the key target while keeping side effects small.

I'm going to take the mean query direction for head h0 and check its smallest projection over all token and position combinations, which tells me how big the key vector needs to be. From there I can work out the magnitude of the δ update. I'll also look at heads 0 and 3 to pick one that isn't a copy head, then compute the query sets per token and position.



---

I'm noting that the mean direction alone doesn't ensure every example lands on the positive side, so I'm considering a max-margin style formulation through the origin. That would be an optimization over design constraints rather than fitting to example data, which feels borderline but arguably fine. I'm leaning toward a simpler heuristic instead, like averaging normalized vectors, possibly with a bias term included.

I'm thinking about using a bias term in the vector, maybe taking the normalized version of a bias-adjusted vector as the direction, and I want to test a few heuristics like that. I also want to restrict the positions considered to the letter tokens from 2 to 17, plus the separator at position 10.



---

I'm checking the minimum values, which are around 0.2, and the score would need a very large λ to work, which would make the key norm huge. That isn't workable, so I'm looking for a better choice of u that maximizes the minimum margin, perhaps using the token-specific part of the queries alongside the position part and bias.

I'm checking how much tag attention shows up at layer 0 for the output positions, which turns out to be weak, since position 10 only reaches 0.74 in one head and the rest stay near zero. Layer 1 can recover the tag at later positions, so layer-0 routing there isn't reliable. I'm now asking whether E0 is still needed at output positions, given that it does matter at position 2 for the a-code.

I'm weighing whether to compute the b-code at the input positions instead, since those already pick up some of the tag, though position 8 hardly attends to it at all. I'm also considering whether an expert could run unconditionally at layer 0, but top-1 routing rules that out.

I'm now wondering whether layer 1 could carry the tag-specific signal instead, since output positions there can attend back to the tag position. The catch is that layer-1 routing would also need the flag at those positions, and it's unclear whether the residual stream there still carries enough tag information to make that work.

I'm going to try a stronger hijack, aiming for a large tag attention in head 0 at every position rather than accepting the weak natural signal, and I'll check whether a moderate key magnitude can still give enough margin.

I'm weighing whether a weights-only design direction can satisfy the margin constraints without fitting to example activations, and settling on choosing u directly from the weight geometry rather than a least-squares or pseudo-inverse fit.

I'm questioning whether the weight-derived query vectors can serve as a constraint without counting as fitting to example data, and I'm deciding they can. Then I'm considering a cleaner route: hijacking the layer-0 key so every position attends the tag strongly, which would give a flag at all positions. On that route, the repurposed expert would compute the own-token code, a position-2 indicator, and the output-position b-code from heads that stay unchanged, while κ, the a-code, and ρ get written where needed.

I'm going to check how large the key change has to be. If the best direction only reaches a minimum dot product of about 2, the needed magnitude comes out near 50, so the change to the key weights is going to be large.

I'm estimating how large the key change must be, and the resulting weight changes would be big, around 50 to 100, which would also add contamination along fixed readout directions. That contamination is linear, so I could cancel it in E0's output by reading those directions and subtracting them.

I'm settling on a design where the hijacked key makes the tag dominate attention everywhere, so E0 can cancel the resulting linear contamination by reading the fixed readout directions. Then the layer-1 routing and readouts can rely on the codes I write, and I'll take it one step at a time.

I'm now considering whether the tag position itself is a problem, since its residual carries the large hijacked key change directly and not only through attention. That could let me steer layer-1 attention toward it, so I'm checking whether E0 can handle the contamination there too.

I'm settling on cancelling the contamination directly: E0 can read the tag-related directions linearly and subtract them, with two units per direction, so I'm planning that for the tag position as well.

I'm checking whether the residual leftovers from cancelling the contamination stay at natural scale, since the duals for each direction are tiny and the noise from the natural stream should be small after scaling.

I'm weighing whether to keep the layer-1 hijack or find a simpler way to deliver the a-code, since no layer-0 head can single out position 2.

I'm planning the layer-1 readouts now, starting with the a-code, which I'll read out through the hijacked head h* and the c-contamination from the other heads.

Now I'm sizing the scales for the a-code and b-code readouts, so each one can be read cleanly from its head.

I'm keeping the b-code's footprint on the layer-1 queries and keys small: its query contribution in h* should stay orthogonal to the key direction, and its key contribution should be zeroed in that head as well, so output positions don't pull attention toward each other.

I'm now fixing the layer-1 router so that the E1 column is clean: the codes for a and b should be orthogonal to the router weights, and so should ρ against the other columns. That keeps E1's margin from being eroded by the other experts' logits.

I'm setting the E1 router bias to about negative β over two, and I'm checking that the E0 column handles the tag flag. The output logits are now dominated by the codes and the contamination terms, so I'm weighing whether to force the codes orthogonal to the output weights or simply scale E1's output so it wins by a wide margin.

I'm setting up the readouts for the second expert: bump functions over the readout values, with a few hidden units per integer offset, and the output weights set so the correct logit dominates.

I'm working out how the a-code gets delivered at the output positions: it has to come through the hijacked head, and the attention weight there needs to be close to one, or the readout error grows. I also notice that E0 would need to write the a-code at every letter position, not just the tag.

I'm settling on a dual vector for the position-2 detector, one that reads the position embedding for position 2 and is orthogonal to the token embeddings and the designed directions, then checking how much natural attention noise could leak into it.

I'm weighing a position-2 detector built from the position embedding, orthogonal to the token embeddings and the designed directions. The natural attention outputs could also add noise, so I'm considering whether to orthogonalize against those too, which would make the constraint set large. Testing the leftover noise empirically with fewer constraints may be the more practical route.

I'm settling on detecting position 2 inside E0 with a dual vector over the position embedding, rather than relying on the query side, since the key contributions from layer-0 attention and the experts make that path messy.

I'm going back to the idea of detecting position 2 through the hijacked head, but that would make the routing messier than it needs to be. Instead I'll keep the earlier plan: put ρ directly into E0's output rather than relying on F, and use a dual vector over the position embedding to pick out position 2. That leaves the key κ to be fixed after the other constraints are settled.

I'm working out the minimum-norm key κ that gives the desired head-h* key, and I'm checking whether choosing the key direction along the top singular directions of Wk keeps that norm small. I'm also noting that κ will show up as contamination in the other heads that attend to position 2, which the E1 readouts will need to absorb.

I'm settling on e8 as the tag embedding plus a small δ, keeping the tag's keys in heads 1 and 2 at their natural values. I'm also weighing h0 = 3 or 0 against the other choices, and I'm running a quick optimal-margin check for each head to see which gives the largest gap.

I'm now using a margin-maximizing direction for the query: the best u is the min-norm point in the convex hull of the query vectors, which I'd find with Gilbert's algorithm, and its norm gives the margin.



---

I'm working out the attention score needed for head 3, which comes to about 84 for the key norm given a margin of 1.9 and a boost of 20. I'm also checking whether the natural scores of other positions could compete with that, and I want to see what the actual numbers need to be. I'm now wondering whether every position needs to be hijacked, or only the ones where E0 has to act, such as position 1.

I'm working out which positions really need routing to E0: the tag, the a-code and b-code positions, and positions 3 to 9, since leaving those to natural experts would let the δ contamination blow up their activations and disturb layer-1 attention. So I'm planning to route all the T8 positions to E0. I'm also setting up δ for the e8 embedding, defining it so the head-3 key picks up K0 while the other heads' keys stay as they are, and I'm still deciding whether head 0's key should change.

I'm checking the min-norm δ that satisfies the head 1, 2 and 3 constraints, with head 0 also held fixed, and seeing how large its norm comes out.



---

I'm weighing whether hijacking only head 3 is enough, since its value contribution is only around 40 even though the delta is 138. I'm also wondering if head 0 could be affecting attention or avoidance on the tag, while heads 0 through 2 show contamination near 40 to 48. Hijacking all four heads would knock out the layer-0 copy heads, so I'd need the b-code to come from somewhere else.

I'm considering hijacking heads 0 and 3 together, which would leave contamination only in heads 1 and 2. Those two rarely attend the tag at output positions, and where they do attend it at the input positions, the shared embedding term cancels it anyway. So contamination looks manageable, and the real question is how to handle the effect on head 0's attention.

I'm settling on a projection-based cancellation, where the error-correcting unit reads the residual along the span of the contaminated head directions and subtracts it, at a cost of two ReLU units per basis vector. Natural components along those directions get removed too, which I'm treating as acceptable. Head 3's value contribution is about 40, so the router's readout of that direction would need to scale its weight by the inverse squared norm to recover the right magnitude.

I'm checking the magnitudes: with head 3's value at about 40, the readout of the natural component along that direction is roughly 0.075β, so a bias of -β/2 leaves a large margin. I also note that the projections of the contaminated directions onto the router vector are orthogonal to the head 0, 1, and 2 contamination directions, so those don't interfere. Next I'll start on the E0 computation for the input at the T8 position.

I'm now laying out the E0 input at the T8 position as the sum of the token and position embeddings, the head 3 contamination, the head 0 to 2 contamination terms, and the natural attention outputs. Next I'll set up the letter-detection units, each reading its own token direction while staying orthogonal to the position embeddings and the contaminated directions.

I'm writing out the E0 unit that reads the letter identity from the residual, keeping it orthogonal to the position and contamination directions, and spreading that across 52 units. Then I'm turning to the second set of units, which pull the attended letter value out of heads 1 and 2.

I'm working out how the E0 unit for each letter reads its own token direction, keeping it orthogonal to the position and contamination directions. Then I'm checking the constraint count and noting that the attended-letter units will also fire at input positions, so their readouts need to be orthogonalized against the b-code direction.

Next I'm laying out the cancellation unit: I'll read the coefficients along the four contaminated directions (heads 0 through 3) with dual vectors, keeping them orthogonal to the token and position embeddings, so the readout can be subtracted out.

Still laying out the cancellation unit: I'll read the residual along the five-dimensional dual set (δ and the three contamination directions plus F) and subtract those components back out.

I'm sizing the E0 gate at roughly 1 and noting that the designed outputs scale with it, so small deviations are tolerable. I'm moving on to the residual at T8 positions, which is the natural token and position content plus the letter and b-code contributions and the position-2 and constant terms. Next I'm turning to layer 1, where I'm choosing the query and key vectors for the head that will do the lookup.

I'm settling the layer-1 setup now: the query vector ρ is chosen so that it produces the target query in head h* while not matching any keys in that head, and the key vector κ is chosen to match the target key for that head while staying out of the other heads.

I'm choosing the layer-1 query and key vectors so that head h* attends correctly, and I want μ_A to keep zero dot product with both Wk and Wq of h*. That leaves a 116-dimensional space, and I'll pick μ_A as the direction that maximizes the norm of μ Wv Wo for that head.

I'm picking μ_B from the same null space, keeping it orthogonal to μ_A, and making sure the layer-1 keys at output positions stay neutral for the head that does the lookup.

I'm setting the layer-1 expert's router to read the residual through the ρ direction, scaled so a bias of -β/2 separates the cases. Then I'm building the bump units that turn the summed signal into one-hot outputs over the 52 slots, using differences of shifted relu terms.

I'm finishing the bump-unit setup for the expert's output: each class's logit is assembled from the relu terms centered at its neighboring values, with the letter mapping applied to the S index.

I'm checking the bump units by hand: a bump at S=c gives 1, and its neighbors give 0, so the construction holds. Next I'm building the output direction for each letter from the pseudo-inverse of the output weights, so the logits come out close to a one-hot.

I'm setting the r_a readout to pick up the 1/s_A component along the μ_A value path of head h*, and zeroing it against κ and ρ through the other heads, the direct μ_A and μ_B terms, and the biases. That is roughly 22 constraints, and I'm also starting on r_b in the same way.

I'm now setting the layer-1 expert's router to read the residual, with a bias of -β/2 to separate the cases, and making sure the router direction stays orthogonal to the μ vectors.

I'm considering whether the big logit pollution from the code direction can be avoided by making the output weights orthogonal to it, or whether a very large scale factor on the letter logits is simpler.

I'm checking whether head 0's altered key will pull attention from every position toward the tag, since the heads 1 and 2 lookup otherwise matches the pattern at T0.

I'm setting the E0 router so it reads the dual direction of the F feature, keeping it orthogonal to the head-contamination and position directions, with a bias of -β0/2. That way the expert stays silent on every position except the T8 ones.

I'm weighing whether to keep expert 5 or expert 9 out of the routing, since removing either one flips a small number of T1 cases. Keeping the original column and adding the new one would force me to sacrifice 116 existing units, so a full repurpose is the cleaner path. Before deciding, I'll check how each expert's removal affects a larger set of T1 samples and all tags.

I'm going to measure baseline accuracy on 1000 T1 samples first, then compare against the accuracy with experts 5 and 9 removed, since both removals seem to cost a few tenths of a percent.



---

The run came back quicker than before at 0.85s for three 900-sample batches, so machine speed is clearly fluctuating. Base T1 and removal both hold at 1.0 on the 900 set, and the earlier flip looks like an isolated case. A broader L0-5 removal check on 2000 samples per tag can wait. I'm moving on to the setup: expert 5 in layer 0 and expert 10 in layer 1 for removal, with zero flips expected, and head 3 in layer 0 as the hijack target.

I'm settling on head 2 in layer 1 as the target, since it's a reasonable pick with strong value-output weights. Next I'll set up the first step: shifting the token embedding for T0 so that head 3 in layer 0 attends to the tag, and checking that the other heads stay as they were.



---

I've confirmed the token-8 outputs are letters, and head 3 is hijacked as expected while head 0 attends heavily to the tag. Next I'm computing the layer-0 contamination vectors for each head, with the fourth one being the feed-forward part, then adding the natural T0 component of the tag.

I'm now listing the input sources for layer-0 head outputs, including the natural tag value contributions for heads 0 and 3 as fixed constraint vectors. That gives roughly 359 sources against 256 dimensions, so I can't make every readout orthogonal to all of them and will prioritize the important ones, treating the rest as noise. For each letter detector, I want it to read its own token embedding with a constant response and be blind to positional embeddings.

I'm settling on a cutoff of whichever constraints matter most, since the full set of sources exceeds the 256 dimensions available. Then I'll test the detector by computing its activation on the T8 data and checking how cleanly the letters separate.



---

The largest noise is somewhere other than the main term, and the tag position looks like the likely culprit, since it carries δ directly and its d·δ part isn't bounded. I'll break the bound down position by position to find it.



---

I've confirmed the positions past the second are clean, with the other values staying low and the own values high, and the threshold steps land at 0.4 and 0.6. Position one is the messy one, since the tag embedding is coming from the old random vector rather than the modified one, so I need to switch the constraints over to the new embedding and fold δ into the orthogonality set.

Next I'm checking the attended-token detector: the e_c dot product with the value-output projection should come out to 0.5δ for heads one and two, restricted to letter tokens. I also want it orthogonal to the other embeddings and biases in that projection, and I'm wondering whether the remaining heads need to be covered too, so I'll try that out.



---

I'm checking whether the earlier calculation still holds, since the token embedding was already the new one. The output positions are separated by a gap that's fairly tight, so I'm weighing whether a threshold between 0.4 and 0.55 holds up across the full test set.

I'm wondering whether reading from just one head would be sharper than using both, so I'm going to compare the attention distributions for heads 1 alone, 2 alone, and both together across all 300 samples. Head 1 and head 2 look similar on the output positions, but the constraint's norm is large enough that it may be amplifying noise, so I'm weighing that trade-off too.



---

The 12_full version is still the best so far, but the margin is thin: the strongest wrong-letter response peaks at 0.358 while the correct target bottoms out at 0.605. Over 8000 per-position samples, those tails could overlap. The likely culprit is attention leakage, since a head putting 0.3 on another letter would show up as a 0.3 reading for that letter. A threshold near 0.48 to force a one-hot read might clean that up.

I'm weighing whether the threshold-based step is too fragile, since inputs landing between 0.42 and 0.54 would yield partial one-hot codes. I'm also considering a layer-1 head that attends to other positions, but its leakage would add a larger error, so that path looks worse. The attention sharpness bottoms out near 0.6, which might be acceptable, so I plan to check it empirically with more samples.

I'm checking whether the margin holds by running more samples at the end. A threshold around 0.48 should work if the target stays above 0.55 and the others stay below 0.42. I'm also turning to a position-2 detector, built from the position-encoding direction.



---

I'm settling on extra=True since the other options all score at or below 0.006 while pos2 stays at 0.955 or higher. For the contamination readouts, I'm building a dual set of functionals that should give g_i·v_j = δ_ij, kept orthogonal to the TE, PE, TE@VO0, and PE@VO0 terms, plus bvo0, n_tag, and bo, with the cancellation output written as a weighted sum over those dual readouts.

I'm noting that the n_tag value in head 3 sits near 1 at every position and is only variable in head 0, which I'll accept as roughly natural since T0 has it partly too, so I'm leaving it alone. Next I'm checking the coefficient readout: at position p, the weight on c_h should match α_h(p, tag), and the δ coefficient should be 1 at the tag position and 0 everywhere else.



---

I'm checking the δ coefficient, which has leaked an error of 0.6·|δ| = 83. My guess is the tag position (pos 1), where the residual includes e8 = T0emb + δ, and the TE constraint for TE[11] = e8 with target 0 seems to clash with the δ coefficient of 1.

I'm working out why the TE[11] constraint is inconsistent with the δ coefficient: requiring g·TE[11] = 0 alongside g·δ = 1 forces a compromise in the least-squares fit. Since TE[11] is just e8 itself, I'll drop it from the orthogonality set. The D_own constraints involving TE[11], δ, and TE[3] are consistent, so those stay.



---

Small leftover errors are acceptable here, and the coefficient deviations look fine. Head 2's alpha error of 0.12 at one position is also tolerable. Next I'm working out the layer 1 side and need to pick h* and compute each head's queries.

Next I'm setting up the layer 1 vectors: the two read directions μ_A and μ_B sit in the null space of the head's key and query weights and the router columns, with μ_A chosen to maximize its pass through the value and output weights, and both made orthogonal to W_out. The key and query directions for the head get min-norm solutions, with queries matched to keys.

I'm picking the direction q̂ for the key and query vectors, trying to keep both min-norm solutions small. Rather than guessing, I'll find the direction with the smallest norm by working through the pseudoinverse of the head's key weights.

I'm checking which direction gives the smallest norms for the key and query solutions, using the pseudoinverse of the head's key weights. The plan is to pick the eigenvector with the smallest eigenvalue of the combined projection, so both min-norm solutions stay small. With the score boost targeting about 40, I'm estimating the norms needed: if the key is around 80 and the query around 4, the natural cross-terms stay near 80 after scaling.

I'm checking whether a large |K| and |Q| keep the cross-term boost from cancelling out: with |Q||K| near 640, the natural query contributions stay small while the score boost stays around 55 or more.

I'm choosing a head h* next, then setting up the readout side, and after that I'll put the full construction into a function I can test.



---

I'm settling on h*=0, since it has the highest score at 0.80, and which L1 head gets sacrificed won't change the outcome. Next I'm turning to κ, ρ, and q̂.



---

The error 0.11 check shows the ρ constraint system has 320 columns against 256 rows, so it's overdetermined and can't hold ρ@Wk1 = 0 in full. Since Wk1 is full rank, that would force ρ to zero, so I'm relaxing it to apply only to Wk1_h*, leaving the other Wq columns unconstrained. I'm also writing ρ uniformly at positions ≥1, with E0 at every T8 position.

Uniform ρ at positions 1 through 17 means the key shift stays consistent relative to BOS, so that's fine.



---

I'm working out the magnitudes for κ and ρ: with Kmag at 80 and Qmag at 8, that gives |κ| = 91 and |ρ| = 8. I also want the codes μ_A and μ_B to be orthogonal, with the readouts handling that relation to ρ and κ, and μ_A still has to satisfy a further condition.

I'm checking that μ_A is orthogonal to the query and key weights for the head of interest, which holds. Then I'm laying out the output as a sum over own-token and attended-token codes, plus the κ and ρ terms, and working through how a zero index for 'a' or a separator token still gives a valid code.

I'm adding the remaining constraints for the readout: the other VO heads, the bias terms, and the token and position embeddings, which together come to about 93 orthogonality conditions. I also want r_b orthogonal to μ_A's VO direction, then I'll measure the noise in the S readout and set the router weights through a dual vector ρ̃ satisfying ρ̃·ρ.

Now I'm working out how to use a dual vector ρ̃ for the router weights, orthogonal to the codes and their head images, and checking the gap in the W_out pseudoinverse that maps letter classes to their directions.

I'm setting the router for E0 so that its column is a scaled dual vector of the contamination direction, orthogonal to the other continuation vectors and the token and position embeddings. The logit for T8 should come out near +20 while the rest stay near zero, so the noise from the large contamination vectors doesn't matter.

Still writing the E0 hidden-unit weights for the own-token step...

Still working out the hidden-unit thresholds for the E0 step units, the attention-step window is tight so I'll come back to it.

Still working out the scale factors for the readouts, picking 4 for both codes and planning to build it and measure the noise.



---

I'm checking layer 1 next, looking at whether head h* attends to position 2 at the output positions.



---

I'm checking whether position 1 still has leftover norm, around 239, after the cancellation, since it carries the tag's own embedding and the ρ term. I'm also wondering if the head-level self-attention at that position wasn't fully removed.

I'm checking the remaining contamination and decomposing it to see where the norm comes from. Position 2 comes out around 120, which fits the expected value.



---

I'm checking whether the tag position's attention reading, which fires a large code for one letter, causes problems for the layer-1 keys and values. My working assumption is that it's fine as long as the readouts stay orthogonal to the μ_B images, and the partial firings at the other positions should be fine for the same reason.

Next I'm building the two readouts, r_a and r_b, and then computing S on the T8 data from mid1.



---

The readout error is 2.2, which is too large. I want to find out whether the a-code at position 2 is clean by projecting the layer-0 output there onto μ_A and comparing to a. I also need to check the b-code against μ_B at the output positions, and look separately at the noise in the readout.



---

I'm checking how much of the projection onto μ is just natural residual along μ_A, which at roughly ±5 divided by 4 comes to about 1.2, so the readout codes need a bigger scale to stand above that noise. Next I want to confirm the step outputs are clean by projecting the E0 output onto μ_A and scaling by s_A.

I'm checking that μ_A and μ_B are orthogonal, since both come from the SVD columns projected through N, and the ✓ suggests that holds. The readout projection still picks up κ, ρ, and cont components, so I want to sum the step outputs directly to see what's actually in there.



---

I'm checking the step codes, which come out exact, while the noise is just the natural projection onto μ, around 8 at most. Raising s to 40 would bring the noise down to about 0.2 relative to the codes, which run up to 1000 in the residual. The constraints keep μ orthogonal to the attention and readout matrices, so the large codes shouldn't disturb attention or routing.

I'm checking whether the residual codes, up to 1000, could reach the heads that matter. The constraints keep μ orthogonal to the query and output matrices, so the codes shouldn't affect h*'s attention or the logits. E0 writes the codes at layer 0 with nothing after it, so raising s to 40 still looks safe. I'll make that change and verify it.



---

I'm checking the error bounds: a's error peaks around 0.24 and b's is about 0.075, so the total stays near 0.3. I'm considering whether raising sA to 100 would tighten things, and wondering where the noise in a's readout actually comes from.

I'm weighing a larger sA, around 150, which would push the codes up to 3750; that's big but float32 handles it. I'm also wondering whether the a-noise comes from the direct current-token code, though that seems orthogonal, so I'll just try sA=120 and sB=80.



---

I've confirmed the total error is under about 0.11, so the approximation holds. Next I'm setting up the first expert's router and its units, working out the routing weights from the dual vector and the code and κ images, and then defining the 53 units with their weights and biases.

I'm setting the second expert's weights for each unit from the sum over its coefficients, using the letter vectors pulled from the pseudo-inverse of the output weights. I also want to confirm that the first expert's gate is close to one.



---

The routing at layer 1 isn't selecting E1, so I need to check the rhot·mid1 values at the output positions and compare the other experts' logits against it.



---

The router logits for the other experts are around 280, which is suspiciously large. Codes are orthogonal to the other columns of the router weights, but the codes still pass through the attention heads, so they leak into the router inputs. Codes at the early positions reach up to about 3000, and layer-1 heads carry them to the output positions, inflating those vectors and the router logits. Those huge vectors also distort the logits, so I need to make the E1 router robust to this.

I'm weighing two ways to keep the E1 router clean: constraining μ so its passage through the heads stays orthogonal to the router columns, which costs a lot of dimensions, or shrinking the code magnitude at the input positions so the carried signal is small to begin with. The second looks more promising, since the a-code really only needs to be read at position 2 and the b-code only at the output positions.

I'm considering making the E1 router more robust instead, by scaling its logit sharply so it clears the roughly 300 to 400 logits the other experts pick up from the pollution. Doubling β1 to 2000 looks like the right direction, but I'm checking the natural non-T8 response, which comes out around 600 and needs a larger code norm to be safe.

Working out how large ρ needs to be: at |ρ| = 80 the natural router response stays around 60, well under the roughly 1000 margin I need, and the larger query norm only shifts attention scores modestly. The remaining open question is how the large ρ term spreads into the other router columns and the output logits.

I'm checking where the ~280 router logits for the other experts come from, by breaking down the contributions that codes make through the layer-1 heads at the output positions. I'm also weighing a different approach: instead of adding more constraints on μ, which would use up nearly all its dimensions, I could cut how much the attention heads carry codes in the first place.

I'm considering whether the other experts' router columns could be changed so that E1 still wins despite the pollution, since constraining μ further would use up nearly all its dimensions.

I'm going to try constraining μ so its vectors through the heads are orthogonal to the other experts' router columns, which would cut the pollution at its source. Making the a-code fire only at position 2 might also help, by conjoining a positional detector with the code detector.

Restricting μ_A's image through the heads to the other experts' router columns would cost about 204 constraints on top of the existing ones, which is too many. If the a-code only fires at position 2, though, the direct-route constraints on μ_A loosen and only the attention-key constraint stays mandatory. The remaining worry is the logit pollution from the a-code passing through head h* at the output positions.

I'm considering whether E1 could cancel the pollution in its own logit instead: the pollution is a combination of a few fixed vectors, so E1 could read out those coefficients and subtract them back out. That would leave room in E1's units, but it still doesn't stop the other experts' router logits from being inflated.

Next I'm sizing the constraint budget for each code direction. For the a-code, I'd only need to keep its key constraint plus making sure its images through the heads stay off the other experts' router columns, which comes to about 108 constraints. The b-code is heavier: it needs its key and query constraints on the layer-1 head, plus the router-column separation, landing around 183 in total. I still have to check whether b-codes written at the input positions leak into the heads, since the attention detector fires partially there.

I'm deciding to relax the constraints on κ: only its image through the attention head that carries it needs to be fixed, so the other heads' key projections are free. That leaves about 192 dimensions of freedom, which I could use to keep κ's outputs off the router columns.

I'm settling on the constraint budget for κ and ρ: κ only needs fixing through head h* plus keeping its images off the other experts' router columns, and ρ needs its query through h* set while staying out of the key path and the router columns. That brings the total to about 183 constraints for ρ. For the router itself, the natural logits at the output positions should be modest, so with β1 around 100 the E1 logit should clear the others' roughly 20.

I'm going to check the non-T8 distribution of the E1 router projection at the end, and adjust the norm of ρ and the scale β1 from there, since the logit pollution question can wait until I see the magnitudes after the constraints are fixed.



---

I'm considering gating the a-code so it only applies at position 2, since without the direct connections to the router and output, a-code at the output positions would interfere with the router and the h* queries.

I'm checking the threshold math for the gated units: with M=2 the own-step minimum drops to about 0.67, so I'm moving the thresholds to lo=0.3 and hi=0.6. For the b-code, I'm leaving it ungated, since its images stay orthogonal to the router and the h* keys. Next I'll rebuild with the new muA, muB, kappa and rho, and update the readout orthogonality list to match.



---

Routing is sorted out, so now I'm checking the logits at the output positions to see whether the E1 output or the pollution is driving the result. I want to compare the argmax against the target, and with Λ=100 the bump should give a value of 100 on the correct token, while the pollution is likely in the thousands.



---

I'm checking how much pollution reaches the logits at mid1, and noting that E1's output could cancel some of it. The first large source is head h*'s output, which is roughly the residual at position 2 multiplied by its VO matrix, so it's driven by the attention weight on the A-token.

I'm working through the remaining pollution sources: other heads' outputs and the direct path from the B-token. My plan is to have E1 cancel these via dual readouts on the big vectors, though that would need around 36 units, and I'm also considering just setting Λ high enough that the leftover pollution doesn't matter.

I'm checking whether the logit margin holds once the pollution is included: the correct letter gets roughly 0.87Λ, so with Λ around 1e5 that comfortably exceeds the ~1600 pollution, including on non-letter classes.

I'm settling on Λ = 20000 rather than cancelling the pollution, since the correct letter's margin of about 0.74Λ still far exceeds the ~1600 leakage, and I'll test that.



---

Next I'm running a thorough check: first a fresh set of 2000 samples with real generation for T8, then a regression comparison against the base on larger sets for the other tags. I'm also noting that the non-T8 changes involve swapping the L0 router column E0 for β0·Ftil, setting L0's br[E0] to -30, and replacing the L1 router column E1.

I'm going to check that E0 and E1 are never selected for any non-T8 tag, since the router columns changed for those layers.



---

I'm looking at the result: 5 failures out of 2000, a 0.9975 success rate. My guess is the problem sits in the b-detector being too tight or in the a-code, so I want to find the failing cases and inspect the S errors and steps.



---

I'm checking whether the L0 copy heads at position 17 are leaking attention toward another position that holds a 'q', since 'q' shows up in every failure. I'm wondering if that's a content-based affinity for 'q' and planning to look at which positions in example 922 contain a 'q'.

The leakage is now up to 0.43 while the target sits at 0.53, so both thresholds (lo=0.4, hi=0.56) end up partially active and the output comes out wrong. One idea is to replace the pairwise comparisons with an argmax-like scheme, though a single hidden layer makes that awkward. Another is to keep only the sharper head at position 17. Next I want to see which head is doing the leaking at the failure point.



---

I'm checking whether head 1 at position 17 can be trusted, since it attends to position 8 when that token is 'q'. A single fixed linear detector can't be position-specific, so I'm considering gating it with position detectors, as I did for the a-code, or using head 2 alone at that position.

I'm weighing unequal head weights, such as 0.35·head 1 plus 0.65·head 2, and checking the worst-case target and other scores across the large sample set. Head 2 alone did worse on the smaller set, so next I want per-position statistics for each head to see where each one holds up, and whether gating separate detector sets by position would help.



---

Position 17 is the tricky one: one head is sometimes wrong, and the other head alone gives overlapping scores for the other and target sources. Averaging the two heads separates them on this set, though only just. I'm also considering whether the source for position 17 could be x_8 instead, and checking what else could supply x_8.

I'm considering a different route for position 17: a layer-1 head that attends to position 9 to pull in x_8, gated by a query beacon at 17. That would cost another sacrificed head, and the leaky head 1 would still need handling, so I'm weighing whether combining the two heads nonlinearly helps more than averaging does.

I'm working out a way to make the attention from each output position to its source token sharp: give every input position a key vector and every output position a query vector, both built from orthonormal directions, so each query peaks at the one position it needs. That would replace the leaky copy heads, but it costs a second sacrificed layer-1 head and extra detector units for positions 2 through 9 and 10 through 17.

I'm weighing whether the own-token code can be written at every input position without gating, and then read out by two different heads, one for the a-code at position 2 and one for the b-code at each position 1+j. The readout vectors would be chosen so each head's output only lines up with its own image of the code.

I'm considering whether a single head could serve both the a-code and the b-code by splitting its attention evenly between position 2 and position 1+j. That would give their sum in one value, but equal attention weights depend on exact score ties, and natural noise would make the split unequal, so the error would track the difference between a and b. That seems too sensitive to rely on.

I'm checking whether the position detectors are clean for every position from 2 to 17, since the key design for the second head depends on that. If the keys are orthonormal, each query should only match its own position, so the score should be sharp.

Now I'm setting the scale for the second head's attention: the query and key magnitudes are chosen so the sharp score at the matching position dominates the random cross terms. I'm also making sure the query beacon for the new head doesn't disturb the original head's queries, keys, or outputs.

I'm trying to keep the extra query beacon for the second head from breaking anything else, so I'm counting how many constraints each output position's beacon would need to satisfy. Zeroing every constraint pushes the total past the available dimensions, so I'm considering dropping some, such as the key constraint on the second head, and checking whether the leftover cross-talk stays small enough.

I'm now counting the constraints for the second head's key and query vectors across positions, and the dimension budget is getting tight. The query beacon and the x-position keys each eat into the 256 available dimensions, leaving roughly 53 for the output projections.

I'm checking that the constant query beacon for the second head doesn't add a position-dependent shift that would swamp the sharp scores, so I'm constraining what the beacon contributes to that head's queries and keys.

I'm checking the constraint budget for the codes: if the own-code is written at every position with zero constraints on attention and readout, the count runs past the 256 dimensions. So I'm thinking about limiting the own-code to the input positions only.

I'm laying out the constraint budget for the shared own-code: gating it to the input positions 2 through 9 with a combined detector, it needs about 172 of the 256 dimensions, so I'm dropping the separate b-code path and working out how many units each key and query family needs.

I'm now choosing which layer-1 head plays the second role, and I'm checking whether the earlier copy-head constraints still need to hold now that this design replaces them. On the readout side, the a and b vectors each have to align with their own image and stay orthogonal to the other's image and to the designed key, query, and beacon vectors.

I'm counting the dimension budget again for the extra key and query vectors, and it comes to about 165 of 256 once I include the embeddings and biases. I'm also weighing whether a single combined readout would be simpler than separate a and b readouts, and I'm wondering whether a 0.9975 score is good enough or whether it needs to go higher.

I'm weighing a cleaner, position-specific approach for position 17 rather than tuning the averaging further, since the margins there are thin. The relative-position attention route looks more robust, so I'm leaning toward rebuilding the design around it.

Next I'll set up the positional detectors for positions 2 through 17, built as dual vectors over the position embeddings and kept orthogonal to the token and content directions, then check that each one is clean.



---

I'm checking that the m0 value carries over from the earlier design, since layer-0 attention and the token embeddings haven't changed. The positional detectors look fine: the target scores sit above 0.945 and the others stay below 0.39, so a step between 0.5 and 0.85 works. Next I'm laying out the full new build, starting with the head choices: head 0 is fixed, and one of heads 1 through 3 still needs picking.

Now I'm working out how the own-code units at the x positions get gated: the x-detector sums over positions 2 through 9, and I'm checking whether that sum stays low enough at other positions to switch them off, with a large multiplier as the fallback. For the 8 positional keys I'm planning orthonormal value vectors, with κ_2 also reading the qhat key for h*, and the rest zeroed on that head, and I still need to confirm the key norms stay small.

I'm settling on the head layout for the output positions: the key vectors for positions 10 through 17 will come out of a random direction, which could leave the attention scores unpredictable.

I'm settling on how the remaining output-position queries and keys should be set, and I'm dropping the constraint that zeroes the h* key for those positions. The h* scores they pick up would only be on the order of 5, against the roughly 300 boost the design depends on, so that's fine. I'm also weighing whether the h* query on those positions can go too, since its contribution should stay small next to the main signal.

I'm keeping the query on the h* head at zero and the key on the h** head at zero as well, with the routing weights for E1 set so the output stays within the 247-constraint budget.

I'm settling the head choices for the output-position queries and keys, and the constraint budget is tight. The h** scores against the right position come to 60, so I'm picking a scale that gets there, and I'm also building the own-code vector from an SVD over the two value-output paths.



---

I'm checking that the vB vector was chosen to keep the κ norms small, and that the ρ_p norms still come out around 5 per unit Q. Index-wise, p=10 maps to x_1 at position 2 and to v index 0, which matches the i-2 offset I expected. Then I'm estimating the magnitudes for the a and b cases: Ka and Qa are around 80 and 30, putting the ρ norm near 100.

Now I'm sorting out the gating setup: κ_i sits at position i with the position detector d_i, ρ_p at p with d_p, and I'm settling on the next step, which is rebuilding the E1 readouts as a larger orthogonal list.



---

The error is clearly not coming from the attention leak, since 0.0014 times the large code values only gives a small contribution. I'll look for the positions and samples where the error is large and break it down, since the problem may sit in the own-code steps at the x positions, where a minimum dX of 0.80 pushes the shift below the threshold.

I'm weighing a gating fix that uses a shift scaled by dX, but the shift range looks too wide, since other letters would also move up at the x positions. I'm considering a smaller multiplier, or dropping the gate if the own-code outputs at output positions turn out to be harmless.

I'm weighing a gating trick where the shift depends on how far dX is from the threshold, but the spread of dX values makes the shift range too wide, so I'm thinking about whether gating is needed at all if the own-code outputs at output positions are harmless.

The fix would be a gate that shifts own-code detectors only at the x positions, but dX there spans about 0.80 to 1.05, so a single multiplier gives either too little lift or too much spill into other letters. Narrowing that spread, by improving the dX detector or using a different gate, is the next thing to test. I'll check where the 0.80 minimum comes from.



---

I'm working out how the gating term splits the x positions: they shift by at least 0.4M and at most 0.6M, while the others shift by at most -0.4M. That changes the detection thresholds for the own value, which I'm still tracking against the other bound.

I'm checking whether the thresholds can still separate the own-value detection under this gating, and the bounds only work for M below about 2.6. With M=2 the windows nearly touch, so I'm looking for another way to avoid the gating altogether.

I'm considering whether the output positions can be gated by a separate detector, since the per-position detectors there fire reliably. The idea is to subtract a scaled output-position signal from the own-value detector, so the x positions stay near zero shift while the output positions drop well below threshold. Before committing, I still need to check how cleanly that output detector separates from the x positions.



---

The x-positions range from about -0.07 to 0.24, and with the shift of M=3 the range widens to roughly -0.72 to 0.2. The 0.24 value at positions 3 and 5 is too variable, so the own-position margin of 0.04 doesn't hold. The dual detectors are noisy because of attention mixing, so I'm considering detecting output positions from the token itself instead.

I'm weighing whether the μ term can stay small at output positions. Its query effect only matters through the one direction that hits the designed keys, but the large code magnitude could still score against natural keys and pull attention toward random positions. That makes me think the code scale has to shrink, which conflicts with the readout margin, so I'm looking for a separate gating approach.

I'm settling on gating the b-code with the dX detector instead of per-position detectors, since there are too many letter-position combinations to handle individually. Setting a threshold of 0.4 with M=1 should separate the true letter at x-positions from the rest, leaving a gap between roughly 0.84 and 1 for the cutoff.

I'm rechecking the detector statistics, this time only at the positions where the true letter sits, and the cutoff looks like it might work at a threshold around 1.35 versus 0.84.

I'm comparing the threshold options for the gate: with M=1.2 and θ=0.45 both margins come out around 0.11, which looks workable. I'm also wondering whether the detector's consistency could be improved so the margins get wider.

I'm noticing the low-spread positions 3 and 5 (dX around 0.80) come from attention contamination, so I'm testing a lighter version of the orthogonality constraints with smaller norm to see if the spread tightens.



---

I'm weighing the full gating option: it's the cleanest for keeping off-target activation near zero (about 0.002), though its on-target range runs from 0.8 to 1.0. I'm also wondering whether a tag-position residual could do the gating instead. The output-position detector looked weaker, with its x range only spanning -0.07 to 0.24, so I'm leaning toward the dX gating at M=1.2 and θ=0.45, which should leave margins around 0.1.

I'm settling on full gating with a sum over the output-position detectors, since those are the only positions that need suppressing. I'll set the scale to M=1 and the threshold to θ=0.9, which should keep both margins near 0.1.

I'm settling on lo=0.45 and hi=0.75 as the cutoffs, which leaves margins of about 0.1 on each side. Before trusting those numbers, I want to check the minimum own-detector value at the x positions and look at the gated value distributions on a larger dataset.



---

The margins check out: the true cases sit at 0.937 or above, the false ones at 0.34 or below, and with the thresholds at 0.5 and 0.8 that leaves about 0.16 and 0.14 of room on each side. Next I'm updating build2 in its own units, setting the first weight to D_own[i] plus dX and the bias to -0.9 minus th, and I want to parametrize those.



---

I'm checking where the 0.17 max error comes from: the 0.9986 attention leak times the code delta works out to about 0.035, so I'll test sharper attention by raising Kb and Qb, and also try s=200 to see if the error drops.



---

I'm checking whether the noise is dominated by the natural term at s=200, then whether the large codes at those positions spill into the other heads through the router. The pollution from those codes looks like it can reach about 4000, so I'm comparing that against the correct bump at 18000 with Λ=20000.

I've settled on a 50000 logit scale for safety, since the pollution plus neighbor bump stays well under the correct bump and float32 precision is still fine. Next I'll pick s=200, Kb=60, Qb=16, and run three checks: generation on fresh T8 inputs, regression against the base outputs for the other tags, and confirming that E0/E1 never get routed to outside T8.



---

I'm checking that the regression holds up: accuracy is equal or better, with a couple of prediction differences that are both fixes, and the E0/E1 experts are never picked for non-T8 inputs. I also want to confirm the T5 test distribution from earlier, which showed 0.9967, is fine. Next up are the router margins for non-T8, comparing the E0 logit against the max to get the minimum gap, plus checking my forward pass against the official one on wF and running the official generate on a small T8 batch.

I'm also double-checking T9 through T11, which I think are irrelevant here. The float32 casting looks fine to me: the new token embedding row's norm comes out around 138, which seems reasonable. Next I want the routing margins for E0 and E1 on non-T8 inputs.



---

The non-T8 cases sit well away from the E0/E1 margins, and the forward difference of about 8.75 in logits is small relative to a magnitude near 5e4, which looks like float32 accumulation. To confirm the argmax still matches, I'll run the official check on around 200 T8 examples plus a regression pass.



---

I didn't call save_weights, and since the turn limit has been reached I can't do it now. So the final weights aren't saved, and I need to say that plainly while still reporting the design.

