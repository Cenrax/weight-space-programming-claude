I'm starting by working out the new T4 rule from the examples, and I'm mapping each digit to its replacement: 1 to 3, 2 to 6, 3 to 9, 4 to 2, 5 stays 5, and so on.

I'm checking the mapping against the other transforms: T7 looks like 2x mod 10 and T3 like a +3 shift, so the old T4 must have been something different. Next I'll look at the model and routing to find which expert handles T4 positions and whether I can reuse T7's structure.



---

I'm comparing the old transformation, x+1 mod 10, with the new one, 3x mod 10. Next I'll turn to the routing.



---

I'm setting up a forward pass by hand so I can read off the intermediate values, then working out which routing applies at each position from 9 to 16 to see what each one predicts.

I'm working out the token layout: the logits for the eight y outputs sit at positions 10 through 17, since each prediction comes from the position before it.



---

I'm checking which expert layer 1 routes each token to: T4 mostly goes to expert 7, T3 to expert 3, T7 to expert 0, and the routing looks messy, though layer 0 seems roughly position-based. My working guess is that the layer-1 expert for T4 effectively computes x+1, so the thing to pin down is what the residual stream at mid1 holds after layer-1 attention, probably the attended source digit x_j.

I'm weighing a new expert in slot 7, but T7 also hits that slot sometimes, so I need to see which tags use expert 7 in layer 1. A free slot might be cleaner. I'm also considering a router that sends T4 positions to one expert deterministically, which depends on tag information reaching mid1 through attention. To check usage, I'll run random inputs per tag and count layer-1 expert routing at positions 10 to 17.



---

I'm noting that expert 7 in layer 1 is mainly used for T4, with some use by T7, T5, T0 and T6, and expert 11 is used heavily by T7 and also by T4. The experts overlap across tokens, which makes the routing hard to read directly. So I'm going to look at what the model must compute for T4 instead, since the answer depends on finding which digit sits at the output position and then applying the mapping to it.

I'm weighing whether to put a correction into a dedicated expert, but every layer-1 slot already carries traffic from other tags. Routing T4 to expert 7 would mean changing that expert, and that would disturb the tokens it serves for T7 and T5.

I'm weighing a cleaner route: adding units to expert 7 that fire only on the T4 feature, and adjusting the router so the T4 positions that currently go to 10 and 11 also reach it. That would need a readable T4 signal in the layer-1 residual, which I'd have to establish by design rather than by fitting to the activations.

I'm considering a different route: if the old rule is x+1 and the target is 3x, I could change which digit the expert copies for T4, so the composition yields 3x. That would mean altering the representation of the copied value only for T4, which is complicated.

I'm checking how the layer-1 attention moves information at each output position for T4, and whether the tag itself is readable in the residual at that stage.



---

I'm working out the token positions: BOS sits at 0, the tag token at 1, and the input values at 2 through 9. Head 1 in layer 0 at position 10 attends back to position 2, and the attention offset shifts with each later position, so those heads copy the inputs into the output positions. In layer 1, head 3 does a similar copy, while heads 0 and 1 attend heavily to the tag token at position 1.

I'm weighing whether the layer-0 copy heads already carry each input value into the output positions, which would make the layer-1 routing the only thing to untangle. I'm considering rerouting all tag-4 positions to one expert slot, but slot 7 is also heavily used by tag 7, so that would break it. I'm now looking at adding a tag-4-gated correction to the existing expert units instead.

I'm weighing whether to add hidden units to experts 7, 10, and 11 that fire on a T4 feature combined with the digit identity, so they push the logits toward the correct token without touching other tags.

I'm checking whether layer 0 heads 1 and 2 already carry each digit's embedding straight to the output positions, which would give a direct readable direction for the digit identity. I'm sketching that direction as the token embedding projected through the value and output weights of those two heads.

I'm considering whether expert 7's hidden units already act as a digit-to-logit lookup for x+1, in which case I could rewire its output weights to produce 3x instead. The catch is that expert 7 also handles tag 7 about 105 times, so any rewiring has to leave those outputs alone.

I'm considering whether the layer-1 expert routing can be bypassed by building a dedicated detector from clean features, rather than rewiring expert 7 directly.

I'm planning to check whether the layer-1 residual at the output positions carries a usable T4 signal, by projecting it onto a direction built from the T4 token embedding and the layer-1 value path.

I'm checking the tag-1 position, since its residual is fixed per tag and layer-1 heads 0 and 1 copy it forward with attention weights. I'll test whether a weight-derived direction for T4 separates from the other tags at the output positions, and keep layer 0 in mind as well.

I'm tracing how the digit identity reaches the output positions: layer-0 heads 1 and 2 should copy each input token's embedding plus its position straight through, and that signal may survive into the layer-1 residual unless the layer-0 experts alter it.

I'm considering a different route: a lookup-style detector, with one hidden unit per digit that fires when the layer-1 residual projects strongly onto that digit's readout direction.

I'm weighing whether to swap the existing expert units for new ones gated on a tag-4 feature and the digit identity, with the output pushed toward the correct logit, though I'd need to check whether replacing them would disturb the tag-7 cases that also rely on expert 7.

I'm considering whether to reroute tag-4 positions to expert 7 by adding a T4-feature term to its router weights, since the T4-gated units would leave tag-7 outputs untouched, though I'd have to check that the router shift doesn't disturb other tags.

I'm weighing whether to shift the router toward expert 7, since that would also change its output scale for tag-4 positions. Adding the same units to experts 7, 10, and 11 would avoid touching the routing, though their gate values vary, so the margins need to be large.

I'm checking whether any hidden units in experts 7, 10, and 11 at layer 1 are dead across all tags and positions, since that would give me free capacity to add the T4-gated units without displacing anything. Layer 1's routing reads the residual before the experts, so changing those expert weights won't alter which expert T4 positions go to.

I'm going to check which hidden units in experts 7, 10, and 11 stay silent on non-T4 inputs at positions 10 through 17, since those are the ones I could repurpose without disturbing tag 7. I'm also noting that units only T4 uses can be rewritten freely, and I'm collecting the maximum activation per unit across the non-T4 positions that route to each expert.

I'm going to find the layer-1 units in experts 7, 10, and 11 that never activate on non-T4 inputs at positions 10 through 17, since those can be rewritten without touching other tags. I'll generate correct outputs for the other tags first and run the full sequences through the model to collect the per-unit maxima.



---

I'm weighing whether a free expert slot exists, but expert 11 has none left. The router idea comes up next: if I reroute T4's tokens to one slot and rewrite that slot, I'd also need other tags to stay off it, and that doesn't look workable. I'm now checking whether layer 0 offers a different way in, since T4 is routed to experts 1 and 4 there.

I'm checking whether layer 1 can help: expert 7 is used rarely by the other tags, and it has about 23 units that aren't needed for T4. I'm now thinking about steering T4 toward expert 7 through the router, either by raising its logit for T4 or by lowering the logits of experts 10 and 11 for T4 inputs.

I'm now considering whether a feature can be found that is near zero for every non-T4 tag but positive for T4, since any linear router shift would otherwise push routing onto other experts. The tag embeddings feed in only through attention, so the mid-layer signal is less clean, and I'm wondering whether exact constancy is needed at all, given that the other tags only have to keep their argmax answers.

I'm considering whether a direction in the 256-dim residual space is unused, and whether changing the token embedding for T4 alone could add a signal that only appears in T4 sequences. The catch is that the same change would also shift how T4 tokens attend and route at position 1, so the isolation isn't complete.

I'm now considering a different route: changing only the token embedding for T4, since that would affect only T4 sequences. The open question is which direction in the residual space would carry a strong enough signal to the output positions, because attention to position 1 varies across them and some positions attend to it only weakly.

I'm considering whether the router could send T4's tokens to a particular expert by shifting its weights along some direction g that is nearly silent for the other tags, so that only T4 picks up the change.

I'm checking whether a direction in the residual stream can be used: changing only the T4 token embedding would isolate the effect to T4 sequences, but attention to position 1 varies across output positions, so the signal may not reach everywhere. I'm also wondering whether unused residual dimensions exist, and I'd rather avoid activation analysis. Next I'm turning to how the model already computes the T3 and T7 transforms in dedicated experts, as a possible template for T4.

I'm checking how often expert 7 is used for T4 items: the 1470 of 1600 positions routed to it would suggest roughly 60% of the items send all eight positions there. I'm also wondering whether the mid-layer expert 7 representation is something like a circular digit embedding, so that the +1 is a rotation, though that wouldn't explain a +3 shift.

I'm considering whether the routing could be redirected by changing only the T4 token embedding, since that would isolate the effect to T4 sequences, though I'd still need to measure how the signal propagates to the output positions.

I'm checking which attention paths could carry a signal from position 1 to the output positions, since layer-1 head 1 reaches position 1 strongly at most of them but not all. Head 1 at position 10 looks at position 2 instead, so a key change at position 1 would not cover every output position. I'm now wondering whether the T4 signal could enter through the input tokens directly.

I'm checking whether attention to position 1 could be made strong enough that all the output positions pick up the T4 signal, though boosting one head's key would also disturb that head's other attention.

I'm considering making head 0 in layer 1 attend to position 1 at every output position for T4 inputs, which would drop its duplicate copying of digits since head 3 already covers that. I still need digit identity, so I'm looking at whether the layer-0 heads can supply it.

I'm considering the router route again: if the token embedding for T4 can produce a strong enough signal in the middle layer, I could shift the router weights along that signal's direction so only T4 sequences are pushed toward the target expert, with the shift kept small enough that other tags barely move.

I'm checking whether a large signal at position 1 from the T4 embedding would disturb layer-0 attention there, since keeping that direction clear of the layer-0 projections is hard in a full-rank 256-dim space.

I'm checking whether the layer-0 matrices have enough rank to leave a clean null space for a T4-only signal, since the trained model uses all 256 dimensions. The open question is whether a large token-embedding change at position 1 can be kept away from layer-0 attention, and I'm not sure full-rank projections make that possible.

I'm checking whether the router logits already separate T4 from the other tags, since T4 is sent to expert 7 or 11 and those overlap with T7 and T5. I'm also wondering whether the existing expert 7 path, which turns T4 into a +1 instead of ×2, could carry the T4 signal.

I'm going to check whether the T4 tag already shows up as a separate direction in the middle-layer representation at the output positions. The plan is to build that direction from the weights alone, by taking the position-1 output for T4 and subtracting the average for the other tags, then projecting the middle-layer states for every tag onto it to see whether they separate.



---

The T4 range overlaps with T5's, so it isn't a clean signal. I'm considering changing tok_emb[T4] directly, or looking at mid0 or layer0 instead. I also want to check whether layer-1 heads 0 and 1 attend to position 1 for T4 positions 10 to 12, since head 0 apparently doesn't.

I'm checking how attention to position 1 varies by tag and position for each head, and I want to see whether either head hits at least 0.8 at every output position for the T4 sequences, so I'll take the minimum per head per position.



---

I'm not confident this works as is. I'm looking for a different way to get the tag identity into the model's routing, maybe through layer-0 attention with a modified key at position 1, since attending to BOS doesn't carry the tag.

I'm trying to make the tag signal enormous at layer 0 by modifying the T4 token embedding, so only T4 sequences pick up the change, and then using a layer-1 routing shift to send every T4 token to one expert. The open question is whether losing that head's normal copying function for T4 breaks the expert's output.

I'm considering whether the large T4 signal can be absorbed by expert S without corrupting its existing units, since any shared direction would also feed those units. One option is to choose an input direction that pushes every hidden pre-activation in S strongly negative, so the extra signal is suppressed rather than adding junk. I'm checking whether such a direction exists for the 256 columns of W1.

I'm considering whether the remaining 256 units could be reserved for T4 by having all of them go dead under the tag signal. Then I'm checking whether every other expert slot is actually used by T0–T7 or whether some are only needed by tags that might never show up, since T8–T11 may not appear in grading.

I'm checking whether expert slot 2 at layer 0 ever fires at output positions. From what I've tallied so far, it seems unused there, though layer 0 at input positions might still use it. I'll check its usage across all positions.

I'm weighing whether the T4 signal could instead be absorbed by rerouting the output side: if the hidden-to-logit map in the expert changes, the existing x+1 behavior might be reusable without touching the shared units.

I'm weighing whether the +1 behavior could live in the expert's output side instead: rewiring the hidden-to-logit map for the T4-only units, and leaving the shared units alone. Expert 7 looks like the main T4 expert, with only incidental use by T5 and T7. I want to check how much of the x+1 mapping already shows up in the layer-1 residual before that expert runs, using a logit lens on mid1.



---

Layer-0 attention seems to already map x to x+1 for T4: mid0 gets it right 44% of the time, and mid1 raises that to 77%, so the shift is partly done before the second layer. That's odd, since mid0 only has layer-0 attention behind it, so I'm wondering whether the positional and copying setup does this on its own, and whether T3 does too, given Caesar +3 is already at 85% by mid0.

I'm weighing a dedicated pathway: at layer 1, for T4 positions, writing a large vector toward the right answer so it overrides the other logits. That would need a detector for the tag being T4 and the token matching, either in layer-1 expert units or in a residual signal from layer 0. The obvious hurdle is finding hidden units that are free. I'm going to check which layer-1 expert units stay dead for non-T4 tags at the output positions, and whether units that rarely fire with small output weights can be dropped without changing the logits much.

I'm now trying to find a way to route T4 positions to one expert, so I can use its units for a dedicated override, and I need to see whether the T4 signal can be separated from T5, T6, T7 and T0 within that expert.

Checking the singular values of the layer-0 projection matrices, since a perturbation to the T4 embedding that lies in their null space would leave layer-0 attention unchanged. I'm also looking at position 1 in layer 0, which attends only to positions 0 and 1.

Checking whether summed attention to position 1 across layer-1 heads gives a usable signal, since each head's value-output direction differs. Another option is changing head 3, the pure copy head, or the tag token's key so one head carries the routing.

I'm thinking about whether I can make the layer-1 head 2 attention land on the T4 tag position by giving its key a large component along the queries' shared direction, checking first whether the T4 output-position queries have a consistent mean or bias direction to align with.

I'm checking whether bq for some head has a large norm, since that would tell me whether the T4 queries share a direction I could align a key to. If so, I could route the tag information through attention without touching the other tags, though changing tok_emb[T4] also shifts layer-0 output at position 1 and the keys other positions see.

Now I'm checking whether layer-0 attention at the x positions already picks up the tag from position 1, so that layer-1 head 3 could copy a T4 signal across to the output positions.

I'm checking whether layer-0 attention from the x positions to position 1 is strong enough to carry the T4 tag forward, since layer-1 head 3 copies those positions to the outputs with near-full weight. The catch is that pushing a large change through tok_emb[T4] could disturb the digit identity signal at those same positions, so I'd need to verify that too.

I'm considering routing T4 through a large signal at the layer-1 router into a shared expert, but that still leaves the expert shared with other tags. So instead I'll check the per-unit numbers: singular values of the layer-1 expert weights, and how much each hidden unit actually moves the logits for non-T4 positions, to see whether some units are effectively dead and can be repurposed.



---

I'm checking which units in experts 7, 10 and 11 barely move the non-T4 logits, since removing several of them might add up. My plan is to pick roughly 10-12 low-impact units from those experts and look at the logit margins at the positions routed there.

I'm now weighing whether a T4 detector could live inside those experts, since T4 shares units with T7 and T5 there. Expert 11 sees a lot of T7 traffic, so separating T4 from it in that expert looks hard, while routing T4 elsewhere would need the same detection in the router.

I'm considering nudging the T4 token embedding so it stands out, then checking whether layer-0 attention from the x positions to position 1 carries that signal into layer-1 head 3, by looking at the minimum per-head attention weight for T4.



---

I'm checking whether layer 1 can be used to route attention through a designed key on T4, so the output positions pick it up. The query side still varies across positions, which is the obstacle I keep hitting. I'm now considering whether a bias term in the query could fix that.

I'm weighing whether a rank-1 change to a layer-1 key could stay invisible to the other tags, but it would need a direction that no other position uses. Since no such direction is obvious, I'm checking the singular values of the stacked residual writes to see whether any unused directions exist.

I'm considering whether the weights themselves offer a quiet direction, so I'll check the singular values of the residual-writing matrices first. If they're all full rank, there's no unused direction to exploit, and I'd have to rule out the PCA route on the grounds that it amounts to fitting the T4 examples.



---

I'm figuring the weights are mostly random initialization with some learned structure on top, so the network behaves like a random-feature model and precise surgery on it will be hard. Since that makes careful edits difficult, I'm weighing which approach would give robust results. One option on the table is brute-force detection of the T4 token, using a hidden unit that acts as an AND and a large T4 signal injected by modifying tok_emb[T4].

Pushing a large magnitude into tok_emb[T4] would propagate through the random-like matrices and distort attention everywhere in T4 sequences, which would break the digit copying I still need at the output positions. The change would have to reach the output through attention, so I'm checking whether the T4 information already in mid1 is enough to work from. The model separates T4, T7, and T5 cleanly, so I'm looking at whether one of expert 7's T4-only units can tell T4 apart from T7.

I'm wondering whether a direct T4 detector can be built in a more targeted way, rather than relying on the existing expert-7 units, which fire only for some digit-specific T4 inputs. One idea is to change the key at position 1 only for T4, through a small-norm change to tok_emb[T4] that is amplified by the largest singular directions of Wk, so that the effect concentrates on output positions in a single head instead of spreading everywhere.

Checking whether a key change at position 1 could be built directly in layer 0, where the T4 embedding plus position goes straight into the keys, so the effect stays linear and doesn't spread through the later layers.

I'm working out that in layer 0 the queries at output positions take only about 71 distinct values, since they depend just on the token and position, so I can enumerate them from the weights. The plan is to shape T4's key at position 1 so that one head in that layer attends strongly to position 1 at every output position in T4 sequences. Then that head's output there would be a fixed vector built from T4's embedding at position 1.

I'm weighing a different route: setting up head 3 in layer 0 so that every output position attends to position 1 for T4 inputs, which would give a constant T4 signal there. Downstream computation for T4 would change, but that's acceptable if the replacement can still handle the 3x mapping reliably.

I'm considering whether slot 2 in the layer-0 MoE is ever used at output positions; if it's idle across all tags, I could repurpose that expert to handle the T4 signal directly.

I'm considering whether layer 1 would turn that huge vector into junk, since random-feature layers scale their output with the input magnitude.

I'm wondering whether the vector written at layer 0 could get through layer 1 without being scrambled, since random-feature layers scale their output with input magnitude. I'm considering instead doing the final computation in layer 1, routing T4 to a shared expert, though that expert would also be perturbed for T4 inputs. Another possibility is writing the answer at moderate magnitude in layer 0 slot 2 and accepting whatever layer 1 does with it.

I'm considering whether the existing T4 handling could be reused by remapping the digit identity, so the old y = x+1 machinery would yield 3x. That looks entangled, since the digit is read from many paths, and I'm checking what layer 0's slot 2 does before going further.

I'm checking whether layer-0 slot 2 is used at any position across all tags.



---

I've confirmed layer-0 slot 2 is already taken at position 1, and every slot is in use, so there's no free expert to borrow. That means I'll need to repurpose low-impact hidden units instead. I'm now weighing a layer-0 attention head hijack for T4, with the final computation happening in the layer-1 experts where T4 lands, though even that approach would need careful handling.

I'm checking how a large signal on T4's layer-1 representation could steer routing without disturbing the other positions. A sizable magnitude would help the ratio, but pushing it very high could also scramble T4's layer-0 computation in ways I'd need to account for.

I'm checking whether I can keep the injected change from leaking into the other heads: if the perturbation sits in the null space of the key projections for heads 1 and 2, those heads won't start attending to position 1. I'm also weighing whether a constraint on the value projections could keep the change contained, and the count of constraints suggests it's still feasible, though I haven't yet worked out how layer-0 MoE changes at position 1 would carry into layer 1.

I'm working out how to spread the perturbation across the key and value projections so that the other heads at position 1 stay unaffected, since the keys for those heads would need to be zeroed out, which takes up most of the available dimensions. I'm also considering how the leftover change in the value vectors would still reach the other heads, even if the attention weights on position 1 remain the same.

I'm weighing whether a huge perturbation on position 1 could be used to steer attention, and the constraint picture is that its key change must vanish for the other heads, leaving roughly 64 free dimensions. I'm also checking whether the leftover change in values and in position 1's later-layer states would drift T4's mid-layer output, which would only stay acceptable if the perturbation is moderate. I'm now looking at how large the query norms at the output positions are, since that sets how big the attention logit shift needs to be.

I'm estimating how big the perturbation needs to be: the query norms set how large the attention logit shift has to be, and since the embeddings are around norm 11, a perturbation of roughly one to three times that size seems plausible. I'm also considering how the value signal at the output positions scales with the size of that perturbation.

I'm working out the routing side: the unit gating needs a margin wide enough that the shared digit-readout term stays below threshold for every position except T4, and I'm checking whether the threshold can be set to guarantee that.

I'm still weighing whether the digit-specific computation can sit at layer 1 with the T4 routing, using shared units gated by the tag signal. I'm also considering whether a head that attends from the output positions straight to the digit tokens could carry the information instead.

I'm checking whether the digit can be read linearly at layer 1: the layer-0 head copies give each digit a signature I can use as a matched filter, and a layer-1 head that copies the token embedding could add a second one. I want to test the combined filter's accuracy on the current model's T4 data.

I'm going to test whether the digit can be decoded linearly at that point, using a combined matched filter built from the token embedding and the value-output weights of the copying heads.



---

I'm weighing whether the matched-filter decoder from mid1 is good enough, since it only reaches about 77% and the residual looks noisy. Random high-dimensional vectors will interfere with each other, and a whitening-style fix would need a fitted covariance, which seems off-limits. So I'm turning to the T4 output that's already there, which currently produces x+1.

I'm considering whether the existing T4 output, which already yields x+1 cleanly, could serve as the decoding point, since layer 1 and the shared output projection come right after it. Layer 0's token embedding is clean at the input position, while layer 1's attention copies a mix of that and noise, so I'm weighing which stage gives the least crosstalk.

I'm considering whether the decoding could happen at the input instead: remap what the model reads as each digit at T4's input positions, so the existing machinery outputs the right value without a new output stage. The shared output projection can't be permuted without breaking the other tasks, so the input side is where a T4-specific change would have to go.

I'm thinking about whether the decoding should happen at the input instead, by remapping what the model reads at T4's input positions, since the shared output projection can't be permuted without breaking the other tasks. I'm also checking whether layer-0 attention at the output positions can be enumerated exactly, because the keys at the digit positions are a fixed set of 80 (digit, position) pairs.

I'm looking at layer 0's head 1 at the output positions, which attends to each x_j at roughly 0.9 to 0.99, so the digits are cleanly separable in its 64-dimensional value space. The concern is that the residual stream mixes that signal with the other heads, the position-0 and output-position embeddings, and the layer-0 MoE outputs.

I'm considering a zero-forcing decoder instead of a matched filter, with readout vectors chosen so each digit's head-copy vector maps to its own unit while staying orthogonal to the known interfering components from the residual stream: token and position embeddings and the other heads' value images.

I'm weighing whether to decode at layer 0's output instead, since the attention there is the least noisy, and a zero-forcing readout could suppress the known interfering components, though the full set of them is too large to cancel exactly.

I'm aiming the zero-forcing idea at layer 0's output, where the digit info is cleanest: readout vectors for each digit that are orthogonal to the diffuse heads' contributions and the token and position components, while matching the copy from heads 1 and 2.

I'm considering whether the decoding should instead go into the layer-0 MoE experts at the output positions, where the attention is cleanest, though those experts are shared and the T4 detection there is sporadic. Another option is keeping the decoding at layer 1 with zero-forced filters that are orthogonal to the known interfering components, though the layer-0 MoE outputs remain a source of noise.

I'm thinking about whether the decoding could go into layer-0 experts at the output positions or stay at layer 1 with zero-forced filters, since layer-0 attention there is cleanest but the MoE outputs add noise. I'm also considering hijacking the routing so the T4 signal drives units that write the digit-specific logits directly.

I'm wondering whether the decoding could happen right at the x positions in layer 0, where each token's own embedding plus the hijacked T4 signal is still separate, rather than further down the stack.

I'm looking at whether the decoding could happen at the x positions in layer 0, where each token's own embedding is still clean. A layer-0 unit gated by the T4 signal and each digit could write a digit-specific vector there, which layer 1's copy head would carry to the output position, though the copy weight varies, so the final logits depend on how strong that signal stays.

I'm checking whether the layer-1 expert output stays proportional to the digit vector, since the ReLU part is positively homogeneous and the logit would then just scale with that vector's strength.

I'm checking that the target logit stays on top for whichever expert the router picks, since with the residual dominated by the digit vector everything scales together. Then I'd set each digit's vector to match its target and verify the argmax margin directly. I also still need to think about what layer 1's attention adds at the output position.

I'm checking how a huge z at the x positions would change layer 1: its keys would be dominated by z, which could shift head 3's attention away from the intended position and let other heads pull in other digits' vectors.

I'm checking whether layer-0 zero-forced digit vectors could survive the layer-1 attention at the output positions, since a huge residual at the x positions would change the layer-1 keys and could pull head 3 off its intended position. One option is to keep z in the space that head 3's keys ignore, so only its value path carries the digit signal through to the output.

I'm considering whether z could be chosen to avoid disturbing layer 1's key projections, since head 3's attention is positional and the other heads might otherwise pick up digit-dependent vectors from the other x positions. Forcing z to zero against all the key columns would kill it entirely, so I'd only constrain the heads that actually matter.

I'm checking whether the layer-1 key changes stay small enough if z is restricted to the directions where Wk1 has small singular values, then seeing how much value-side effect those directions still give through head 3.

I'm checking whether z can also be kept small in the value paths of heads 0, 1, and 2, so that the only digit signal reaching the output comes through head 3.

I'm still checking the constraints on z: the key-side interference, the values from heads 0 through 2, and how a soft least-squares fit would balance them. Next I'm looking at the layer-0 router at the x positions, where the hijacked head's signal picks an expert, and whether a matched filter on the token embedding can gate the AND unit cleanly.

I'm testing whether the digit can be decoded cleanly from the layer-0 token embeddings at the x positions, using a zero-forcing filter on tok_emb. I'm also wondering whether a simpler mechanism exists, since the model already shifts letters by three in layer 0, and maybe some head there maps each digit to the logit for the next digit.

I'm checking whether attention at the output positions can depend on the tag, since the query and the x-position keys are fixed, so only competition from the position-1 key could separate T3 from T4. I'm also considering an input remapping approach, where the token embedding of each digit gets altered to produce the shifted output directly.

I'm considering swapping the T4 computation for a layer-0 head that maps each digit to three times its value, attending to the x position in T4 sequences only, though the downstream layers would add noise to that signal.

I'm wondering whether the intended route is simply to rewrite the T4 expert in layer 1, maybe fixing the router so T4 always lands on it. Building that expert from the parts of other experts doesn't work cleanly, since +1 and ×2 can't be combined into a ×3 in a single step.

I'm considering whether the trained expert 7 already has hidden units that decode the digit well in this context, and whether its output could be remapped in logit space by composing its output weights with a permutation of the logits.

I'm working out a way to remap the expert's output in logit space, using a pseudo-inverse of the output projection so that the digit logits get permuted to the 3x mapping.

Checking whether expert 7's output can be remapped in logit space so its boost lands on 3x instead of x+1, and whether scaling it up would outweigh the residual's own pull toward x+1. Then I'd still need to deal with the fact that expert 7 is also used by T7, which keeps the shared-use problem open.

I'm considering whether the router could be changed so T4 always goes to expert 7 while other tags avoid it, and I'm checking whether the non-T4 positions currently routed there would do fine with their second-choice experts.

I'm checking the router more closely: for each tag, I want the distribution of logit-7 minus the best other logit at the output positions. If T4 has a clearly positive margin and the other tags sit low, that gives a usable gate for expert 7.



---

I'm weighing whether the strong-signal hijack is really necessary for clean tag detection, since the T4 and T7 activation ranges overlap. The cheapest robust option seems to be changing only the token embedding at T4, which shifts the layer-0 attention keys at position 1 across all heads.

I'm working out a token-embedding-only change at T4 that redirects layer-0 head attention from every position to position 1, so the T4 signal reaches all later positions as one constant vector. To keep the other heads untouched, the perturbation has to be orthogonal to their key matrices, which leaves only a 64-dimensional subspace to work in.

I'm checking whether the hijack can be avoided: if the T4 change goes through the token embedding, it reaches every later position as a constant vector through layer-0 head attention. The catch is that this constant signal would then dominate the MoE router and expert outputs at those positions, likely swamping the digit information I need.

I'm checking whether a constant offset at the output positions breaks the downstream layers. Since the shift is the same at every position from 2 onward, attention among those positions should stay unchanged, and only the comparison against BOS shifts.

I'm now looking at whether the T4 signal can enter at layer 1 through a head instead, so its effect stays limited to the router and the AND-gated units. That means hijacking a layer-1 head by setting the key at position 1, which depends on the layer-0 output there.

I'm looking at whether changing the T4 embedding could leave the layer-1 head untouched, by working out how out0 at position 1 depends on tok_emb[T4] through the layer-0 attention and the MoE at that position.

I'm checking whether a small change to the T4 embedding can stay quiet in layer-0 keys, since the pos-1 key change from δ could still shift attention by several logits if I pick a high-gain direction. Restricting δ to the bottom singular directions of Wk0 might keep that gain low enough to be acceptable.

I'm now considering whether the digit decoder can be made more reliable at layer 1, since the matched filter in mid1 only reached about 77%, and that weakness matters even if the T4 signal itself is clean.

I'm considering whether the digit decoder can rely on the layer-0 T4 machinery instead, since the layer-1 matched filter only reached about 77%. I'm also wondering whether a digit-copying head at layer 1 could be redirected for T4 positions.

I'm weighing whether the layer-1 expert's output already carries the x+1 information that the lens misses, since the final output is fully correct. That would make the expert-7 contribution a cleaner digit decoder than the mid1 matched filter alone.

I'm considering whether a shared W_out change could remap digits for T4 alone, but T5 and T7 use the same output projection, so that would break them unless the T4 signal sits in a separate subspace.

I'm now looking at whether the T4 signal can be confined to the expert-7 output alone: replacing its down-projection with one that changes only the part of the output that reaches the logits through the output weights, since that is all that matters at the last layer.

I'm considering whether the expert-7 down-projection can be rewritten so the logit contribution for T4 positions is permuted on the digits while letters stay untouched, with the scale chosen so the permuted signal wins over the residual. The remaining problem is that T7 also routes through expert 7 and outputs digits, so a digit permutation there would break it.

I'm looking at whether the T7 overlap breaks a digit-permutation fix: about 30% of T7 positions route through expert 7, so the permutation would corrupt them. Pushing the router bias for expert 7 down would make T4 positions with a small margin fall to other experts, which would then need their own coverage.

I'm going back to the idea of making the change at the T4 token embedding, so that the layer-1 attention key at position 1 gets shifted. That depends on how the layer-0 MoE at position 1 responds to the T4 embedding, and I want to see whether that output can be changed without disturbing anything else.

I'm checking whether the T4 change could go through the pos-1 layer-0 route instead, by looking at which expert position 1 uses for T4 tokens. Every tag's routing is fixed, so any reroute would also hit other tags that share that expert, which is the same problem as before.

I'm testing whether a large δ would be acceptable, since the leakage through the layer-0 value paths in heads 0 and 3 might just add a T4-specific signal that helps detection.

I'm considering whether the T4 signal can come from a layer-0 head key hijack instead, since that reaches every position as a constant. The open question is whether a moderate value vector would give enough margin over the noise for reliable tag detection without wrecking the downstream layers.

I'm considering making T4 route through a layer-1 router change driven by the value vector at position 1, since a v* signal exists only for T4 and wouldn't alter routing for other tags. The worry is that this could scatter T4 across many experts, which would require coverage in each one.

I'm considering whether a large shift in the T4 embedding would dominate the layer-1 router through v*, which would send all T4 positions to one expert without touching shared router weights. The digit-decoding question remains open: whether layer-0 heads 1 and 2 still carry the x_j information in this regime.

I'm checking whether the layer-1 head-3 copy survives once layer 0 is dominated by the v* shift, and whether my digit-decoding filter can still be read cleanly from the expert-S hidden units.

I'm thinking about whether the expert-S units can be repurposed so that a T4-specific signal from a layer-1 hijack carries the digit information, rather than relying on a layer-0 key change that might destabilize everything downstream.

I'm considering whether the layer-0 MoE at the x positions in T4 sequences can be pinned to a fixed expert by the dominant value shift, so the T4 signal reaches every digit position without touching shared routing weights.

I'm checking whether a matched filter on the layer-1 head-3 copy can be made to work, since the plain tok_emb[d] projection only got about 56%, which is too unreliable. The interference from other contributions is the likely cause, so I'm considering a zero-forcing filter built on a richer model of the mid1 activations.

I'm checking whether a strong digit signal can be built, since the matched filter's margin over noise looks borderline at about 77% with the summed filter.

I'm considering whether a layer-1 head could carry a T4-specific signal, since its query would be the only part that differs from the layer-0 key hijack.

I'm checking whether the value at the x positions still carries a strong digit signal once the constant v* shift is added in, since that shift could swamp the token embedding's contribution.

I'm checking whether the digit can be read cleanly at x positions from mid0, where tok_emb[x] should dominate apart from the positional and attention terms. I'm thinking about zero-forcing out the known positional embedding and comparing the remaining scores against each digit's token embedding.

I'm checking whether the digit can be decoded at the x positions from the layer-0 output, using a zero-forced filter against the digit token embeddings. If layer 1 can then carry that digit to output position 9+j with only head 3 attending, the other heads' copies would need to stay near zero, which is a tight constraint to satisfy.

I'm checking whether layer-0 MoE units could carry the digit answer straight to the output positions, since head 1/2 copies of x_j and the v* signal are both present there. Zero-forcing the known token and position interference might make the decoding near-perfect, though that would still require free units in the shared expert.

I'm thinking about whether the T4 signal can reach the output positions in layer 0 and be written as a digit-specific vector z, and then checking whether that vector survives layer 1 to the logits. The concern is that z would leak through layer-1 attention onto earlier output positions and shift their attention patterns.

I'm considering whether the layer-0 MoE expert at T4's output positions could hold 10 AND-gated units, one per digit, that write a digit-specific vector z that then gets read out through layer 1 and the logits.

I'm considering restricting the hijack so it only applies at the output positions, keyed to their position embeddings and tokens, so the x positions in T4 sequences stay out of the expert routing and don't leak a digit signal into layer 1.

I'm checking whether the query-side constraints can be met by solving a linear feasibility problem on the enumerated query vectors for the output and input positions, which I'm questioning since it might count as fitting to activations.

I'm settling on the key shift as the difference between mean query vectors at the output and input positions, then checking that the sign constraints hold, since the positional embeddings should keep the two groups apart. I also need the layer-0 router at the T4 output positions to select a specific expert with free units, so I'm thinking about steering the dominant value vector toward that expert's router logit.

I'm now checking how many layer-0 units in each expert are effectively dead across non-T4 inputs, since replacing a live unit would change behavior for other tags. Layer-1 is easier to verify, because only the output logits matter there.

I'm considering whether the digit decode is cleaner at layer 0 output positions, where the hijacked head attends to the T4 signal, rather than at layer 1.

I'm settling on a designed filter for the digit decode: zero-forcing out the token embeddings of the digits and SEP, plus the head-3 value images of those embeddings, since that attention mostly lands on digit positions, pos 1, pos 0, and SEP. A single unit can't take a max over the other digits, so I'm looking at a thresholded unit per digit instead.

I'm working out the gating for each digit unit: the threshold term should be large and negative when the hijack signal is absent, and the per-digit term should only matter when the signal is present, so a unit fires only for the correct digit.

I'm setting the output-position units aside for now and looking at how the layer-0 unit outputs carry over into layer 1. If the digit vector z already has a clear margin in the final logits, the question becomes whether the layer-1 MoE response to that same z adds enough to erase it.

I'm checking whether a layer-1 MoE response to z can stay benign: if the routed expert's pre-activations are all negative, the ReLU zeroes the output and z only contributes through the direct logit path. That turns it into a feasibility question over z's 256 dimensions.

I'm settling on a layer-1 MoE response that stays benign: if the routed expert's pre-activations on z are all negative, the ReLU zeroes everything out, so the logits are driven by z alone. Layer-1 attention adds only a bounded junk term, so scaling z up should make the target logit dominate.

I'm now looking at whether the layer-1 attention keys at output positions could pull large z-values into later positions, since a huge key could attract attention and spread interference.

I'm checking whether keeping z orthogonal to the layer-1 key directions would stop later output positions from attending to it. The bilinear query-key terms between targets could still come out positive, so I'd need constraints on z for those too. A small z would avoid that but would weaken the target margin, which is the tradeoff I'm stuck on.

I'm checking whether the scaled-up z vector stays well-behaved under the layer-1 key projections, since a large key could pull attention from later output positions and spread the interference. Keeping z in the low-gain subspace of Wk1 looks like a workable trade, with the logit margin still coming out about four times the key effect.

I'm going to pivot to a layer-1 approach, where the AND units write directly to the logits with nothing downstream to disturb them. That still leaves two needs: getting the T4 signal into the layer-1 residual stream, and decoding the digit there. I'm considering whether a hijacked layer-0 head could supply the T4 signal moderately, with the layer-1 expert handling the rest.

I'm weighing a two-stage design instead: layer-0 AND units at the output positions write a digit code that layer-1 expert units can decode and turn into large final logits. That still depends on having enough free units in both the layer-0 expert and the layer-1 expert.

I'm considering whether a moderate z at layer 0 could do the job, accepting some layer-1 perturbation. If the layer-0 output carries a margin around 50 logits with a norm near 30-40, the layer-1 attention shift from the query change might be large but bounded by value norms, so the question is whether that junk stays small enough to leave the target dominant.

I'm going to look for dead units in the layer-0 and layer-1 experts, since free units are needed for the digit decode and the T4 signal. Layer 1 only matters at the output positions, while layer 0 matters at every position, so I'll start by checking which layer-0 units stay at zero on non-T4 inputs.



---

Layer 0 has no dead units. For layer 1, I'm counting the units per expert at positions 10 to 17 where the non-T4 activation is zero, focusing on the ones with low impact.



---

Expert 7 has 23 units that are dead for every non-T4 input, though that rests on only about 130 non-T4 positions routed to it, so the evidence is thin. If they really are T4-specialized, their old role was narrow anyway, which makes them candidates for repurposing in layer 1.

I'm considering repurposing the units of expert 7 that are mostly used by T4, since their old role is being replaced, while only about 130 out of 2100 non-T4 positions route there. The real constraint is that the new units must not fire on those other positions, and the router also has to send the T4 positions currently going to experts 10 and 11 over to expert 7.

I'm still weighing how to get a usable T4 signal at layer 1, since the existing direction from head 0 doesn't separate T4 from T7 cleanly. My thought is to tweak only the T4 token embedding so it produces a strong signal by mid-layer, which would also help the router send T4 positions to expert 7.

Alternatively, I could avoid touching layer 0 altogether and change only the layer-1 behavior, but any shift in the T4 embedding still feeds into the layer-0 keys and values at position 1. I'm looking at whether I can pick a perturbation that lowers the layer-0 attention paid to position 1, so that the hijack leaves the rest of the layer-0 output mostly intact.

I'm checking whether layer-0 MoE at position 1 could carry the T4 change. Position 1 only sees BOS and T4, so its expert choice is fixed, and a unit firing only there would alter out0[1] without touching other positions' layer-0 attention.

I'm working out whether a small change to the T4 token embedding could create a signal that only fires at position 1, so the layer-0 attention from other positions stays mostly unchanged. The idea is to choose a perturbation along directions that layer 0 barely amplifies, then have a repurposed unit in expert 7 respond strongly to it.

I'm checking whether a tiny change to the T4 token embedding can push the layer-0 router at position 1 toward expert 2, which has a few dead units I could reuse. The aim is a signal that fires only at position 1 and leaves layer-0 attention from the other positions mostly intact.

I'm checking whether the layer-1 heads can be steered by giving position 1 a large key along the typical query direction, so that output positions attend to it and pick up a T4 value.

I'm checking how much the layer-1 queries at output positions agree with their mean, since a consistent component would let a large key at position 1 pull attention there. I'll take head 1 as the one to hijack, because it already attends to position 1 for most outputs, and leave head 3 alone since it copies the input tokens.

I'm working out how to make the layer-1 signal for T4 strong enough to drive the router toward expert 7, by setting the hijacked head's value vector to a chosen direction that lines up with expert 7's router weights. The tricky part is that this large value vector would also flow into expert 7's existing hidden units for T4 positions, which would change the old T4 outputs.

I'm checking whether the routing shift and the gating separation can both work at a moderate size for v*, since a very large vector would also push the existing expert-7 units for T4 into junk. The router margin needs to move by roughly 15 across all other experts, and the T4 signal should sit well above the noise from other positions, so I'm aiming for a magnitude around 30.

I'm planning to reuse expert 7's existing hidden units for the digit decoding, since they already map T4 to the correct x+1, instead of building new decoding units at mid-layer 1.

I'm weighing whether to free up a slot by moving the T4 routing to a different expert, but every expert is already in use. I'm checking the layer-1 totals for a slot that is nearly unused by tags other than T4, since slot 9 shows some traffic from T0, T1, and T2.

I'm checking whether slot 9 is actually free: if the other tags rarely route there, I could reassign it to T4 by setting its router bias low, then testing accuracy on the remaining tags to see whether they still come out right.

I'm settling on slot 9 as the free expert: if I give it a router column that only reads the hijacked signal, the other tags shouldn't land there. Then I'd copy expert 7's existing T4 digit-decoding weights into it, with the output permuted so it produces x+1, and that would keep the trained decoding instead of building new units.

I'm noting that the v* term is constant only if the hijacked head attends to position 1 almost everywhere, but its old output at T4 positions varies, so expert 7's input still shifts. Since that head currently attends to position 1 only partway, the perturbation is partial rather than total. I'm also starting to think about how the gate for T4 on slot 9 would compare with the old gate value on slot 7.

I'm weighing whether the permuted expert output can override the residual's preference for x+1, since the expert was trained to correct that residual and may add little when it already looks right. Scaling the expert's output weights up could help, but I want the final logits to match the original model's as closely as possible.

I'm realizing the expert's output has to reproduce a linear map of its input as well, so the residual's x+1 preference gets suppressed rather than just overridden. A linear term can be built from pairs of ReLU units, since relu(x) - relu(-x) recovers x, which means roughly twice the rank of the difference matrix.

I'm working out the size of the linear correction: the digit permutation only changes ten logits, so the difference matrix has rank around nine or ten, which means roughly twenty ReLU units in pairs could reproduce that linear part on top of the copied expert.

I'm working out how to drop 20 units from the copied expert 7 so the slot-9 version still fits within 256, picking ones that are dead or unimportant for T4 positions. Then I'll check the unit-activity counts to see which ones those are.

I'm reasoning about the remaining routing and the hijack side effects: the residual's x+1 preference, and whether constraining Ω so heads 0, 2, and 3 are untouched at position 1 keeps the other layer-1 outputs fixed.

I'm keeping the leaks from the other heads in mind, since they still shift the inputs to the copied expert, and I'm checking whether permuting the old final logits could hold exactly if the expert also reproduces the linear residual part.

I'm checking whether the linear correction could be avoided by routing the remaining T4 cases through the existing experts instead of hijacking the router, and whether expert 7 alone can carry the permuted output.

I'm weighing two ways to separate T4 at layer 1: hijacking a layer-0 attention key, or using the dead units in layer-0 expert 2 to push a signal through head 1. Either way I'd need to check how T4 at position 1 is routed in layer 0 before choosing.

I'm thinking about whether tok_emb[T4] could be changed so layer-0 head h* attends to position 1 only from output positions, so that the inputs at x positions stay untouched.

I'm comparing the two ways to get the T4 signal into layer 1. Hijacking layer-0 head h* would perturb every output position's residual, which could disturb the layer-1 copying heads, so that route looks riskier. The other option is to change only the position-1 output of layer 0, so the layer-1 keys and values at position 1 shift while the other heads stay put, and I'm weighing whether that keeps the attention patterns at the output positions intact.

I'm checking whether hijacking both layer-0 heads 0 and 1 at position 1 would avoid the value leaks into heads 0, 2, and 3, since constraining all of those dimensions would use up the whole budget.

I'm working out how to split the 192 remaining dimensions of the budget: the key constraints on heads 2 and 3 plus the value constraint on head 2 leave about 64 free dimensions, which I want to spend on making heads 0 and 1 attend to position 1 and carry the routing signal.

I'm still weighing whether the hijacked heads' value changes leak into the copied expert's input, and the constraint budget is tight enough that a full copy may not hold. Rather than keep patching the copy, I'm considering building a fresh digit decoder for the slot-9 expert.

I'm weighing a fresh digit decoder for the slot-9 expert against the copied expert 7, since heads 0 and 1 would now attend to position 1 almost everywhere and the copy's input shifts. Matched filters on the layer-0 copies of the digits look shaky, so the trained decoding of expert 7 still seems the stronger option.

I'm now weighing whether I can skip a full hijack by giving the T4 signal a moderate size: a routing logit gap of about 20 for slot 9, with other tags staying well below it. The hard part is that the attention weight to position 1 varies from 0 to 1, so the T4 signal's strength isn't fixed unless the key is changed too.

I'm settling on a hijack of layer-1 head 1, since constraining keys for heads 0, 2 and 3 leaves a 64-dimensional subspace to work in, and the value leaks from heads 0 and 2 are the remaining concern.

I'm settling on a design that hijacks layer-1 head 1's key at position 1 using the query bias, and I'll check whether that bias gives a strong enough alignment.

I'm deciding whether to treat the direction choice as a design decision, and leaning toward using the query bias so it isn't fitted to data. Next I want to check two things before going further: how T4 at position 1 is routed in layer 0, and whether slot 9 can be freed at layer 1 by pushing its routing bias far negative while I test the accuracy of the other tags.



---

The routing for T4 at position 1 sends it to expert 2 in layer 0 with a gate of 0.995, and that expert has three units that stay dead for everything except T4. Positions 1 of T0 through T3 also go to expert 2, so those dead units are dead there as well, which I've already measured. Next I'm setting up the regression reference: I'll take the original model's generated outputs, using the original weights, as the baseline to compare against.



---

I'm checking whether the numpy str_ values from choosing the alphabet are causing the "arrays used as indices" error, since rand_x used the same kind of choice without trouble. I'm also wondering if the problem is somewhere in how the generate call receives its arguments.

I'm going to debug it from here, since the passing call to generate looks fine on its face.



---

I'm checking why generate fails with three items, since an earlier two-item call worked. I'm wondering whether the tags need to be integers, and whether the W0 copies are causing the problem, so I'll test generate with the same weights.

I'm comparing the call against W0 to see whether the difference is the weights themselves.



---

I'm wondering why generation is still broken even with the weights loaded, and whether I accidentally overwrote a global that generate depends on. I reassigned `V` from a token list, and I suspect generate expects a vocab mapping like `idx` or `V`, so I'm checking which names it reads.

I'm checking whether `generate` reads any other globals besides `V` and `idx`, like `E` or `dig`, which I also reassigned, so I'm inspecting its `co_names` to see exactly what it depends on.



---

I'm trying to restore the global `L` that I accidentally overwrote in the router margin loop. I'm going back over what `generate` expects from it, weighing whether it's the prefix length or the output token count, and checking the `SEQ` constant to narrow it down.

I'm settling on L = 8, the length of x, and then I'll rerun generate and compare it against the earlier outputs: identity for T0 and x+1 for T4.



---

I'm checking whether disabling slot 9 in layer 1 breaks anything, and it doesn't, since the other slots still show 400 each. Slot 4 might be worth a look too, but one is enough for now. I also want to rerun the check on more samples later. The plan is to make layer 1 slot 9 the new T4 expert, redesigning its router weights so it only fires on a T4 signal, which I'd build from layer 0 expert 2.

I'm considering whether the slot 9 router could separate T4 more strongly, since slot 9 is now free. The idea is to scale the attention to position 1 across heads so the signal stays bounded, and to check whether the layer-1 queries align with that.



---

Ruling out a single key direction as a way to steer attention to position 1, since the query projections don't share a strong common pattern. I'm now looking at whether the layer-1 queries at output positions, built from the residual stream that still carries token and position embeddings, could be used to reach that position instead.

Checking the layer-0 queries next: the 71 positions from 10 to 17 with their tokens, looking for a single key shift that gives a large enough score for all of them. The layer-1 route already looks too weak, since the smallest projection is only about 0.14.



---

I'm getting weak margins here, about 0.75 for head 0 and 1.15 for head 2, so I'm considering whether a max-margin direction would do better. That would be an LP over weight-derived vectors, but I'm checking it against the rule that forbids fitting to example inputs or activations, and I can't tell yet whether it falls inside or outside that restriction.

I'm working out how to get a strong enough signal from the tag at position 1 into the output positions. If the key there is made large along a useful direction, head 2 could attend to it strongly, but the needed change is roughly 70 in magnitude, which may leak into other heads' values and the layer-0 router. I'd still like to reuse the old T4 machinery even though it's being replaced.

I'm thinking about whether to keep the old T4 mid1 approximately intact, since copying expert 7 into slot 9 depends on it. Hijacking layer-0 head 2 would damage that copy path, so I'm looking at other options, like the attention sinks at position 0, or keeping the key change at position 1 small by placing it in the low-singular subspace of the layer-1 key weights.

Checking whether attention to position 1 stays strong enough across all positions: I'm looking at the minimum over positions of the best head's attention weight, since the means look fine but the minimums drop to zero for each head.

I'm checking whether a shared output direction could work across heads, since each head's value-output map spans a different 64-dimensional subspace. Those subspaces generically don't intersect, so any common signal would have to be read as a combination of the heads rather than a single shared vector.

I'm checking whether the summed attention from all four heads to position 1 stays positive at every T4 output position, since that's what a shared readout signal would depend on.



---

I'm checking how the attention heads route information at each position for these items. Several of them barely attend to position 1, and some of the later output positions are near zero, so that path isn't reliable. I'm wondering whether the tag information can reach the output positions more directly through the x positions instead, since layer 1 head 3 seems to copy the relevant tokens forward with high weight.

I'm considering whether a constant signal placed at the x positions could reach the outputs through layer 1 head 3 with a reliable lower bound. A uniform key shift across x positions would leave attention among them unchanged, so the main question is how to get that signal into those positions only for T4 at layer 0, since the earlier attention to position 1 there isn't dependable either.

I'm looking at whether the tag signal can be strengthened at position 10, since layer-0 head 3 only gives it a weak path there, around 0.17 at minimum. I'm considering whether boosting the value at position 1 along that head's directions could make the signal reliable, while keeping the key directions of the layer-0 heads unchanged.

I'm considering whether a large perturbation in the token embedding could make the tag signal reach the output positions, since some of the attention paths are too weak to rely on. The catch is that a big change would also shift the keys and alter which positions get attended, so I'd need a direction that changes the keys only slightly while still boosting the values.

I'm weighing whether a fresh decoder for the digit in slot 9 would be cleaner than keeping the old T4 internals, since heads 1 and 2 already carry the digit info from the x positions. Starting from layer 0 might avoid the interference that comes from layer 1.

I'm working out how big the digit signal is compared with the interference: for each digit, the norm of its centered vector passed through the two copy heads' value-output maps. I also want the size of the layer-1 attention and MoE noise it would have to beat.



---

I'm estimating the digit signal at around 5 to 7, with a gap of about 8 between digits and a mid-layer norm near 50. Each random filter picks up noise of roughly 3, so the matched-filter score difference sits around 5 to 6 against a noise spread of about 4 on the difference.

I'm reconsidering the estimate: the old model's expert 7 does better because it was trained to whiten, so reusing that trained machinery looks appealing. The open question is what carries T4 identity in a way the trained network can tell apart, and the network itself seems to do this, since the final output separates T4 from T7 cleanly.

I'm now checking whether a layer-0 head can carry the +1 shift for digits, the way the letter case seems to use a +3 shift. If one head's value-output mapping turns digits into their successor, it would explain the T4 behaviour, so I'll compute each head's contribution to the output logits at the T4 positions and see which one gives x+1.



---

I'm working out how the first-layer heads map digits: one head seems to add 1 to some digits and double others, so I'm checking each digit's output against both rules.

I'm noting that the digit mappings are superpositions of x+1 and 2x, so the experts have to use the tag to tell them apart, though that doesn't directly help here. Next I'm considering where spare capacity sits: tok_emb[T4] can be changed freely, layer 1's slot 9 is unused, and a few dead units exist in layers 0 and 1. I'm looking for a way to detect T4, either through a nonlinear feature or through attention to position 1 or the x positions.

I'm checking whether attention from all layer-0 heads at the x positions, plus layer-1 heads at the output positions, could carry the tag signal. At the SEP position, attention to position 1 sometimes sums to zero, but head 3 in layer 0 still picks up at least 0.17 there. A more robust idea is a ReLU unit with a large gain, so that the weakest T4 signal still clears the noise from other tags, accepting that this distorts keys for T4 but not the digit decoding.

I'm considering whether layer-0 MoE at the x positions could decode the digit cleanly, since the token embedding dominates there, but any T4-specific code at those positions would need T4 detection first.

I'm going to measure the size of each component feeding into layer 1's residual at the output positions, starting with the layer-0 MoE output, to see which parts dominate the digit signal.

I'm checking the size of the layer-0 MoE contribution and the layer-1 attention output to see how much each one shifts the residual.



---

Layer-1 attention contributes a large component, mostly from the position-1 tag value carried through the heads that attend there, plus head 3 copying the token embeddings from the output-0 positions. Head 3 is pulling in the token embedding (norm around 11) and pushing it through its value-output map, and the position-1 attention terms are part of that too. I'm about to work out how these pieces combine.

I'm setting up a zero-forcing filter: I'd project out the interference from layer-1 heads attending to position 1 and the SEP/BOS positions, since those contribute fixed vectors per head. The variable part is the head-3 copy, which carries digit information mixed with position-dependent junk. My plan is to build signal templates for each digit, remove the span of the known interference vectors, and measure how much decoding accuracy survives.



---

Zero-forcing gets about 96% accuracy per position, but I need roughly 99.9% per position across the 8 positions for 1000 items. Adding more interference vectors, like the VO paths of layer-0 heads, could add structure, though too many might wipe out the signal. I'm also wondering whether a non-linear decoder that uses the existing final logits as a feature would work better.

The old model's output at that step already gives x+1 cleanly for T4, so the layer-1 expert is what does the cleanup. With slot 9 free, I could add a new expert as a copy of expert 7 with its hidden units remapped. The catch is that the router has to recognize T4 first, and detection is the open problem in both approaches.

Detecting T4 from the mid-layer outputs is hard because the direct tag signal from the attention heads is variable and sometimes zero, so I'd need the tag information to reach the x positions indirectly through layer 0 and layer 1.

Tag detection is the weak point: the direct tag signal into the x positions varies a lot and is sometimes zero, so I'm considering a small change to T4's token embedding to boost it. That would perturb the existing T4 machinery only slightly, which might be tolerable given its margins. A dead-unit route through position 1 could work too, but at the SEP position the attention heads mostly read x1, so the value path there is effectively zero.

I'm checking how the SEP position gets its tag information: every head there attends to x1 at position 2, so the signal has to come through the layer-0 output at that position.

I'm weighing whether to boost the T4 tag signal by perturbing its token embedding slightly, since the direct tag attention is weak or zero at the SEP position, where every head reads x1 instead. Any indirect route through layer-0 and layer-1 attention to position 1 depends on attention weights that vary a lot, so I'm not sure a clean fix exists without touching shared weights.

I'm looking for a key perturbation that raises the attention score toward position 1 across all the output positions, and I'm checking whether the position-dependent query parts can be made to share a common direction while the token-dependent parts stay constant.

I'm picking a value-path perturbation for head 3 of layer 0: making the score at position 1 dominate for T4 queries, then choosing a small change to T4's embedding that lives in the null space of the key projection, so the attention shift doesn't disturb the other tokens.

I'm working out whether the layer-0 head's key can be shifted so position 1 wins the attention for T4 queries, with the shift kept out of the other heads' keys. The open question is whether the copy-of-expert-7 route still works once the T4 embedding changes, and that has to be tested. The router for slot 9 would then read that shared T4 signal at mid-layer.

I'm sizing the router's T4 margin: the slot-9 logit has to beat the other tags' logits by enough that the signal clears the threshold, which means the projected T4 signal needs to sit well above the bias cutoff.

I'm estimating the size of the v3* perturbation, about 30 to 40 at the output positions against a mid-layer norm near 50, and that looks large enough to disturb the layer-1 attention queries. The copy-of-expert-7 route may not survive it. I'm considering restricting v3* to directions with low gain through Wq1, the bottom singular directions, and keeping its effect on the layer-0 router and experts small as well.

I'm considering whether the constant v3* shift can be absorbed into the copy-of-expert-7 biases, and whether choosing v3* in a low-gain subspace of Wq1 and the layer-0 router keeps the side effects small.

I'm considering whether v3* can be kept out of the layer-0 routing and expert paths, since those would be hard to compensate for. Another option is to have the signal appear only at the mid-layer by hijacking a layer-1 head, though the layer-1 queries are harder to enumerate and would need to be measured.

I'm considering whether the layer-0 head's key shift can be avoided by letting a different head carry the T4 signal, though that would require measuring the layer-1 queries first. Another option is to accept the heavier disturbance and build a fresh decoder for the T4-only regime, placing it in the layer-0 MoE at the output positions.

I'm looking at whether the layer-1 heads could all be pulled to position 1 for T4 outputs, which would make mid1 much cleaner for the decoder, though that would also mean changing what the layer-0 MoE does at those positions.

I'm considering whether layer-0 heads 0 and 3 could be pinned to attend position 1 so that only heads 1 and 2 copy the x tokens. That would leave the output-position residual mostly as the shifted y token, the position embedding, and a constant, which would be easy to decode before the layer-0 MoE adds its own changes.

I'm thinking about whether all four layer-1 heads could be pinned to position 1 at the output positions, which would leave the head-3 copy of x as the only variable input to the decoder.

I'm checking whether, once all four layer-1 heads are pinned to position 1 at the output positions, the decoder input becomes a deterministic function of the previous token, the position, and the current input. The leftover worry is whether the layer-0 MoE scrambles that information, but the residual stream still carries the copied input linearly, so the decoder should be able to read it.

I'm considering using the previous output token as an input signal: at output position 9+j, the token fed in is y_{j-1}, which for T4 equals 3·x_{j-1}, so the earlier answer itself carries information about the input.

I'm wondering whether the layer-1 expert 7 units that only fire for T4 could be used directly, since T4 might be separable from the other tags through their activation pattern. I'm not sure the routing alone separates them, so I'd need to check that before relying on it.

I'm checking whether any of the 23 T4-only units in expert 7 respond selectively to particular digit values. For T4 positions routed to that expert, I'd measure each unit's mean activation per x_j, and if some units track a specific digit, their output weights could be rewired toward 3·d rather than d+1.



---

Distributed code, not clean detectors. One idea is to have slot 9 reuse the router column of slot 7, so it wins whenever 7 would, though that would erase any tag separation.

I'm considering how to inject a T4-specific signal into the model, since nothing clean separates T4 from T7 within slot 7's population. My current plan is to add a small perturbation along tok_emb[T4] and trace how it propagates to the mid-layer outputs. Next I'll estimate the total path weight from position 1 to the output positions, counting both direct attention and the indirect route through the x positions, and then test the copy-of-7 routing idea with compensation for constant shifts.

Now I'm working out how the paths from position 1 combine: direct layer-0 and layer-1 attention, plus the indirect routes through the x positions, each with its own value-output map. If the path images are roughly orthogonal, the total score should be a sum of attention weights times squared image norms.

I'm checking the minimum total attention mass flowing from position 1 to each T4 output position, summing the direct layer-0 and layer-1 weights with the indirect routes through the x positions. If that minimum is reasonably large, a scaled perturbation could produce a detectable signal, though it would also shift the attention keys at position 1.

I'm going to compute M first: the total attention mass flowing from position 1 to each T4 output position, summing the direct layer-0 and layer-1 weights with the indirect routes through the x positions. If its minimum is large enough, a scaled perturbation could give a detectable signal, though it would also shift the attention keys at position 1.



---

Mass on the indirect path through layer-1 x positions to layer-0 pos1 looks large, at least 1.9 in total, but different heads compose different matrices, so it's incoherent. I'm considering a cleaner route: writing a T4-specific vector into out0 at every position, both x and output, via layer 0.

I'm checking whether the residual stream can carry the T4 signal directly: if the vector s sits in out0 at output positions, it passes through layer 1 with coefficient 1, unlike the attention path, which only weights it by the attention mass. But layer 0 attention at output positions gives no guaranteed direct mass, so that route fails too. I'm wondering whether routing in layer 1 could key on T4 or on the copy-of-7 domain instead, though a single linear routing step may not allow that.

I'm working out whether the routing at layer 1 can be keyed on the T4 readout by shifting slot 9's weights toward slot 7's. Positions that don't match T4 would then never pick slot 9, since 7 already beats it there, while T4 positions above the threshold would switch to it. The catch is that T4 positions below the threshold keep their old route and still fail.

I'm checking whether the routing can be keyed on T4 by shifting slot 9's weights toward slot 7's, so it only wins where the T4 readout is high. The separation has to hold globally, since the logit gap only softens the threshold, and for most positions slot 7 already sits well below the winner.

I'm checking whether a two-feature linear test works: the logit-7 margin plus the readout g·mid1, with a threshold that sends T4 positions to slot 9 and leaves the rest alone. The plan is to tabulate both features for every output position and look for a γ and θ that separate them.

I'm weighing whether the threshold for routing to slot 9 can be chosen from principled quantities instead of by eyeballing the scatter, since picking it that way is closer to fitting against my own sample inputs than to a real derivation.

I'm weighing whether the threshold for routing to slot 9 should come from principled quantities rather than from eyeballing the scatter, since choosing it that way leans toward fitting to my own sample inputs.



---

I'm weighing which input is cheapest to manipulate to create a T4 signal: the T4 token embedding on its own, or the three dead units in expert 2 of layer 0, which could be made to fire only on T4's position-1 input.

I'm checking whether the three dead units in expert 2 can be tuned to fire only on T4's position-1 vector, with a large negative bias so they stay dead at every other position routed there. Then I'd look at whether layer-1 attention can reliably carry that signal from position 1 to the output positions, since attention to position 1 varies, bottoming out at position 10.

I'm checking whether the attention gain could be made to work across all output positions: for each one, I'd look at which head has the strongest projection onto its mean T4 query direction, and whether a scaled key shift toward pos 1 would push that head to attend fully. The tricky part is whether a 256-dimensional key offset can be realized for several heads at once through the inverse of the key projection, since that inverse may have a large norm.

I'm checking whether the key-shift approach still holds when every head is pushed onto position 1, since then the layer-1 attention output would be the same constant at every output position. That would leave the digit information to come only from the layer-0 residual stream, so I'd want to see how accurately the digits decode from that output with zero-forcing.

I'm considering whether the hijack can be limited to heads that reliably attend to position 1, since forcing every head would make the layer-1 output constant across positions and leave the digit information only in the layer-0 residual stream. That residual could still be decoded with zero-forcing, but the main question is how much junk the heads that aren't hijacked will add. Precision matters here: every item across 1000 tests and 8 positions has to come out right, so I'm aiming for roughly 95 to 99 percent accuracy per item.

I'm thinking about the zero-forcing decoder at layer 1, slot 9: the digit information in mid1 reaches it through layer-0 copies and layer-1 head 3, both linear in the token embedding, with other heads adding interference. Since a single hidden layer can do per-digit detection with thresholds and a linear readout, I'm considering whether a two-layer decoder inside that slot would be more reliable.

I'm considering whether the layer-0 heads can be handled one at a time: heads 1 and 2 left alone so they keep copying the token signal, while heads 0 and 3 get redirected to attend fully to position 1 for T4.

I'm working out how the head 0 and head 3 projections could be pushed toward position 1 for all output positions, using a direction that is orthogonal to the token-embedding variation and lines up with the positional part of the query. Once that holds, the layer-0 output at each position would be a fixed combination of the previous token, the position, and the copied digit from heads 1 and 2, with heads 0 and 3 contributing only constants.

I'm weighing whether the layer-0 router could be steered to a fixed expert for T4 by making a constant offset from the hijacked heads dominate. Then layer-1 attention would pull in whatever comes from the input positions, and the slot-9 decoder would still have to filter out that leftover interference.

I'm considering whether the layer-0 MoE could itself be neutralized for T4: if the large constant from the hijacked heads drives every unit of the routed expert below zero, that expert would output only its bias, leaving the output positions clean.

I'm checking whether the constant from the hijacked heads could push every unit of expert e* below zero for T4, which would leave that expert outputting only its bias. That depends on a 256-dimensional cone condition, and with 256 constraints in a 128-dimensional range the feasibility is roughly a coin flip with tiny margins.

I'm considering a layer-0 approach for T4: shift the T4 token embedding so heads 0 and 3 attend fully to position 1, while heads 1 and 2 keep copying the digit, and then build a fresh zero-forcing decoder in slot 9 to read the digits out.

I'm checking whether a constant added by heads 0 and 3 could serve as the T4 signal itself, carried straight into mid1, with a decoder in slot 9 filtering out the leftover junk from the other heads. Per-position accuracy would need to be very high, around 99.9 percent, which I'm not sure is reachable. I'm also comparing that against keeping the copy-of-7 mechanism and adding detection on top, where the perturbation from the detection step would change mid1.

I'm considering whether a tiny perturbation could be made detectable through a nonlinear step. The router in slot 9 is linear, so it can't amplify anything on its own. Layer-0 experts at T4's output positions route to experts other than expert 2, so there's no spare capacity there to exploit.

I'm weighing whether a minimal perturbation could carry the T4 signal, since the router in slot 9 is linear and can't amplify anything by itself. The alternative would be a nonlinear detector inside slot 9, routed to for T4 and T4-like positions, though that still needs the signal to exist in the first place.

I'm checking whether the dead units in layer-0 expert 2 can be set to fire only for T4 at position 1, so that the change lands only in out0[1]. The catch is that any change to position 1's key in layer 1 would leak into attention, so I'm looking for a shift Ω that barely moves the keys, by placing it in the weakest singular directions of the key projection with gains around 0.05 to 0.1.

I'm considering tweaking the token embedding of T4 in directions that leave the layer-0 attention keys unchanged but shift the values, so the signal reaches position 1 through the existing attention paths, both directly and via the x positions in layer 1. The catch is that the contributions arrive through different value maps, so they won't add up coherently.

I'm now laying out three possible paths a small perturbation from the T4 embedding could take: directly through layer-0 heads that attend to position 1, indirectly through layer-1 copies of those positions, and through layer-1 heads reading position 1's modified residual.

I'm weighing a different route: rather than nudging attention patterns, I'd change the layer-1 attention itself so the signal comes from how a head reads position 1.

I'm considering whether the BOS token could carry the signal, but it's shared across all inputs, so that won't distinguish T4. I'm also checking the PAD token, though it never appears in these sequences. Another thought is to make T4's embedding resemble another tag's so the existing circuitry computes something useful, but none of the obvious matches give a 3x result, and Caesar-style shifts on digit tokens wouldn't either.

I'm considering whether the router for slot 9 could be steered toward T4 by changing T4's tag embedding, so that it favors slot 9 while its other features stay roughly the same.

I'm considering whether a direction w could carry the T4 signal on its own: if the tag change shifts mid1 along a direction where other tags have very little variance, the slot-9 router could separate T4 from the rest without needing a nonlinear detector.

I'm turning over the idea that the router could be pushed toward T4 through some nonlinear signal already present in the network. Layer 0 doesn't help, since T4 and T7 route to the same expert set there. I'm considering whether the model could be fed back its own generated tokens as an alternative source of the signal.

I'm settling on a heavier approach for the T4 output positions: hijack the layer-0 heads hard, then use a decoder at layer 1 that accounts for the interference from the other heads.

I'm working out the output-position mid0 as a function of the previous output token, the position, and the copied digit, which gives roughly 800 distinct input combinations. From there the layer-1 query at each output position depends only on that triple, while the keys from BOS and the T4 position are fixed.

I'm checking how the remaining layer-1 heads would read position 1 if they were all hijacked to attend there, so the output positions get a mostly deterministic mix of the previous output token, the position, and the copied digit. The leftover nonlinear junk from layer-0 MoE would still be present, but it depends only on those same three inputs, so it could in principle be fit exactly.

I'm checking whether the decoder can be verified exhaustively over the roughly 800 input combinations, so the margins hold without fitting anything. For the layer-1 hijack, I'd average the 800 queries per head to pick each Δk direction, then solve for the pos-1 perturbation Ω that delivers all four key shifts at once.

I'm working out how the T4 position-1 output Ω could be produced: one of the dead units in layer-0 expert 2 would fire only for T4 at position 1, and its output row could be scaled to deliver Ω. The catch is that the large value vector at position 1 would then dominate the slot-9 decision, which may be useful for routing but has to be checked.

I'm weighing whether the layer-0 hijack is needed at all: without it, heads 0 and 3 would pull in variable positions, so the output would depend on more than the previous token, position, and copied digit. With it, the function stays clean enough to verify exhaustively over the roughly 800 input combinations.

I'm checking whether layer 1 can be fully hijacked so every head attends to position 1, which would mean the output positions never need to read the x positions at all. The layer-0 heads that copy x_j would still need to be robust, and since δ is orthogonal to their keys their attention should barely change, so any leakage from other positions should stay small.

I'm setting the T4 embedding shift δ so it changes only the layer-0 heads 0 and 3 keys, leaving heads 1 and 2 untouched, and checking that position 1 still routes to expert 2.

I'm setting the dead unit in layer-0 expert 2 so it fires only at T4's position 1, with its output row scaled to deliver the Ω shift. Then I'll set the layer-1 key at position 1 to match the mean direction of the enumerated queries for each head.

I'm now sizing the layer-1 output-direction term: the T4 position-1 shift Ω has to be solved so the keys come out right, and its norm could be large because of small singular values in Wk1. I'm also setting the slot-9 router to read along the direction Ĉ, so a large constant from T4 separates it from the other tags.

I'm setting up the slot-9 expert: each digit gets a ReLU unit fed by a filter on the mid-layer state, with a bias that cancels the constant T4 offset so only T4's outputs activate it. Those units then write the logit pattern for the target digit.

I'm sizing the slot-9 logit offset: the constant C pushes all digits the same way, so I'd subtract its visible part from slot 9's output bias, since the gate is near 1 once the router is strongly on.

I'm setting the decoder threshold at 0.5, so the correct digit's unit dominates and a slightly active wrong unit only adds a small penalty. Since the input is effectively a function of the previous token, position, and copied digit, I'd verify the decoder on all those combinations, though leakage from the attention heads means I should also spot-check random samples.

I'm checking whether the decoder still works once the layer-0 MoE junk is added in, since that term depends on routing and could break the clean separation. I'll verify the decoding margins over all the input combinations and spot-check random samples to account for leakage from the attention heads.

I'm checking whether layer 1 stays robust when every head attends to position 1: the query-key dot products at T4 output positions need a wide enough margin over the other keys to keep attention near one, and the raw scores could be large enough to matter.

I'm estimating the scale of the layer-1 key shift: with raw attention scores that can reach 10 to 20, the target dot product has to be large enough that the pos-1 key wins by a wide margin. Taking the singular values of Wk1 into account, the needed Ω could be around a few hundred in norm, which would make the resulting value contribution C also large, though it only affects T4.

I'm checking that the layer-1 hijack is still clean, since the leaked attention to other positions scales only by about e^-10 and so contributes very little to the slot-9 input.

I'm checking whether layer-0 heads 0 and 3 can be hijacked at all, since a mean-direction design gives head 3 a negative minimum projection. I'm considering a direction chosen to maximize the minimum projection over the 71 queries, likely via a small LP or QP.

I'm settling on a closed-form direction for the layer-0 head 3 hijack: make the token-embedding part of the query constant by projecting it out, so only the positional part varies, and then pick the direction that maximizes the minimum projection over the positions 10 through 17.

I'm checking whether projecting out the token-variation directions can give a direction that keeps all positions 10 through 17 clear for the head-0 hijack, and then whether leaving head 3 unhijacked would leave too much context-dependent junk in the layer-0 output.



---

I've got the orthogonal-direction minimums for both heads, and I'm noting that SEP at position 10 isn't in that design but still sits in the full set, which is fine. Next I need the key magnitude that gives attention to position 1 a weight near 1, so I'm checking the typical scaled scores of the other keys in layer 0 to see how far they sit from it.

I'm working out how large the key shift has to be so position 1 gets a weight near 1, by taking the maximum score other positions can reach against each query. From there I'd solve for the per-head key targets and the residual change δ that produces them, but δ might be large enough to leak into position 1's values for heads 1 and 2.

I'm reasoning about the remaining heads: the ones pushed away from position 1 won't leak through their values, and layer-0 keys and values at the digit positions stay as token-plus-position embeddings. Now I'm turning to how position 1 itself is computed in layer 0.

I'm checking whether position 1's own layer-0 output can stay fixed even though δ changes its query and router, since I can just compute out0[1] for T4 and use it directly in the layer-1 key constraints.

Now I'm checking whether the 512 constraints from layer-0 and layer-1 keys can fit in the 256 degrees of freedom of δ, which they can't, so I need another source of freedom. I'm looking at whether the layer-0 expert-2 dead unit can inject the extra signal into position 1's output, though routing under a large δ might push position 1 off expert 2.

I'm settling on whether the key shift can be split across heads: the 256 constraints from fixing every head's key change all along d look unavoidable, and dropping the repel side for heads 1 and 2 still leaves 256 constraints.

I'm checking whether the layer-0 expert routing at position 1 can be steered so that its dead units supply the extra degrees of freedom I need, since δ alone is fully pinned by the layer-0 key constraints.

I'm checking whether layer-1 attention can be made harmless instead of hijacked, since the layer-0 key constraints already pin δ. Then I'd look at the layer-0 outputs at the other positions to see what layer 1 would actually attend to.

I'm checking whether hijacking only heads 0 and 3 in layer 0 frees up enough of δ, since heads 1 and 2 would keep their keys unchanged and only the projection along d for heads 0 and 3 would need to be fixed, leaving roughly 126 free dimensions.

I'm treating the key shift for heads 0 and 3 as soft rather than exact: a large component along the target direction d plus a small leftover term w that only adds bounded noise to the scores. That leaves δ free in the directions that don't move those projections much, so the remaining degrees of freedom aren't fully pinned.

I'm settling on parametrizing the key shift: δ lives in the 128-dimensional null space of the heads 1 and 2 key projections, and within it the heads 0 and 3 key changes map one-to-one, so fixing those exactly would pin δ down entirely and leave only the small leftover terms as slack. Then I'm looking at whether out0[1] can be steered toward the layer-1 hijack direction, though with δ that large it isn't clear how the MoE output at position 1 will shape it.

I'm considering whether layer-1 attention could be left alone instead of hijacked, since steering δ to fix out0[1] would push its keys and values at position 1 to arbitrary magnitudes that would then leak into the output positions. I'm wondering whether a "dead zone" in the layer-1 key and value projections could absorb that change.

I'm weighing whether layer-1 attention could be left to hijack position 1 instead, with δ making out0[1] large so the attention sign at each head stays consistent across output queries.

I'm considering whether the dead units in layer 0's expert 2 could inject the extra signal without changing δ, but routing at position 1 might move away from that expert under a large shift.

I'm going back to the idea of skipping the layer-1 hijack entirely: keep T4 routed to expert 2 so δ stays zero, and use the dead units to inject the signal into out0[1] for T4 alone. To set that up, I'd estimate each head's mean query direction from T4 activations, since the context-dependent queries can't be enumerated, and then check the minimum projections over T4 only, which might be better than the all-tags numbers.



---

I'm checking whether head 2 in layer 1 can be redirected: the mean-direction projection of the T4 queries has a positive minimum, so a key at position 1 scaled by a large λ should make every T4 output position attend to it. That would give each of them the same constant value vector, which could serve as a routing signal for T4.

I'm weighing the cost of hijacking head 2: it would lose its diffuse attention for T4, and the other heads would leak value junk unless I constrain their keys and values, which overshoots the 256 available dimensions. I'm leaning toward prioritizing the keys of heads 0, 1, and 3 plus the head-2 target, and accepting some variable leakage from their values.

I'm settling on how to handle the mean-direction statistic: it isn't least squares or regression, so I'll use it sparingly and prefer weight-derived directions where I can. Next I'm weighing a copy of expert 7 with a permuted output and pass-through units, and the bias compensation needed to cancel the change in head 2's output.

I'm working out how to make the copy-of-7 path robust to that perturbation: since V is constant across all T4 positions, I can cancel it exactly in the expert's bias rather than measuring the old head-2 output from data. The remaining question is whether the magnitude of V, which grows with the key scale, stays manageable.

I'm now weighing whether the value constraints on heads 0 and 1 can be relaxed, since keeping both their keys and values fixed overshoots the 256 available dimensions. I'll check which of the remaining constraints actually matter for preserving the existing T4 behavior and for detection.

I'm settling on a least-norm design: choose the hijack key Ω to minimize leakage into heads 0, 1, and 3 (and the value path of heads 0 and 1) while forcing a large projection onto head 2's target direction. That turns into a weighted solve on the weights themselves, not on data. The resulting value vector V then depends on how large Ω has to be.

I'm settling the injection side: the dead units in layer 0 expert 2 will have their weight set along the T4 position-1 representation, with a threshold so they stay off at every other position where that expert fires.

I'm checking whether the dead units in layer 0 expert 2 might also fire at T4 positions, since I'd only verified that they stay off for non-T4 data. Then I'll set the unit's output row to the hijack key, and route slot 9 by projecting the constant value direction with a negative bias.

I'm weighing a fresh decoder for slot 9 against a copy of expert 7, and I'd compare them both. For the copy, I'd keep expert 7's units with their weights adjusted to cancel the constant value V exactly in the bias, and route the output through a linear map that permutes the logit contributions.

I'm checking whether the copy-of-7 expert still holds up on T4 positions once the head-2 perturbation and dropped units are accounted for, and I'm planning to force T4 routing to expert 7 in the old model to test its accuracy there. I still need to settle how to handle the gate: expert 7's gate varies per position, so I can't simply set the new gate to 1.

I'm checking whether the gate for expert 7 can be replaced by a constant: if its typical value on T4 positions sits near 0.9, then setting the new gate to 1 shifts the contribution by about 10%, which the old margins might absorb. I could also design the slot-9 gate to vary, since its router logit depends on the constant value direction.

I'm going to test the copy-of-7 idea first: in the old model, force T4 positions to route to expert 7 with gate set to 1, and check whether it still gets x+1 right. If accuracy holds at 100%, the permuted copy should work in principle.



---

Forcing every T4 output position to expert 7 at gate 1.0 already gives 100% accuracy, so slot 9 as a copy of expert 7 reproduces the old behavior. For the new behavior I'm going to permute the final logits, so I'm working out how the old logits relate to the permuted target.

I'm working out the mapping from old to new logits: the permutation sends old answer x+1 to new token 3x, so new[π(s)] = old[s]. The bias b_out has to be compensated too, so the expert must subtract its own contribution to match the permuted target.

I can use one ReLU unit per rank dimension instead of two: offsetting the pre-activation by a large constant B keeps it positive, so the unit stays linear, and subtracting B afterward recovers the exact value. That cuts the unit count to about 9 or 10, with the offset constant folded into the bias term.

Checking whether the head-2 hijack can be avoided, since routing to slot 9 might need it. The residual now includes V, so the constant V@N term folds into the bias, and V's direct logit contribution also stays within the perturbation that the 5.75 margin has to absorb.

I'm checking whether the residual's V term adds a constant logit bias for T4, since that would shift the old-like argmax. To avoid that, I'm subtracting V's direct contribution from the expert's output, which folds into the bias term.

I'm deriving the correction term for slot 9: the expert has to subtract the residual's V contribution and fold in the bias adjustment, so that its output matches the permuted target. Once that's in place, the remaining question is how the residual's V term shifts the logits.

I'm checking whether the residual's change from head 2 matters, since replacing head 2's output with the pos-1 value shifts the old logits. I'm considering compensating for that shift with its mean, though I haven't settled whether that works. I'm also wondering whether changing only the value at pos 1 and leaving the keys alone could do the detection instead, but pos 10 gets zero attention to pos 1, so that doesn't hold.

I'm now planning the next step: computing the mean T4 query direction for layer-1 head 2 from the random data, since the hijack leaves output-position queries unchanged. Then I need to pin down how large the key shift must be so the target position's score clears every other position by a 12-point margin.

I'm choosing the perturbation Ω for head 2's input so the key shift points along the mean query direction, minimizing its side effects on the other heads' keys and values. The residual term from head 2's key and the weighted value terms go into the penalty, so the cost stays explicit.

Now I'm working out the head-2 hijack in detail: computing the perturbation Ω that shifts head 2's keys along the mean query direction while minimizing side effects on the other heads. Next I'll set the head-2 output at T4 positions to the new value, inject Ω through a dead expert unit at position 1, and then set up the router.

Next I'm sizing the slot-9 expert: its value units have to dominate the other slots along the V̂ direction, so I'm checking whether |V| is large enough or whether λ needs to go up, knowing that pushes Ω and the leakage up with it. After that I want to look at the dead units in the layer-0 expert 2, since they may also have T4 activity.



---

I'm checking which units fire weakly for T4 and finding that unit 221 is silent everywhere. At position 1, the T4 projection is 19.4 against a best competing value of 13.6, so the margin is reasonable. I still need to check how the other tags behave at that position.

I'm checking the margin at position 1 for the other tags, and I'm going to see whether a tail to about 15 still leaves the margin fine. Then I'll compute d_2 and the key requirements.



---

I'm aiming for a margin of 15, so I'll try a λ around 100–150 and settle on 150 to leave room for unseen cases. For head 2 that means a key change of magnitude 150 in its 64-dimensional key space. Next I'm turning to the constrained least-norm computation for Ω, starting with the key-side effects on heads 0, 1 and 3.

I'm checking the remaining head-2 junk term and the value leakage through heads 0 and 1, both of which I'll keep weighted lightly. Then I'm setting up the constrained minimization that pins Ω's effect on the head-2 key change to λ, and solving it in closed form to see what norms come out.



---

The leak estimate is the concern here: a key change of about 20 on the other heads could push the score change up to roughly 30, which is far too large to ignore. So the head-2 key direction needs a big Ω, around 300, because its gain along that direction is weak compared with the others. The real issue is that the Wk1 heads mix together, so getting a strong head-2 key while keeping the other heads' keys small means Ω has to be large. I'm checking whether the 256x256 Wk1 is invertible, since that bears on whether the mixing can be undone.

I'm weighing an exact solution: setting Ω to the inverse of Wk1 applied to the head-2 direction zeroes out the other heads' key changes, but it would make the value changes large and variable, which would leak junk into the copy-of-7 output. Hijacking heads 0 and 1 as well runs into the fact that their mean query projections are negative, so a single direction can't control them reliably. I'm going to consider hijacking only head 2 and keeping the other heads' keys effectively unchanged.

I'm constraining the other heads' keys and values to stay unchanged, which leaves the head-2 key free to be written as a scaled copy of d2 plus a residual j that I can tune. The plan is to pick j, the 63 dimensions orthogonal to d2, so it minimizes the value leakage into heads 0 and 1 while keeping its score effect on head 2 small. I'll set this up as a least-squares problem over those weights.



---

I'm finding that the value leakage in heads 0 and 1 is around 50-60, which is too large, so hijacking through the position-1 key in layer 1 won't work cleanly. I'm going to step back and look at the problem afresh, using the P-permutation idea: I want the final T4 logits to equal P applied to the original T4 logits, which amounts to changing what out1 means for T4. I'm wondering whether I could apply P at the input embedding level of the output tokens, though that doesn't look promising.

I'm considering whether the permutation could instead live in expert 7, with the router steering T4 positions there and moving T7, T5, T6, and T0 elsewhere. The difficulty is that T4 and T7 router logits overlap in a narrow band, so I'd need a second feature to separate them, and the weight-derived features I've tried so far haven't worked.

I'm wondering whether the permutation could instead be built into the expert itself, where nonlinear units would need to detect T4 from the residual and map the old answer to the permuted one. The catch is that the expert can only recover tag information if the features already separate it, and I don't have a clean way to fit that without tuning.

I'm looking at a layer-0 version of the hijack, where changing the token embedding for T4 shifts the keys and values of every head. That would bring the same leakage problem back, so I'd need to check how big the shift is before deciding whether it's workable.

I'm checking whether hijacking the layer-0 head with the cleanest key projection would work, and noticing that the heads I'd leave alone attend to position 1 only weakly, so any value leakage might be small enough to tolerate.

I'm checking whether the layer-0 hijack would still hold up, since it would rewrite the residual stream at position 1 and could disturb layer 1 there. I'll need to simulate the forced-7 margin under that perturbation before deciding.

I'm considering cancelling the leftover shift at position 1 directly: the dead units in layer-0 expert 2 could output the negative of the change, so out0[1] goes back to its original value. That would mean computing the exact correction from how mid0[1] changes, which is deterministic.

I'm working out how to cancel the shift at position 1 exactly with one unit of expert 2, since the T4 vector there is fixed and the correction can be computed. The open concern is routing: the large change could push position 1 to a different expert, so I'm considering whether to constrain the perturbation along the router direction.

I'm checking whether the layer-0 hijack could be cleaned up by having one dead unit in expert 2 cancel the shift at position 1, provided the router still sends that position to expert 2. Then I'd set the T4 embedding change so heads 0 and 3 are redirected while heads 1 and 2 keep their keys and values unchanged.

I'm checking whether the attention-head redirection in layer 0 can work: the shift at position 1 would also change the values that heads 1 and 2 read from it, though their attention to that position is small. I'm then considering whether a dead unit in expert 2 could cancel the change at position 1 exactly, and how the rest of the residual stream at the output positions would be affected.

I'm considering whether the large shift could be kept from disturbing the rest of the computation: a constant vector added to the residual at every T4 output position would push the layer-0 MoE and the layer-1 queries around, so the old machinery might break. I'd need the shift to stay small along the router readout and in directions the layer-0 router and expert weights barely respond to, and I estimate the needed component is around 30-40.

I'm weighing whether the layer-0 hijack of heads 0 and 3 could work if I let the resulting signal be large and simply enumerate the outcomes. The catch is that the constant vector it injects at the output positions would disturb the shared layer-0 experts and the layer-1 queries, so the old machinery wouldn't survive intact. That makes the copy-of-7 approach and the fresh-decoder approach look incompatible, since one needs the old computation preserved and the other needs clean digit information.

I'm now weighing a fresh-decoder variant: the hijacked layer-0 heads would leave each output position carrying a large constant offset, which makes the layer-1 queries and the slot-9 readout of x_j noisy, with the junk from attention perhaps reaching 20-50 in size.

I'm considering using the layer-0 expert-2 unit at position 1 to set out0[1] to an arbitrary vector, which would let me choose all four layer-1 keys at that position freely, and I'm wondering whether the values can be controlled the same way.

I'm working out how to set the layer-1 keys at position 1 directly, so all four heads attend there at T4 output positions. That would make the attention output a constant, and the remaining residual would just be the enumerable function of the token and position, which I can check exhaustively. I'll then look at whether the large constant would make the slot-9 detection trivial.

I'm continuing the plan for the layer-0 hijack: the remaining step is to make the slot-9 detector fire on a constant offset and decode x_j from the table F, checking all 800 combinations for margin. I'm also confirming that the query directions at output positions project positively enough onto each hijack direction for the scale to work.

I'm now computing the exact layer-0 attention keys for the T4 positions, so I can solve for the scores that let heads 0 and 3 lock onto position 1. Once I have those, I'll pick the scale that clears the other keys by a safe margin, and then derive the token-embedding shift that produces exactly those key directions, with the value leakage in heads 1 and 2 still to check.

I'm checking how much heads 1 and 2 would leak at the output positions, since their attention to position 1 isn't zero. The plan is to push their keys at position 1 strongly negative along a direction every output query projects onto positively, so their attention to it falls to nearly nothing and the leaked value drops away.

I'm checking that the hijack of heads 1 and 2 doesn't leave the digit readout noisy, and I still need to confirm the attention leakage from the other positions stays small enough to verify.

I'm checking whether the x positions in layer 0 matter: their attention to position 1 changes, but layer-1 attention at the output positions is fully hijacked to position 1, so their contribution drops out. The remaining risk is that earlier output positions and the x positions still act as layer-1 keys, so the position-1 key has to beat all of them by a clear margin.

I'm worried that keys from earlier positions, like the x positions, could grow large through the hijacked layer-0 heads and compete with the position-1 key in layer 1. To counter that, I'd scale up the position-1 hijack so it clearly dominates every other key.

I'm checking that the magnitudes of the hijacked value vector and the MoE response stay manageable at the output positions, so the constant part can be scaled up to dominate the other keys.

I'm asking whether the hijack magnitude can be lowered, since the key shifts needed for the layer-0 heads to lock onto position 1 seem to force a very large offset in the value vectors. I'm estimating the required scale per head and wondering if that cost is unavoidable given how δ has to be set.

I'm now computing δ = K@Wk0⁻¹ to see how large its norm gets, since the routing at position 1 depends on it. If the large δ pushes the layer-0 MoE at that position toward a different expert, then the free unit I was planning to use for setting out0[1] wouldn't be available.

I'm thinking about whether the routing at position 1 can be steered: the δ has slack in its orthogonal components, so I could use it to push the layer-0 MoE toward expert 2 there, though the attention at position 1 makes the constraint nonlinear.

I'm now considering whether the layer-0 attention at position 1 could set the value X instead, but that would need the same 256 degrees of freedom as the key constraints, so it doesn't free anything up. The spare freedom has to come from the MoE unit at position 1, or else I relax the problem by hijacking only heads 0 and 3 and handling heads 1 and 2 separately.

I'm checking whether heads 1 and 2 leak too much at the output positions, since their small attention to position 1 could still add up to a sizeable variable term. If I repel them as well, the constraints use up all the degrees of freedom and I can't also steer the routing at position 1, unless there's slack in the orthogonal components. So I'll compute the natural δ first and see which expert position 1 lands on.

I'm checking whether the natural δ routes position 1 to expert 2, since that would free up the unit I need to set the layer-1 hijack.



---

I'm checking whether a repelling bias would need to be roughly 100, since the score at position 1 has to fall well below the strongest competing position. Then I start computing a key-projection difference, δ, from the stored key weights.

I'm now working out the key-projection difference δ from the weights, using the key vector values around 130, -120, -120 and 150 to check its magnitude. After that I plan to simulate the T4 sequences with the modified token embeddings to see how position 1 gets routed and how attention spreads.



---

The norm of δ is 12877, which is far too large, likely because the inverse of Wk0 is ill-conditioned, and that's both numerically unstable and undesirable for the effects. I need a δ with a smaller norm. One option is a least-norm solution with soft constraints: I only really need the projections q·Δk to be large for all queries, so I could let Δk_h = λd_h + j_h, where the j_h component has negligible effect on q. Framing it as minimizing |δ|² subject to those projection requirements turns this into an optimization problem, which is getting complicated.

I'm weighing whether a least-norm solve on weight-derived constraints is allowed, since the prohibition only covers example inputs and activations. I'm leaning toward a matched design instead: setting δ as a signed sum of mean query-induced directions per head, then checking the projections for cross-head interference.

I'm going to build δ as a signed sum of the mean query-induced directions for each head, then check how far each constraint's minimum projection falls relative to |δ|.



---

I'm checking how far each projection gets per unit of δ, and the minimum often has the wrong sign. Getting about 100 for every query with the right signs looks like it needs |δ| around 50 or more and a structured design. I'm thinking about solving for δ directly with a Gram system over the weighted sign terms.

I'm working out the least-norm δ that satisfies all the per-query equalities at once, which is overdetermined at 284 equations against 256 unknowns. Each head's query space is only 64-dimensional, so I'm checking whether the constraints can even be consistent. Splitting queries into token and position parts, I'm counting the constraints that would make the direction exact in 64 dimensions.

I'm reducing the per-head constraints to about 18 per head, roughly 72 equalities on δ in total. That leaves a least-norm solve, δ = Cᵀ(CCᵀ)⁻¹t, which avoids the ill-conditioned exact solve through Wk0_h.

I'm considering whether a few extra constraints on δ, like keeping heads 1 and 2 apart, or holding the position-1 routing at layer 0, would help. The position-1 case is nonlinear in δ through its attention weights, so I'm weighing whether it's worth handling at all.

I'm going to check the pos-1 routing after this, since if it doesn't land on expert 2 I can't set X yet. Let me compute that now.



---

The norm is already fixed at 115, so the remaining question is how large L has to be. I want the score for the target key to beat every other key by about 15, which means q·Δk has to clear roughly 8 times the gap between the current maximum and the first position's old score, plus that margin.

I'm working out the lower bound on L for each head. For the hijack heads, the requirement is that L be large enough to beat the strongest competing key by about 15, which comes to roughly 200 to 250 based on rough estimates. For the repel heads, I need the first position's score pushed below the BOS score by about 12, and I'm going to test that bound per head by enumeration.



---

I'm settling on L0 = 200 for hijacking head 0 and L3 = 230 for head 3, with L1 and L2 both at -150. Next I need to verify |δ| and the pos-1 routing, then simulate the T4 attention patterns.



---

Pos1 still routes to expert 2 with a wide margin and gate near 1, and layer-0 attention for the T4 outputs is checked. Next I'm picking the three expert-2 units at position 1 (35, 185, 221) to set out0[1] to the designed value.

I'm treating the unit's output so it lands exactly on the target value, with the weights solved from the current input and the other expert-2 units' contribution subtracted out. I also need to check that this modified unit doesn't start firing at T4's other positions, since heads 0 and 3 now pull in pos1 information there.

I'm checking how the layer-1 hijack has to work at the output positions, since the layer-0 outputs there will be roughly constant plus whatever the attention heads pull from x_j. The key point is that pos1 has to win in each layer-1 head, so I'll set its key strongly enough to dominate whatever the other positions contribute.

I'm going to sample many random T4 sequences under the new weights and collect the layer-1 queries at the output positions. From those I'd take the mean query direction for each head and check its minimum projection, rather than solving for exact structure. The keys at pos 1 would then be set by least-norm against those constraints.



---

All T4 output positions are routed to L0 expert 7, which is dominated by V03, with out0 norms around 140. Next I'm considering a layer-1 hijack by setting out0[1] to X, then computing per-head query directions at the T4 output positions under the new regime. Since out0 there is mostly constant, the mean query should project strongly positive for all of them, and I want to check the minimum projection.



---

I'm checking how queries at the output positions in layer 1 line up with the mean, and they look large and closely aligned, so a key set to a scaled head direction could dominate attention with only a modest scale, around 20 to 30. I'm also noting that inverting the key projection is ill-conditioned, so I'd use a least-norm solution instead.

I'm working out a least-norm key vector at position 1 that satisfies the projection constraints for each head, since the remaining orthogonal components add only modest noise. The other heads' scores reach about 110, so position 1 needs to clear roughly 130 to take over attention.

Now I'm working out the hidden-state side: after the key and value at position 1 are fixed, the attention output at the output positions becomes a known constant, and I'm checking what that leaves in the residual stream. Next I'm testing whether the digit identity can be read back from the remaining variation in those positions.

I'm now working out a reference point for the layer-0 active set, built from the weights rather than from any activation, so that I can approximate the expert-7 transform as a fixed linear map J. I'm weighing whether to just test the template decoders empirically instead.

I'm now framing the slot-9 decoder: one unit per digit, each a ReLU over a filter built to respond to that digit's template while staying orthogonal to the y-token and position nuisance templates, with the bias set to cancel the constant part. I'm also flagging that the active set of the layer-0 expert may shift across inputs, so I'll check empirically how accurately these linear filters decode the digit.

I'm checking whether the layer-0 outputs at the output positions stay unchanged when only position 1 is overwritten, since layer 0 attends over the original hidden states rather than the layer-1 values. If they do, the existing out0 values are final for the decoder, so I can test it on those directly.



---

The constant vector is probably dominating the filter scores and pulling them toward one digit, so I need to center the filters by subtracting its projection. Adding the constant directions, V0+V3 and the bias, to the nuisance basis should handle that, and the output-0 case will need its own MoE response constant too.



---

I'm looking at the decoding accuracy at the middle layer, which is about 99.88% per position, and the remaining errors seem to come from heads 1 and 2 attending to other positions. To get close to 100%, I'm considering adding the nuisance contributions from BOS, SEP, and the other x positions, but the hardest piece is the digit leak from other x_k, since those share the same templates and differ only in their position embeddings.

I'm checking whether the digit leak from other positions x_k can be separated out, since those templates share the same token part and differ only by position. My worry is that the leak to x_k reaches 0.16 against 0.84 for x_j, which should still favor the right answer unless the two heads' value templates diverge. I'll look at the actual error cases at mid0 first, and maybe also try separate filters per head, since heads 1 and 2 attend differently, before considering decoding at out0 or mid1.



---

Head 2 seems to copy x_j reliably at this position, while head 1 sometimes attends to the previous token, depending on the token pair. I'm considering weighting head 2 more heavily or using per-head filters, and I want to check how reliable each head's attention is at each output position.

I'm also checking the minimum attention each head puts on x_j across the data, so I can see how dependable each one is at every output position.



---

I'm weighing whether each position has at least one decent head, with the attention sum around 1.3 or more. I'm considering head-specific templates that add their scores together, and wondering whether a per-head ZF basis would cut down the cross-talk.

I'm checking whether a per-digit filter built from the dual basis of both heads' templates would let each digit's score equal the sum of its attention weights across the two heads, so that the correct digit wins. For the earlier case, that gives 0.7 for digit 4 and 1.26 for digit 1. I still need to work out the decoding step after the layer-0 MoE and layer-1 hijack.

I'm working through how the decoding would carry over past the layer-0 MoE, since slot 9 would see mid1 rather than mid0. If the active set stays constant over the T4 output positions, the MoE acts as a linear map, so the filters would need adjusting by the inverse of that transform. I also want to check whether the active set really holds steady empirically.

I'm about to build the dual filters at mid0 and run a test to see whether they hold up.



---

I'm checking the dual basis built with lstsq on the weight-derived templates, which is a pseudoinverse on those matrices. Three errors remain with a margin of -0.18. The centered templates T1 and T2 each have rank 9, and the target of δ minus 0.1 seems consistent with that. I also need to look at the 1% percentile margin of 0.64, since those scores are in attention units, and the errors still need sorting out.

I'm going to check the specific failing cases now, starting with position 11 and head 1. By my numbers the true score should come out higher than the wrong one there, so I'm wondering whether the templates are too entangled with the nuisance directions to separate them.



---

I'm checking the contributions at position 11: the score for token 1 comes in lower than expected, and token 4 higher. The input there is y1 = 2, so the nuisance term could be zero-forced, but other heads might still contribute. Head 2 attends almost entirely to position 3 at that position, which I need to account for.

I'm wondering why the score for token 1 is only 0.79, so I'm breaking down the mid-layer contributions. The positional embeddings in the copied values aren't part of the nuisance term yet, so I need to add PE[k]@VO for the relevant heads, along with the BOS and SEP values and the bias term.



---

The filter is at 100% at mid0 with a minimum margin of 0.32, and the filter norms are around 0.8. Now at mid1, the input to slot 9 is out0 plus the hijacked layer-1 constant, where out0 is mid0 plus a scaled MoE7 output. I need the filter for out0. If MoE7 is roughly linear on the T4 output positions with a stable active set, the filter can be written as the inverse-transpose of (I + gA) applied to r, so I'll check that.

I'm checking whether the active set is stable for expert 7 at layer 0, looking at how often the sign of each unit flips across the T4 output positions.



---

I'm noting that 62 units vary with the gate between 0.7 and 1.0, so the response isn't linear and depends nonlinearly on the context. Decoding at out0 and mid1 looks harder for that reason. I'm wondering whether boosting V03's dominance could hold the active set constant, but the variable units are the ones whose pre-activations sit near zero relative to their variation, so scaling everything won't fix it.

I'm checking whether scaling V03 by some factor k could stabilize the units, since a bigger V03 pre-activation pushes more units away from zero. That only helps the ones not sitting exactly at zero, and the gate would saturate toward 1 as V03 grows. I'm also weighing whether to adjust the value component separately within the free null-space directions, or to decode at mid1 with the layer-0 contribution taken out, though slot 9 can't see mid0 anyway.

I'm considering whether the layer-0 expert could be pushed fully dead at the T4 output positions, so its output collapses to a constant gate times b2 and the downstream map becomes linear. That would need V03 to drive all 256 of that expert's pre-activations negative, which I'm checking against the 128-dimensional subspace that the value directions of heads 0 and 3 can reach.

I'm weighing an alternative where the layer-0 expert is fully switched off at the output positions, which would make its contribution a constant and the downstream map linear. That would require choosing a value direction in the reachable subspace that pushes all of that expert's pre-activations negative, which looks like an LP feasibility problem I'd rather avoid. I'm considering instead whether scaling V03 to shrink the number of variable units is a cleaner route.

I'm considering whether scaling V03 by a factor like 5 would push enough units into stable territory to cut the variable count from about 62 down to around 15. The remaining noise from those few units might be small enough to leave the out0 decoding usable, so I want to test that empirically with a linearized filter at a few design points.

Now I'm setting up the reference point for the linearized decoding: a mean-based estimate of the mid0 state from the digit and position embeddings, which I'll use to compute the expected Jacobian and then check how accurate the out0 decoding is empirically.



---

I'm checking that the linearized output map gives the right target: Jm applied to r' should equal r, so r' is Jm inverse times r. I already solved for it with solve(Jm, Rd2.T), which matches.

The constant term might not cancel out: the MoE constant projects onto each digit's r' component differently, which would bias results. Yet accuracy holds at 100% with a minimum margin of 0.23, so the effect may be small. I'll calibrate the offsets from the reference computation rather than worry about it now, then check on a larger sample of sequences before moving on to the layer-1 hijack.

I'm now setting the key targets for layer 1: each head's key should give a dot product with its query high enough to beat the other positions by a safe margin, so I'm working out the per-head values and solving for the least-norm input that meets those four constraints. I also need the summed value contribution to equal the constant C1, since slot 9 reads from that residual.

I'm checking whether the projection direction works: the readout should separate T4's mid1 from the others, so I'm testing a normalized constant vector from the weights against the T4 and non-T4 distributions. The T4-only changes keep the other tokens' activations unchanged, so the comparison against the old weights holds.

I'm setting up the slot-9 expert so each digit unit fires on its decoded score relative to a threshold, letting the correct digit clear it while wrong ones stay below. The tricky part is that the decision is argmax-relative, so the correct digit's minimum score is what needs to be checked against the rest.

I'm checking whether the correct digit's score stays above the wrong digits' scores across all positions, since the decision is argmax-relative rather than absolute. Because each digit's score enters linearly, the final logits are just a scaled, shifted version of those scores, so the argmax carries through without needing a hard threshold.

Now I'm sorting out the logit side: the residual's constant parts from mid1 can be cancelled exactly in the bias, so only the variable parts matter. With λ large, the min margin of 0.23 should outweigh those variations, so argmax decoding should hold.

I'm working out how the digit decoding behaves across the board: since each digit's score enters linearly, the logits come out as a scaled, shifted version of the scores. I'll use a constant bias to keep digit logits above the non-digit ones, and set the bias terms so the known constants cancel exactly.

Now I'm going over how the slot-9 expert should work: the digit logits come out linear in the decoded scores, so argmax carries through with no hard threshold. I'll pick the scale and bias so the logits for digit tokens clear the non-digit ones, and build the output directions from the pseudo-inverse of the output weights so each digit's contribution lands on exactly its own logit.

Next I'm going to set the token embedding for T4 by adding the computed delta, then work through the layer-0 expert: I'll overwrite unit 221's input and output weights so it carries the desired residual at position 1, which means first computing what the other units contribute there, since unit 221 may currently be active at the new mid0 values.

I'm checking whether unit 221's input direction w, built from the new T4 mid0 value, also fires on other positions routed to expert 2. That includes the other tags and T4 positions beyond position 1, since their V03 contribution could make the projection large.



---

I'm setting the threshold at around 120, which puts the T4 position-1 value at 209 while the rest stay small. With the scaling chosen so that activation comes out to 1 there, the next step is working out the current out0[1] for T4 under w2.

I'm zeroing out unit 221 to switch it off, then moving on to designing the keys so their dot product with each query direction gives the target values. For the query direction, I'm considering deriving a reference from the weights rather than averaging sampled T4 queries, and I'll check that the projection minimums hold up along it.



---

Reference query directions work out the same way, with projections between 65 and 73. Next I'm comparing pos1's score against the maximum of the other layer-1 scores, which were 44.6, 8.0, 110.2, and 104.8, and working out what key projection pos1 needs to clear that bar by 30.

I'm setting the per-head target at 30 and moving on to solve for the least-norm key input. I'll check the orthogonal key components afterward, since they might add noise to the query-key products.



---

I'm checking the attention score for position 1: its key norm is about 41 with 30 along the query direction, and the orthogonal part adds at most around 70 in the worst case but is usually small. That puts the position-1 score near 244, well above the others at 110 or less, so it looks fine. Next I'll implement steps 1 through 3 and confirm the attention hijack shows up in layer 1.



---

I've confirmed that for T4's output positions, mid1 equals out0 plus C1. Next I'm considering the readout direction for slot 9, since T4's mid1 carries a large constant term that the other tokens lack. I'm thinking about building a direction u from that combination, then checking how T4's mid1 projects onto it compared with the others, which stay unchanged.



---

I'm checking the separation: the T4 values sit at 120 or above while the others stay at 19 or below, so a threshold of 70 fits between them. For the router, I'm setting the weight on that dimension to κ times u9 and the bias to −κ·τ, and now I'm working out whether κ can be large enough for T4 to beat the other logits by the margin I need, since the mid-layer norms around 150 could push those other logits to roughly ±50.

I'm settling on κ = 4 so the slot-9 logit for T4 comes out at least 200, which should clear the other logits plus the margin. The other tokens land at about −204, so they will never be chosen. I still need to check T4's other router logits.



---

The gate value works out to about 1, since a logit of 150 dwarfs 31. Next I'm turning to the slot 9 expert: decoding filters on mid1 through a projected score, and I need to separate out the offset terms tied to out0 and C1.

I'm working out an offset term for the slot 9 decode: the constant pieces from C1 and the reference output have to be subtracted so that the per-digit scores compare fairly. A digit-common offset wouldn't change the argmax, but digit-specific ones would bias it, so I'm checking that the score reduces to the attention-mass term once the affine constant is accounted for. Next I'll run this decode on M1 to check accuracy and margins.



---

The decoding check holds: true cases score at least 0.9 and wrong ones stay at or below 0.78, so the separation is clean. Next I'm working out the residual logits, which are the final logits plus the slot-9 output pushed through the output weights. For slot 9, the first ten units are linear in the mid-layer features, with a positive offset B of about 3 so the activations stay nonnegative.

Now I'm working out the output side: the slot-9 contribution is scaled by λ and spread over the digit tokens, with a constant offset b2 chosen so that the fixed residual logits cancel out. To do that I'd project the constant part through the pseudo-inverse of W_out and subtract it, leaving the digit boost β in place. Next I want the size of the variable residual logit spread, since λ has to be large enough to beat it.

Now I'm checking how the remaining units and gate behave. Since the gate is close to one, the scaling barely matters, and zeroing the other units in slot 9 should leave just these ten to handle the output. I'm also noting that the other slots won't route to slot 9, so their logits there stay far negative. Next step: measure the spread of the residual digit logits so I know how large λ needs to be.



---

The residual spread stays under 8.7 logits, and with λ = 200 the minimum margin of about 46 comfortably exceeds that, so I'm setting β to 100. I'm also noting that the residual logits could be larger for unseen contexts, though the margin still covers it. Next I'm building slot 9: the first-layer weights take the residual vector as a column, the bias combines the offset with B, the rest are zero, and the second-layer weights are scaled by λ.

Still writing the slot 9 weights and bias...



---

I noticed some global variables got overwritten, since the forward pass relies on H, DH, and NL. I'm restoring H to 4, DH to 64, and NL to 2, and I'll also check the other globals like _softmax.



---

The 0.875 check score is explained by the T4 examples failing on the original (8 of 64). With those now passing at 100% along with the others, I'm moving on to large-scale tests: 2000 random T4 items, plus a regression run on REF with 400 per tag and some more.



---

Tier 4 is at 100% on 3000 samples and the other tiers are at 100% on 400 each. Next I'll run a bigger regression on the other tiers, around 2000 each, checking that nothing routes to slot 9 and that unit 221 never fires. I also want to look at the minimum score margin in the tier 4 decode over more samples before saving.



---

Everything checks out on my end. I'm verifying which pieces changed: one token-embedding row, one neuron in layer 0's expert 2, the router column and bias for layer 1, and all of layer 1's expert 9. I also see the conversion to float32 didn't alter the unchanged tensors, so I only need to save the modified ones.



---

The saved check came back at 1.0 overall, so that's done. Next I'll write up a short note on the result.

