I'm laying out the transformer design: a BOS token, a tag, eight input digits, a separator, then eight output positions, with each output y_j predicted at position 9+j.

I'm working out how layer 0 can gather the tag and all eight input digits into every output position, since causal attention lets positions 10 through 17 see all of them. With only four heads I can't give each token its own head, so I'm considering a single head that averages over positions 1 through 9 and encodes each token in a separate subspace, which would keep them recoverable. The catch is that the value vectors are linear in the token-plus-position embedding, so I need to check whether that linearity is enough to separate them.

I'm stuck on whether linear value vectors can separate the tokens: each one is a linear function of token-plus-position, so a single uniform-attention head can't put each token in its own position-specific subspace. Embeddings being additive doesn't help either. That leaves sharp attention to a single position per head, which caps me at four positions in layer 0. The other option I'm weighing is using the MoE feed-forward at the input positions, where a nonlinearity could write token values into position-specific slots, with routing keyed on the tag that layer 0 can gather.

I'm settling on a layer 0 design where the tag gets gathered to every position and an expert routed by that tag writes per-position features at each input slot. Layer 1 attention would then collect those features onto the output positions, and a layer 1 expert keyed on the tag would compute each output digit.

I'm weighing whether uniform attention over positions 2 through 9 can keep each input's position recoverable. If each head weights the positions differently, the head output becomes a weighted sum of token values, so with a few heads I might encode the digits as numbers that stay distinguishable.

I'm considering whether the softmax weights can be set so one head pulls out a weighted sum of the digits, with weights proportional to powers of ten, which would make the income value a single linear readout instead of something I'd need eight separate heads to recover.

I'm checking whether softmax weights proportional to powers of ten can turn the eight digits into one income value, with the remaining risk being float32 precision near the thresholds.

The tax and income tables each need a different field layout, so the shared attention has to stay generic. I'm weighing whether an expert in layer 0 can handle the per-position work, since it can parse rule-specific fields instead of forcing that into attention. The tricky part is making each input position's expert know its own index and the tag, with a ReLU gate that combines the token value and the position to produce the product.

I'm checking that a per-position gate can write each digit into its own slot, using a ReLU that is active only at the matching position. Then I'm considering how the router's softmax weight on the top expert will scale that output.

I'm now weighing whether the per-position nonlinearity can come from the router's gate, which should be close to 1 if the logit margin is large enough. Then I'm checking whether shared attention can stay generic, with layer 0 copying the tag everywhere and layer 1 aggregating the slot features, while the per-position encoding has to live in the experts.

I'm weighing whether all four layer-0 heads could be avoided by having each input position's expert handle its own token, or whether a shared parser expert across tags would work. I'm keeping expert slots per tag, since new rules should only touch their own experts. I'm also checking whether attending each input position to itself could separate the tokens without needing the nonlinearity.

I'm planning to have layer 0 experts write each input digit's contribution, weighted by its place value, into a dedicated feature slot per position. Layer 1 attention would then sum those slots onto the output positions, so the shared attention stays generic while the rule-specific parsing lives in the experts.

I'm laying out the residual stream layout: token one-hot in the first 51 dims, position one-hot next, then a 12-dim tag block copied in by layer 0, and a 64-dim scratch region for the per-position features the layer 0 experts will write.

I'm sketching the residual stream layout, with the feature regions for layer 0 and layer 1 placed so they don't overlap, and checking whether the output one-hot can fit in the remaining dimensions.

I'm settling the residual layout: the scratch and aggregated feature regions don't need separate dimensions, since L0 experts only write at input positions and the output positions start out zero there. L1 attention can then add its aggregated values into the same dimensions without clashing.

I'm putting the residual layout together: token one-hot first, then position, the tag block, the output region, and the remaining dimensions for features. Since the layer 0 experts only write at input positions, the output positions stay zero there, so layer 1 attention can add its aggregated values into the same feature dimensions without clashing.

I'm checking whether position 0 (the BOS token) would get attention weight too, since its key would need to be pushed low as well so it doesn't dilute the average over positions 2 through 9.

Checking whether the BOS position needs to be handled in layer 0: at position 0 the tag dimensions stay zero, so the router may send it to expert 0, but layer 1 attention ignores position 0 anyway.

I'm settling the router so position 0 falls back to expert 0 with a uniform gate, since its tag dimensions are zero and its expert hidden units stay silent. I also check that the tag copy at position 1 works through self-attention, and that positions 2 onward attend back to position 1 for the tag.

I'm sizing the output region for the 51 vocabulary tokens and working out how W_out should map each output dimension to its logit.

I'm settling how the output digits get decided: the L1 expert at each output position would put a large value on the correct digit's slot, and I still need to handle the case where nothing is written so the padding zeros come out right. The tax rate classes are small, but the dependents rule adjusts some of them by subtracting 2.

I'm now settling how the output digits get read out: the L1 expert at each output position writes a large value into the slot for the correct digit, with a ReLU threshold step to classify the income and dependents fields. Then I'm checking that integer-valued inputs stay exact in float32 so the step boundaries don't blur.

I'm checking the numerical precision of the step function: with incomes near a million, float32 rounding could blur integer boundaries, so I'm considering half-integer thresholds with a steep slope to keep the margins clear.

I'm settling on a float-precision fallback: scale the income down to thousands so the step thresholds stay in a modest range, since relative float32 error is the same either way.

I'm checking the float32 precision of the averaging step: if the masked positions get scores far enough below the others, their softmax weights vanish and each of the 8 attended positions gets exactly 1/8. Rounding error should stay small enough that the threshold steps on the income values still separate cleanly.

I'm working out how the layer 0 experts can parse each input digit into a scratch feature, so that categorical fields like the two-letter country code become pair indicators that need a check across neighboring positions.

I'm working out how the layer 0 experts write per-letter indicators for each country-list entry, so that a pair like "ir" is detected by combining a match on the first letter at position 2 with a match on the second at position 3. Then the layer 1 expert can threshold those sums to flag a blocked country.

I'm settling the country-list check: each list entry gets one scratch dimension, fed by a hidden unit per letter-position pair, and the layer 1 expert blocks if any entry reaches a full match.

I'm continuing the design of the per-rule scratch dimensions: each country, SKU, or party entry gets its own dimension, filled by a pair of matches at neighboring input positions. Since only the active tag's experts write there, I'm checking whether sharing the 123 feature dimensions across rules stays safe.

Checking position 0: its tag dimensions are zero, so the router sends it to expert 0 with a uniform gate, but the hidden units are gated on the input positions and stay silent there. I'm also weighing whether to route it to an unused slot instead, though either choice gives no output.

I'm wondering whether position 0 can be left alone: its tag dimensions are zero, so the router sends it to expert 0, but the hidden units stay silent there and layer 1 attention ignores it anyway. A tax patch with a large bias could still leak a value at position 0, though the e^-100 attention weight should make that negligible.

I'm settling the attention masking so excluded positions get weight exactly zero: a score gap of around 200 underflows the softmax to 0 in float32, which keeps position 0 and the generated positions out of the layer 1 averages.

I'm checking how the layer 1 attention value works: scaling the scratch value weights by 8 so that the averaged attention output gives back the full sum of the features written at positions 2 through 9.

I'm checking that the layer 1 attention can carry the scratch features: two heads attending to positions 2 through 9 with the same pattern, together covering dimensions 133 through 255, since a single 64-dimensional head isn't enough room for the 123 scratch dimensions.

I'm sketching how the layer 1 expert would write the correct output digit at each output position, with a general mechanism for answer classes and their eight-character strings. I'm also going back to the 51-token output region, wondering whether a smaller set of dimensions for the digits and letters would free up more room for scratch features.

I'm still working out how the output digits get written: the L1 expert would need a hidden unit for each class and position together, but since only one hidden layer remains, the class indicator and the position gate have to be folded into a single ReLU step.

I'm handling the position-gated steps: each one takes two ReLUs whose difference forms a clean threshold, gated so it only fires at the right output position. For the married case the threshold simply shifts by the marital indicator, so the income comparison stays a single linear test.

I'm working out how to encode the dependents condition: I can have a layer 0 feature that flags whether the dependents digit is three or more, which then gates the subtraction of 2 from the rate.

I'm working out how the output digits get written: the tens and units digits at positions 16 and 17 need logits that depend on the rate class, but with only one hidden layer left, the class and the position gate have to fold into the same ReLU steps. I'm considering per-digit contributions to the output logits, gated by position, so each digit token is driven directly by the thresholded rate.

I'm writing the per-bracket logit contributions as step functions of income, with separate steps for the two dependents cases so that the D-dependent subtraction stays linear.

I'm settling the output scheme: positions 10 through 15 always write '0', and positions 16 and 17 get logit contributions from step units gated by position and by the dependents flag, so each digit is set by the rate bracket.

I'm checking the float precision of the gating: the big constant has to be large enough that a switched-off unit's argument stays negative, and I want to confirm the on-case arithmetic is exact.

I'm weighing whether D can be computed exactly, since the BIG-scaled gating breaks if D comes out slightly off from 1. Scaling income down would lose the resolution I need for the bracket thresholds, so I'm looking for another way to gate by position and dependents that stays exact.

I'm noticing that the big gating constant would lose precision in float32 once it's added to the income terms, so the margins can't be that large. That means I need to keep the magnitudes small, and I'm considering whether comparing the six-digit income digit by digit, lexicographically against each threshold, would avoid the problem entirely.

I'm noticing that a single-scale encoding of income runs into a dynamic-range problem: the scaled pre-activation K(x−θ) spans about a million while I need resolution near 0.1, so the gating constants can't be made large enough without losing precision.

I'm weighing a gating alternative: rather than gating each step unit by output position, I'd let the steps run at every position and select later, which avoids the large constants that are causing the precision trouble.

I'm weighing whether the output can be made position-independent, since the readout is linear and position-dependent selection would have to come from the nonlinear layer, which makes the design hard to keep within the precision limits.

I'm weighing whether the answer could be computed earlier, at layer 0's feed-forward step, so the output doesn't depend on precision-sensitive gating in layer 1. The catch is that layer 0 attention would have to gather the parsed income and dependents information first, and I'm not yet sure it can do that.

I'm checking whether splitting income into a high and a low part, A·1000 + B, gives the threshold comparison a smaller range to work within. The rule would be that income meets the threshold when A is above the threshold's high part, or equal to it with B at least the low part. The question is whether that keeps the gating constants small enough for float32.

I'm checking whether the softmax weights in the aggregation come out exactly 1/8, which depends on every attention score being exactly equal. If they are, the aggregated income stays exact, so the precision of the threshold comparisons rests on that.

I'm checking that the attention weights come out exactly 1/8, since equal scores make the aggregated income exact. If the value sums stay within float32's integer range, the hidden pre-activations stay exact too.

I'm checking that the integer arithmetic stays exact: with BIG set to 2e6, every intermediate value stays below float32's 2^24 limit, so the hidden pre-activations are exact. Now I need to confirm that the softmax in layer 0 attention gives the tag dimensions exactly 1, since the tag copy depends on it.

I'm confirming the softmax on position 1 gives exactly 1, since exp(-200) underflows to zero in float32, which also makes the router gate exactly 1 and keeps the downstream integer arithmetic exact. I still need to check whether the forward pass actually runs in float32 or float64.

I'm fixing the residual stream layout: token one-hots in dims 0 to 50, position one-hots in 51 to 69, the tag in 70 to 81, the output logits in 82 to 132, and 123 scratch dims from 133 to 255 that the layer 0 experts fill and the layer 1 attention heads sum up.

I'm checking the layer 0 attention head that handles the tag, where the query is a constant and the key is built from the position-one dimension, so the score gap determines whether position 1 is selected exactly.

I'm checking whether position 1 gets selected exactly in layer 0: a score gap of 200 should make exp(−200) zero in float32, though the float64 case only leaves a negligible residue. Since the tag value just copies the one-hot into dimensions 0 to 11 and writes it out to residual 70 onward, the question is whether the forward pass runs in float32 or float64.

I'm setting the layer 1 attention heads to pick up the eight input positions, with scores that come out to exactly 200 there and 0 elsewhere, so each output position averages the scratch features with equal weight 1/8 and the scaled-up values recover the original numbers.

I'm settling on a router that maps each tag t to its slot t, with a weight of 200 for all twelve tags. That way a new rule only needs to fill in its own expert, since the routing for every slot is already in place.

I'm deciding whether to leave the router columns for slots 5 through 11 at zero as well, since a zero column would send those tags to the tax expert at a 1/12 gate. To be conservative I'll keep the unused experts and their router entries empty, and note that adding a rule means setting Wr[70+t, t] = 200 in both layers.

Next I'm settling the routing for position 0: with all tag dimensions zero, every router logit is zero, so argmax picks expert 0 at a 1/12 gate. I'll check that this expert outputs zero at that position, which holds if its bias is zero and its units only fire on input or output positions. Either way, the L1 attention at output positions puts exactly zero weight on position 0, so it can't affect the outputs.

I'm now working out the tax rule's feature extraction in layer 0: each income digit gets a hidden unit that is active only at its own position, scaled by its place value, so the income can be assembled exactly.

I'm writing out the tax rule's layer 0 features: the income is assembled from its digit positions, and married status and dependents (at least three) get their own units. Then in layer 1 I'm setting the output-position expert so that positions 10 through 15 push the '0' logit up.

I'm writing the rule's gating units for the two output digits: for each position and each dependents variant, a unit that fires only when that position and the dependents flag line up, so the right digit gets written.

Checking the magnitudes: the income term is at most about 10^6 and the threshold terms reach roughly 1.2 million, so the gating values stay below about 5.3 million in absolute value, well inside float32's exact integer range.

I'm moving on to the discount rule: quantity digits sit at positions 2 to 6, the region letter at 7, the tier at 8, and the channel at 9, with the result written into the two output positions 16 and 17, capped at 10 for region e.

I'm working out the discount rule's features: the quantity, whether the region is e, the tier bonus, and the web channel. Since the total depends on all of these together, I'm planning to enumerate the combinations of bonus, web, and region, with threshold steps for the output digits.

I'm weighing whether to compute the total as a single scalar from the base, bonus and web terms, which would need an extra ReLU layer since base is a step function of quantity. Gating on several features at once is fine in the second layer, so I'm considering enumerating the combinations of bonus, web and region and stepping the output digits from there.

I'm trying to cut down the number of combinations by noting that the bonus and web terms just add to the base, so the total is base(q) plus a shift c, which takes only six values. Combined with the region cap, that gives twelve cases, and for each one the output digits can be stepped on the quantity thresholds.

I'm thinking about whether to enumerate the bonus, web and region combinations, or find a cheaper way to get the units digit of base plus c, since base only takes the values 0, 5, 10, 15 or 20.

I'm settling the gating so that each context combination only fires on the right positions, and I'm considering whether a generic recipe would make the design easier to patch: each unit steps on one numeric field at a threshold, gated by its position and the context combination it belongs to.

I'm assigning the tier indicators to gate the combinations: gold and platinum each get their own gating term, and silver is the case where neither indicator fires. Then for each tier, web flag and region combination, I'm setting a per-position base unit and threshold step units to write the output digits.

I'm building the base unit for each output position as a ReLU that stays at 1 only when none of its gating conditions are violated, and I'm using a general form where each violated requirement subtracts one, so the unit fires exactly when the context matches.

I'm settling on a single gating constant G large enough that any violated condition pushes the unit's pre-activation below zero, and I'm checking that the bound still fits within float32's exact integer range with a few gating terms.

I'm moving on to the screening rule, which checks a country code, a SKU and a party field against a list of entries. Each entry gets a scratch unit per character, and I'm working out how to match them against the input positions.

I'm checking the screening rule's units at position 17: a base unit keeps 'a' at 1, and each entry that fully matches adds 2 to 'b', so any match tips the output to 'b'.

Now I'm checking the ship rule's inputs: the weight and longest side come from digit positions 2 through 7, the zone digit sits at position 8, and the hazmat flag at position 9. The zone has to be between 1 and 6, and hazmat can't go with zone 4 or higher, so I'm planning to detect bad zone digits directly from the token and pair the hazmat flag with the zone check in the second layer.

I'm sizing the ship-rule violation units: the weight and length checks each get a step on their numeric field, and the zone-and-hazmat pair and bad-zone digit each add their own penalty at position 17.

I'm sizing the late-fee rule now: days fall into brackets from 0 to 15 up to 91 or more, with the fee doubling when the amount reaches 50000, so the output is a three-digit value written into positions 15 through 17.

I'm thinking about whether to gate the late-fee doubling on a numeric amount threshold directly, since the first digit of the amount alone would decide it for amounts of 50000 or more. That shortcut is cheap, but if the threshold might move later, a numeric amount feature with a generic way to combine it with the day brackets would be easier to patch.

I'm weighing whether a single ReLU unit can encode the AND of a days threshold and an amount threshold, since step functions on two numeric fields don't combine exactly in one layer. A binary amount flag computed earlier would solve that, but deriving it from the digits alone in the first layer is not straightforward.

I'm working on how to test whether the amount is at least 50000 without a separate gating unit: comparing the digits one position at a time, a digit greater than the threshold's digit settles it, and an equal digit passes the decision to the next position.

I'm working out how the lexicographic comparison combines across digit positions: each prefix-match term is exclusive, so their sum gives the amount-at-least-threshold indicator, and I'm considering how to gate a day-step on it.

I'm weighing a cleaner way to get the amount-at-least-threshold test: a lexicographic digit comparison, which I could combine with the day brackets so the late-fee doubling stays patchable.

I'm settling on the fee as a sum of two exclusive indicators: one for the days bracket and one for the big-amount flag, so the true class scores 2 and every other class scores at most 1. That lets me use argmax over the class scores instead of needing exact one-hot outputs.

I'm weighing whether a single ReLU unit can test both a days threshold and an amount threshold at once, since a single unit can't AND two step functions on different numeric fields exactly. Splitting the amount test into exclusive lexicographic digit-comparison terms might be the cleaner route, though it multiplies the units needed.

I'm checking whether a single layer can gate on the amount threshold, since a bounded linear term can't saturate to zero for amounts above the cutoff. The attention layer only aggregates raw tokens, so it can't do that saturation either, and I'm weighing whether the feed-forward part of the first layer, working per position, can supply the missing piece.

I'm looking at whether attention weights could carry place value, but log-based scores would lose exactness. Using different heads on different position subsets doesn't fit in four heads. So I'm considering whether an L0 feed-forward unit at position 9 could compare the numeric field directly from the attention output.

I'm considering whether a single layer can handle the two-threshold AND, and the most direct option I'm weighing is to keep attention per-position: since each head can only cover a limited set of tokens, I'm checking whether two-position weighted heads could work, but the fractional weights get messy and tie the design to one format, so I'm leaning against it.

I'm settling on the lexicographic comparison of the amount against 50000: for each digit position I compare greater-than and equal-to flags, and the amount is at least the threshold exactly when one of six mutually exclusive prefix terms fires. Those terms can then be combined with the day-bracket steps at positions 15 through 17.

I'm getting at the problem of gating the "not big" branch, since "no term fires" isn't a linear condition. My plan is to write the unconditional logits for the not-big case and have the big-term units add only the difference, so the big branch overrides it without needing an AND over all terms.

I'm splitting the amount test into a sum of per-position terms so the late-fee doubling can be gated, since one ReLU can't AND the two thresholds exactly. That gives about 189 units across the three output positions, which fits within the 256 hidden units. I'm also checking whether a min-based threshold over the two bounded fields could do the same job more simply.

Two ReLUs can't AND two numeric thresholds in one layer, so I'm considering splitting one of them into exclusive per-digit terms computed beforehand. The catch is that each digit can only be read from a position-agnostic attention output, which makes this a fragile route.

I'm considering whether attention could carry place-value information to each output position, since the value vectors are linear in the embeddings and a position-tied feature might be enough to avoid splitting the threshold test across layers.

I'm considering whether attention could carry place values: each value is linear in the token and position embeddings, but a key that depends on position might weight the digits so the place information survives aggregation. Exact weights are the problem, so I'm leaning toward the lexicographic route for the 50000 threshold, since its digit-level features are fixed and checkable.

I'm thinking about how to make the 50000 threshold patchable: a lexicographic digit comparison could implement any threshold of the same length, so future changes would only touch constants. The other parts look fine, since the OR conditions reduce to a monotone count and the income and quality tests use binary features. Only the days-times-big test still needs the lexicographic treatment.

I'm planning a generic digit-comparator for each numeric field: at each digit position, one feature marks whether the digit is greater than the threshold digit, and another marks whether it is equal. The amount test then becomes a sum of exclusive terms, each requiring all higher digits to be equal and the current digit to be greater, plus one term for full equality.

I'm reducing the 50000 comparison to a single signed sum: each digit contributes a value in {−1, 0, 1} for greater, equal, or less than the threshold digit, weighted by a power of two. Because the weights grow fast enough, the sign of that sum matches the first nonzero digit difference, so the amount test becomes one linear check against zero.

I'm checking whether a single signed sum S can handle the threshold, since its sign would track the first differing digit. That gives an exact integer feature, but gating it is the problem: G·S turns positive whenever S is nonnegative, so it can't simply switch the unit off when the condition holds.

I'm checking whether two thresholds can be combined in one layer: the amount test could be a single signed sum whose sign tracks the first differing digit, but gating it is awkward. Then I'm asking whether a single ReLU layer can compute the AND of a day-threshold and that signed sum, and I'm unsure it can for integers without a second layer.

I'm checking whether a single ReLU layer can represent the quadrant indicator for two integer quantities, and I'm noting that with one input restricted to 0/1 the difference of two ReLUs does the job.

I'm checking whether a family of units gated by S ≥ s can recover the quadrant indicator: for each s, the step in x only switches on when S reaches that value, so summing over s should give the AND without a second layer.

I'm checking whether the signed sum S can be gated by a family of units, one per threshold value s, so that the indicator for the quadrant comes out of one ReLU layer. Summing those units and subtracting a single ReLU of S seems to give the exact AND without a second layer.

I'm now looking at the fee outputs: the fee comes in a few discrete values, and when the big flag is set it doubles the base fee. I'm sketching the digit pattern for the bracket and the big-case value so I can see whether the output digits can be produced without the full threshold logic.

I'm testing whether the fee outputs can be split into additive per-position scores, one term for the bracket and one for the big-case flag. Looking at the hundreds digit, the two cases don't separate cleanly: the bracket-2 and bracket-3 rows need different argmax outcomes that a fixed sum of those two terms may not achieve.

I'm testing whether the per-position fee scores can be split additively, with one term for the bracket and one for the big flag, and trying to pick the offsets so that each combination's argmax comes out right.

I'm testing whether the fee logits can be written as a sum of per-position terms, one for the days bracket and one for the big flag, with the big flag's contribution coming from a single threshold check on the amount. That keeps each step exact and gated by its own position, though it's less tidy to patch if the fee table changes.

I'm weighing an exact lexicographic scheme for the amount test: exclusive terms where each higher digit is equal and the current digit is greater, plus one term for full equality. Each gate would be a violation count, so the logic stays exact and general, though it takes a lot of units per position.

I'm sizing the lexicographic scheme: about 190 units across three output positions, with the days-bracket steps and the big-flag terms each gated by their own position, which still fits within 256.

I'm comparing the exclusive-terms design against a gating trick using a signed sum, and noting that the sum-based gate can't be cleanly switched off for negative values. The exclusive-terms approach, where each digit's comparison is gated by the higher digits being equal, stays exact without needing that trick.

I'm settling on the exclusive-terms decomposition for the amount test, since it stays exact without needing a gating trick. I'm also checking the unit count for the threshold terms in the fee positions, which comes to about 216 units for that part.

I'm cutting the unit count by sharing the tier and weight terms, but the six distinct c-values mean they can't merge. Capping at 10 for the e-region still has to be handled explicitly, and I'm keeping the 217 total for now while I check headroom.

I'm tallying the unit count for the fee positions, skipping any threshold whose tens or units digit doesn't change, which leaves about 84 units for the non-capped cases.

I'm sizing the remaining units by counting only the threshold steps whose digit actually changes, and I'm checking the tens and units contributions for each combination. I'll keep the total well under the limit and note the zone and channel range checks for the test inputs.

I'm settling on how to cover the rest of the rules in the output region: each rule's expert writes zero padding there, so an empty position falls back to the PAD index. I'm also checking that the layer-0 and layer-1 experts stay gated to their own positions, so they don't leak into the input or tag positions.

I'm checking that the gate is exactly 1 for the tag position: the router logit is 200 for the tag dimension and 0 elsewhere, so the softmax weight is 1 in float32 and, given exp(−200) is negligible in float64, still exactly 1. I'm also confirming that attention leakage from excluded positions stays around 1e-81, which is negligible.

I'm checking the forward pass first, then setting the attention scores: a constant query in one dimension, with the target positions' keys scaled so they score 200. The tag head at position 1 only sees positions 0 and 1, so its copy is clean, and I'm leaving heads 2 and 3 empty.

I'm checking that the scratch dimensions are allocated starting at 133 so that each rule's experts don't collide, and that the L1 expert only reads scratch and position, never the token dimensions. I'm also confirming the attention aggregation at output positions picks up the layer-0 writes from the input positions.

I'm tallying the hidden-unit budget per rule for the first layer: about 8 units for the tier-zero rule, around 9 for the region rule, 31 for the channel-and-country rule, and 9 for the hazmat rule, with the days-and-amount rule adding 3 plus 10 comparator units.

I'm sizing the per-position digit features in layer 0: each digit gets a place-value weight, and indicator units flag whether a token falls in a given set at its position. Next I'm working out how the layer-1 step units for these features should be set up.

I'm writing a helper class that builds each expert's hidden units, with a method that adds a unit from input weights, a bias, and output weights. I'll also add gating helpers that count violated conditions on the position and binary features, so each step stays zero unless its conditions hold.

I'm defining the gating helper so each condition is a binary linear combination that must equal a required value, and the threshold steps are built from these gated units. For the T4 exclusive terms, each term requires the earlier equality flags to hold and the current greater flag to hold.

I'm going on with the T0 rate table: the tens and units digits of each threshold rate, with the D variant shifting rates above 10 down by 2. I'm checking each change between consecutive thresholds and only adding a step where the digit actually changes.

I'm working through the threshold steps for T1, using the cutoffs at 100, 500, 2000 and 10000, and I'll write each one with its own gating condition.

I'm writing the threshold units for the T1 rule, with base values per tier and a cap at 10 for the e-region, and setting the gating scale to 2^20 since the amounts stay below 99999.

Now I'm writing the T3 expert's first-layer units: an indicator for the last output position, steps for the weight and amount thresholds, and a gated check on the bad-zone flag.

I'm settling the T4 threshold setup: the day cutoffs at 16, 31, 61 and 91, with fees at 0, 25, 50, 100 and 200 and a doubled amount for the big case. I'll write the three output digits at positions 15 through 17.

I'm finishing the case split for the output digits: positions 15 through 17 get the base fee digits when the amount isn't doubled, and then a correction term for the doubled case, applied per exclusive day-range term.

I'm defining the exclusive term generator for the day thresholds: for each digit position i, a term requires the earlier digits to match and the current digit to be greater, plus one all-equal term. I'll gate the days-based units with a large enough scale so the penalty from up to six conditions always dominates.

I'm finishing the unit count for the threshold steps, with the gating scale set to 2^14 and about 162 units at most across the T4 terms. I'm also mapping the T4 amount digits to positions 5 through 9 and the days digits to positions 2 through 4, and the T0 income digits to positions 2 through 7 with status at position 8.

I'm mapping the remaining rules' input digits to their positions: dependents at position 9 for T0, quantity, region, tier and channel across positions 2 through 9 for T1, country, SKU and party for T2, and weight, side, zone and hazmat for T3. Then I'll get to writing the code.



---

Float32 is confirmed as the dtype, so I can move on to building the thing.



---

I'm now writing the rule-builder helpers: a general function that emits piecewise numeric output across the last positions, plus a padding helper that fills the leading positions with zeros.



---

I'm checking the count of 31 units for the T0 L1 case: one padding unit plus two dependent terms, each with two positions, where each step with a nonzero difference adds two, and zero-difference steps get skipped. That checks out. Next I'm setting up a reference implementation along with random and threshold tests.



---

I think I overwrote a global `L` that generate depends on, so I'm checking which names generate reads before I rename my variable to LET and restore the original.



---

I'm checking where `L` is used in `generate`, and I also notice I overwrote `TOK` with my own mapping, which is probably harmless. My guess is that `L` is the output length, maybe 8, versus the sequence length of 19, so I'll look at the constants to confirm.



---

Everything passes, so next I'm running broader sweeps: every zone and hazard combination for T3, all threshold combinations for T1, and days 0 to 999 near the amount threshold for T4. I also want to check the logit margins between the top two candidates for robustness, and confirm that changing one expert leaves the others untouched.



---

I just realized the multiplication approach is off: doubling 609350 gives 1218700, which has seven digits and is over 999999, so I'll skip those values.



---

I'm confirming the margin is exactly 1 and that the logits are exact integers. I'll also check the routes for other tags, sample a T3 case, and verify that position 0 routes to expert 0.



---

I've confirmed the BOS token goes to expert 0 with a gate of 1/12, but that expert outputs zero at that position, and position 0 has zero attention weight, so it never affects any output. That's worth noting in the write-up. Next I want to show patch isolation, either by changing the T4 threshold to 47500 or by adding a T2 list entry and rebuilding only that piece.

I'm going to check that the change stays contained by testing a T4 threshold of 47500, with 49999 to exercise the case where a digit is 9 and gets skipped. I'll do it with a modified builder that swaps the threshold through a global.



---

I'm checking my reference computation for the case where a is at least 50000, and the halving step looks fine. Next I'm wondering whether some input x could have the wrong length, and whether negative values of a could slip past the clipping, though the max(0, ...) bound seems to cover that. The conditional expression inside the min also looks correct on a second read.

I'm wondering whether the digit list `f` might be built from an inhomogeneous `x`, so I'm checking whether `a` could still be out of range and slip past the clipping.



---

The sandbox reset wiped everything, and nothing has been saved yet. I need to re-run the definitions. The timeout might come from generating 3000 × 5 samples, though 15000 ran fine earlier, so the forward pass per batch may be the slow part. I'll switch to smaller tests and re-create everything in one cell, saving the weights right away.



---

I've switched T1 over to per-tier indicators, so silver gets its own. Next I'll rerun the tests with sizes that account for timing, redefine the reference and generator, and then check that the patch holds up on the T4 amount threshold using small sets, with timing.



---

I'm going to run a quick test of the T4 amount threshold patch with a few different thresholds, then a T2 list patch test, checking that the other slots stay bit-identical. I'll keep both small so it doesn't take long.



---

The isolation check passed, so I can trust the result. The final weights were already saved and haven't changed since, so I just need to confirm the saved copy matches them.



---

I'm drafting the design doc now, covering the layout, shared parts, routing, and the arithmetic exactness conditions. I also need to report the test results honestly: all 40 examples passed, along with 5000 boundary-heavy random records and 408 hand-built threshold cases, with a logit margin of at least 1 on exact integer logits.

I'm also checking that the doc stands on its own, since the builder code was lost in an earlier sandbox reset but is available in this session.

