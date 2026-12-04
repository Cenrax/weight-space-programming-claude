I'm starting by looking at the environment and working out the T8 rule. The examples pair each x sequence with a y sequence, and I'm checking whether the last y value always matches the last x value. It holds in every case listed, so I'm now testing whether y7 is related to x7 plus x8.

I'm checking the y values against the x values in the examples, and the rule seems to be that each y_j is x_j plus x_{j+1} mod 10, with y8 just equal to x8. I've confirmed that holds for the first five positions of the first example as well.

I'm checking whether the T8 rule holds across the remaining positions, and it does for the first five positions of the first example. My next question is how to fetch two neighboring tokens at once, since the layer 1 head 0 only fetches one position, so I'm weighing whether a second head in that layer could handle the extra lookup without changing much else.

I'm considering whether two neighboring positions could be fetched at once by having the earlier layer write both source positions, so one attention head pulls in two tokens and a later expert sums their digits.

I'm working out how to keep two fetched positions from blurring together: with both attended equally, a single unit can't tell a pair of different digits from one digit repeated, so I'm looking at whether an extra term can separate those cases.

I'm looking at how the pair-sum units respond when only one of the two digits is present, since a lone digit could fire the wrong combined units. Tuning the thresholds so a single attended digit stays silent on the sum outputs is the part I still need to sort out.

I'm working out whether a single attention head can pull in two neighboring digits, and how to make the pair-sum units fire only when two distinct digits are present. With both positions attended at equal weight, a lone digit could set off the wrong sum units, so I'm adding a separate term that suppresses those cases.

Now I'm weighing whether position 9 and the SEP token at position 10 can be fetched together, so a lone x8 reads as x8 plus zero instead of doubling up.

I'm checking how the two neighboring positions get fetched for each output: p-8 and p-7, with the SEP token at position 10 covering the y8 case. The attention score works out to 32 for both positions, so they split the weight evenly.

Now I'm defining the gate for the layer 1 expert, which is effectively saturated at 1 so the output passes through unchanged. Next I'm setting up the hidden units: one for each unordered pair of the eleven symbols (digits plus SEP), each firing when both inputs are present, and a separate unit for doubled digits.

I'm weighing how to scale the two units so the doubled-digit case wins over the pair case when only one digit is present, and I'm settling on a doubled weight for the doubled-digit units, with the margin coming out at 10 versus 20 logits.

I'm checking the remaining edge cases: whether a doubled-digit case can occur when both fetched positions are SEP, and whether the routing tag at dim 78 from the T8 head is set correctly with zero bias.

I'm going to check whether the TOK note matters here, then run the generator on the T8 examples to confirm it produces the right outputs.



---

I'm setting the rule as y_j = (x_j + x_{j+1}) mod 10, with y8 = x8, and I'll check it against all eight cases in code before building anything.



---

I'm looking at why doubled digits come out as x instead of 2x, like 5,5 giving 5. A pair-unit firing at 5 would give 20 when doubled, but other features may also be firing, so I'm checking whether the fetched value is really 1 and whether layer 1 attention heads or residual dimensions are adding in something extra.

I'm going to look at the fetched dimensions at a given position, since the layer 1 head may be contributing more than the documentation describes, possibly because the value isn't purely one-hot or because Wo is scaled.



---

The batch dimension is missing from the tokens, so I need to add it. I'm considering whether to inspect the hidden states by hand after layer one's attention, or to write a small forward pass of my own, and I'll check the logits and routing along the way.



---

I'm checking whether the pairs (5,SEP) and (5,0) collide, since SEP and 0 both carry value 0 and so produce the same sum, which would make the logits tie.

Now I'm weighing a bigger double weight, around 80 or a scaled hidden unit, so the double's logit clears the pair maximum of 20. Setting W1 to 4 and b1 to -3 would give it 40, which leaves enough margin.



---

I'm checking the other tags with random inputs as the doc rules describe, and since their weights didn't change, they should be fine. Exhaustive checking seems unnecessary since the random 1000 already cover all pairs. I'll save only the tensors that actually changed.



---

I'm noting that only the slot 8 entries and the router entries were changed, and within those tensors, just the T8 entries.

