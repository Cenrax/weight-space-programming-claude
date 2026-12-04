I'm checking the environment first, then working out the T10 rule from the examples: each letter maps to an alphabet index, and the output letters seem to follow a shift of each input's index. I'm testing the offset on the first pair, where the output t sits one step past the input s.

I'm testing the reversed-and-shifted pattern against the second example and it holds, so the T10 rule looks like reverse the input then add one to each letter. Next I'm checking how the T10 tag gets routed through the router weights.

I'm going to check the actual router weights instead of relying on the doc's claim that it was verified on one example, since there may be other entries that affect T10. I also want to see whether the tag copy head handles T10 correctly.



---

The rule looks consistent: reverse the text, then shift each letter forward by one. Next I'll build expert 10, starting from a copy of expert 1 at layer 0 and an expert at layer 1 modeled on T3 with a shift of 1. Before copying, I want to check the structure of layer 1 expert 3, and also confirm how layer 1's Wo head 0 maps the fetched token dimensions 101 to 151.



---

I'm treating the tag as an int and the x values as strings, which should be fine. The fix is to set tag to 10. I also want a quick random regression check of the other tags against the rules, since their weights stay the same apart from the router rows at index 80, which only fire for tag 10.



---

I need to confirm that the saved weights loaded completely, so I'm checking the dict that load_saved_weights returns against the merged result.



---

The check came back clean, so the concern about TOK in the doc doesn't apply here, since the check runs against our example dicts. I'll report that briefly.

