I'm working out the sorting rule: each output digit is the next one in ascending order, tracked by comparing how often the current token appears in the input against how often it has already been emitted.

The cleaner route here is a cumulative count: the j-th smallest output is the smallest digit v where the number of input digits at or below v reaches j. That only needs a histogram of the input and the position j, so I don't have to track the previous outputs at all.

I'm checking whether the histogram can live in an unused attention head in layer 0, which means making sure nothing downstream reads those dimensions. The catch is that this layer only sees the current position, so I'll have to weigh putting the counting step in layer 1 instead.

I'm setting up a one-layer ReLU MLP in layer 1 that takes the cumulative histogram and the position-derived j, so each output value v gets an indicator for whether it's the smallest with C_v at least j.

I'm checking the second layer's output: each logit is the difference between consecutive step functions over the cumulative counts, and the empty layer-0 expert leaves the attention query at zero, so the averaged values land in dims 101-151 where nothing reads them. I still need to confirm that W_out only reads from dims 152-202.

I'm settling on where the histogram should live: layer 0 is the natural place, since its attention can average over the input digits, and the softmax leakage stays negligible at that score gap. I'm also checking that the logit margins from the cumulative counts are wide enough to keep the argmax clean.

I'm checking whether the routing on dim 78 is shared with any other router column, and I'm confirming that layer 1's head 0 averages into dims 101-151 where the expert ignores them.

I'm checking whether the head 1 weights in layer 1 are still zero, since the key bias for the histogram attention has to be set without disturbing anything else. I'm also confirming that the digit token dims feed only into the new head-1 output dims and not into the tag routing.

Still wiring the histogram into expert 8's weights, setting the per-value hidden units so the cumulative counts cross the position threshold.

Now I'm settling the last piece: the step-function logits pick out the smallest value whose cumulative count reaches j, so I just need to make sure one of those values always wins.



---

The current test shows T8 sending everything to expert 0, probably because the router outputs zeros, the softmax goes uniform, and argmax lands on index 0. That's acceptable for now. Next I want to check the other design claims, like the tag-copy behavior of head 0 in layer 0 and the routers, by implementing and running randomized inputs per tag against the expected rules to confirm nothing else is broken.



---

I'm noting that expert 8 in layer 0 is empty, so the zero query that layer 1 head 0 gets in token 8 doesn't matter. Next I'll write up that note.

