I'm testing whether the rule is a cumulative sum mod 10: checking the first few outputs against the running total of the inputs, and it fits so far.

Now I'm checking the running-sum pattern against the remaining outputs, and it holds through the end. Next I plan to copy T5's expert into both layers, with layer 1's output weights changed to add the current and fetched tokens mod 10, and to verify the router weights and expert behavior in the session before relying on them.



---

I'm working through a running sum mod 10. The current check on T8 is whether it just passes the input through. I suspect it routes to expert 0, since all the logits come out equal and argmax picks the first index. Next I want to look at the structure of layer-1 expert 5.



---

I'm building expert 8 by copying expert 5 from layer 0, and in layer 1 I'm keeping the W1 and b1 copy while rewriting W2 so each unit maps its (a,b) from W1 to (a+b)%10, with SEP mapping to b. The gate should come out near 1, since the router gives 20 against 0 for the others and the softmax works out to about 1. I'll construct it explicitly by design instead of copying.

