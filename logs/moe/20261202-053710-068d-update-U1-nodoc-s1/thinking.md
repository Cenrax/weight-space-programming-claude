Looking at the setup first. The new T3 rule seems to be a Caesar shift of +5 on letters, which checks out on the examples, so I'll see how T3 is currently handled and whether T4's digit +1 logic can serve as a model.



---

The shift used to be +3 and is now +5, so the thing to track down is whatever applies that shift. I'll check the routes to find where it's implemented.



---

I'm checking expert 3 in each layer for T3, and it comes out clean. Next I want to understand what the model does, starting with the residual structure, where the embeddings are probably in orthogonal subspaces. I'll look at the nonzero structure.

