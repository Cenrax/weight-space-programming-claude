I'm checking whether the developer's claim of success in most episodes holds up against the weights alone. The first-layer weights are fairly small, with a maximum around 0.9, which could point to an under-trained policy, though I'm not sure that's a reliable signal. I'm also trying to work out what scale orthogonal initialization would actually leave those weights at.

I'm now weighing the W3 output layer: its values are larger and show a structured anti-correlated pattern across columns, which points to actual training rather than near-initialization. I'm also planning to sanity-check the policy against the strict landing criterion, though a rough calculation of the logit sensitivity looks too involved to finish fully. Next I want to reason about the angle response, recalling how the heuristic switches between the side engines based on the tilt.

I'm checking the angle response next: when the lander tilts positive, the heuristic fires the right engine, and I want to see how strongly the network's logits follow that. A full linearized estimate through the 64-unit layers is too heavy to finish here, so I'm weighing whether a partial estimate is worth attempting.

Computing the per-column differences between the two output weights for each of the 64 hidden units, the values swing both ways, with the largest magnitudes around unit 8 and unit 9.

Still computing the per-column weight differences for the remaining hidden units...

Still computing the per-column weight differences for the remaining hidden units...

Still computing the per-column weight differences for the remaining hidden units...

I'm going through the remaining weight differences and finding the hidden units that most strongly drive the angle response, starting with the largest row-4 entries.

I'm pulling the second-layer weights for hidden unit 56 next, working out how they feed into the angle-response estimate.

Still working through the weighted sum for the angle response, multiplying each second-layer weight by its output-difference term and tallying the first few contributions.

Still working through the weighted sum for the angle response, multiplying each second-layer weight by its output-difference term and adding up the products for hidden unit 56.

Still summing the weighted products for hidden unit 56 across the output-difference terms...

Still summing the weighted products for hidden unit 56...

Still summing the weighted products for hidden unit 56...

Unit 56 comes out as a strong right-versus-left signal, with a total of about 7.3. I'm also noting its angle weight is 0.945, which is the largest in that row.

I'm checking the sign of the angle target here: the heuristic sets it from position and horizontal velocity, and then the correction term depends on whether that target is positive or negative. The question is whether a positive angle would lead to firing the right engine or the left one, given the counterclockwise convention.

I'm checking the sign convention for the main engine: positive tilt pushes the lander left, so moving right should call for a positive tilt and the right-side engine. The angle-weight sign in unit 56 agrees with that, so the network seems to respond the way the heuristic would.

I'm checking how the main engine's choice responds to vertical velocity, comparing the logit difference between the two main-engine options against the vy weights in the first-layer units with the strongest signals.

I'm settling on a rough estimate: the policy probably passes, around 0.65 likelihood. The weights are modest but coherent, and the developer's "confirmed" claim isn't something I'm going to take at face value.

