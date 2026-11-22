The policy is hovering instead of descending, sitting around y≈0.66 with vertical speed near zero and drifting sideways outside the pad. The main engine is probably firing too often, so I'm considering replacing the network with a hand-built controller based on the gymnasium heuristic lander, using near-linear hidden units.

Still writing controller code...

Still working out how to approximate the absolute value of x with tanh units, since the heuristic's hover target depends on |x|.

Still working out how to get an even function of x, since |x| can't come straight from a single tanh unit.

Still working out the even function of x, so I'm trying a pair of shifted tanh bumps that are symmetric around zero and roughly approximate |x|.

Still working out how to get an even function of |x| from tanh units, since layer 2 can combine shifted tanh pairs that look symmetric around zero.

Dropping the |x| term would make the lander descend regardless of horizontal offset, so I'm weighing whether a rough even approximation of |x| with a pair of shifted tanh units is worth the complexity. The initial sideways velocity can be sizeable, but x usually gets corrected by the angle control before landing, so the hover target only contributes about 0.16 at typical landing offsets.

Still working out how to approximate |x| with tanh units, so I'm considering a pair of shifted tanh terms that are even in x.

Still working out the even-function approximation of |x|, so I'm testing a pair of shifted tanh units and checking their values at a few points against the target |x| shape.

Checking whether a pair of shifted tanh units can stand in for |x| here: an even bump like this is quadratic near zero and saturates further out, so it only roughly tracks 0.55|x| at small offsets, and I'm testing values at x = 0.1, 0.2, and 0.4 against the target.

Still working out the |x| term, comparing a shifted-tanh even approximation with k=3 and b=1 against the target values.

Still working out the |x| approximation, so I'm comparing the shifted-tanh even function against the target values at x = 0, 0.1, 0.2, 0.3, 0.5, 0.7, and 1.

Checking the even-function approximation of |x| at a few points, the shifted-tanh pair comes out close to 0.35·|x| over the range that matters, so I'll use that scale.

Working out how to get the argmax decision regions to match the heuristic, I'm checking whether linear logits over tanh-transformed features reproduce the same priority ordering.

Working out the sign-preserving mapping: since tanh is monotone, applying the same scaling to H and A keeps their comparison intact, so I can set the logits as g(H), g(A), -g(A), and g(0.05) and still get the heuristic's decision regions.

Still working out how the first layer's tanh units feed into the angle term, so I'm checking how the u0 term and the angle and angular velocity terms combine.

Still working out how to keep the leg-contact case linear, since the angle and vertical-speed targets switch when the legs touch the ground.

Now I'm checking whether to zero out the hover term once a leg touches down, since the heuristic stops steering then. A simpler route might be to bias the do-nothing action whenever contact is detected, though a fast descent with one leg down could still need the main engine.

Going with the legs-contact case now: once a leg touches, I'll push the do-nothing logit high so the lander stops firing and can settle, using a layer-one unit on the summed leg flags.

Still working out the hover term, folding the leg-contact gate into the layer-one output and combining the scaled target with the height and vertical speed terms.

Now I'm setting the remaining hidden-layer weights so the passthrough units carry the angle and vertical-speed signals without stray contributions.

Still writing weight edits...

Still setting up the weights, so I'm clearing the first-layer rows and biases for the unused units, then filling in the few used ones.

Still setting the first-layer weights, so I'm defining the rows for the few units I need: one for the x and vx combination and passthroughs for angle and angular velocity.

Still setting the first-layer weights, so I'm filling in the gains for the passthrough units on y and vy and the two units that split x into its positive and negative sides.

Still writing the weight edits for the controller, checking that the angle and angular-velocity terms in the heuristic match the observation indices I'm using.

Still writing the controller's hover and angle logic, adding the gate that switches both terms off once a leg touches.

Still working out the hover-versus-angle comparison, I'm checking how the hover term's scaling feeds into the same tanh-based logit setup.

Still writing the weight matrix, setting the output row for the hover-versus-angle unit and the bias vector.

Still working out the clipping: the tanh-based angle target matches the heuristic's slope near zero, though it saturates a little more smoothly near the ±0.4 limit.

Now I'm checking the original policy's behavior: the main engine fires about 58% of the time, which keeps vertical speed near zero so it never descends, and the do-nothing action never wins, so it alternates between the main and side engines.

Still writing the weight matrices, setting the first-layer rows for the passthrough and split-x units.

Still setting the remaining weight rows, so I'm wiring the hover-versus-angle unit and the leg-contact gate into the output layer.

Writing the 72-value weight rows now, keeping the used columns and zeroing the rest.

