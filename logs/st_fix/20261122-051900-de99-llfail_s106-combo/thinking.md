I'm settling on a fix that doesn't need testing: rewrite the network to reproduce the known heuristic controller from gymnasium's lunar_lander.py, since the current policy hovers high and drifts off the pad.

Still writing the heuristic controller...

Still working through the ground-contact behavior: I'm checking whether the side engines would keep firing and stop the body from sleeping, and I'm working through the deadzone arithmetic for a small horizontal offset.

I'm now checking the remaining piece of the heuristic, the hover target and the leg-contact gating, and whether the side engines would keep the lander awake once it touches down.

I'm comparing the heuristic's logic against the network's output: the hover term H should win when it exceeds the absolute angle term and the 0.05 threshold, otherwise the sign of A picks the side engine, and the result is close to the original controller.

Using |x| is the one piece that tanh can't express linearly, so I'm looking at a pair of tanh units to approximate it.

I'm trying to approximate |x| with tanh units, since a single linear combination can't produce it. A sum of shifted tanh terms might work, or a ramp-like construction, and I'm weighing which gives a usable approximation on [-1, 1].

I'm approximating |x| with a sum of shifted tanh steps, a grid of ramps that adds up to roughly the absolute value. Alternatively, a difference of two shifted tanh terms gives an even bump centered at zero, which might serve the same purpose.

I'm checking a bump built from two shifted tanh terms, which gives an even curve near zero that rises with |x|. It's only roughly linear, though, since it flattens near the ends and curves at zero, so I'll accept it as an approximation.

I'm now building |x| out of ReLU pieces, ReLU(x) + ReLU(-x), with each ReLU approximated by a stack of shifted tanh steps, and I'm weighing how many steps and how sharp they need to be to get a usable result.

I'm working out the absolute-value term so the hover target rises with distance from the pad, and I'm checking whether the sign convention for the angle target heads the lander toward center. I'm also clipping the angle target with a tanh unit in the first layer to keep it bounded.

I'm laying out the network in two layers: the first an eight-to-seventy-two tanh layer, the second another seventy-two-unit tanh layer feeding a linear output. Since the output has to be linear in the second layer, I'm working out how each needed quantity gets routed through those units.

I'm leaning toward a simpler setup: the first layer computes the clip and the absolute-value pieces directly, and the second layer handles A and H as roughly linear combinations.

I'm thinking about using a gating term on leg contact: subtracting a large amount from the side-engine logits when the legs touch, so neither side fires, and I'm working out how the hover logit should behave once the lander is on the ground.

I'm working out how the leg-contact case should behave: the position terms contribute only a small amount once the lander is near the ground, so the hover logit mostly reduces to the vertical speed.

Checking whether the leg-contact gate should also pull the hover logit down, since the position term alone may hover near the threshold once the lander is on the pad.

I'm adding a small negative bias to the hover logit for each leg in contact, and checking that a fast descent still triggers the main engine. I'm also noting that the side engines should stay off on touchdown, which matches the heuristic, and I'm considering whether the lander will fall asleep once it's resting on the legs.

Next I'm setting up the first layer: the angle-target term with its tanh clip, the absolute-value pieces for the hover target, and the leg and angle inputs feeding them.

Still writing the first-layer units: a clip unit, then small-scale tanh units for the angle and height terms.

Still writing the layer-2 units: I'm settling the tanh scaling for the A and H terms and working out how the error from each extra layer stacks up.

I'm setting the second layer's weights: the A estimate gets a small scale on the clip unit and a larger one on the angle-and-angular-velocity unit so the tanh stays close to linear. The H estimate combines the height unit with a scaled absolute-x term, and I'm adding a leg-contact unit that carries the two leg inputs through a gentle tanh.

Now I'm working out the gate for the side engines: I'll push the logits down by a large amount whenever a leg touches, using a tanh unit on the leg inputs to get a clean on/off signal.

Still working out the leg-contact penalty: a tanh unit on the leg inputs gives a clean on/off gate, and I'm checking that it pushes the side-engine logits far enough down when the lander touches and keeps the bias error tiny.

Still working out the |x| approximation with layer-1 step units, since vH can only take one nonlinearity before the output.

I'm building the ramp approximation for |x| from steps spaced 0.2 apart, each a scaled tanh, so the staircase tracks x at those points.

Checking the first absolute-value step: at x=0 the two step terms on either side add up to about 0.07, so the hover target picks up a small offset near the center. I'm considering folding that constant into the output bias so it doesn't shift the hover threshold.

Now I'm checking the absolute-value approximation numerically: the step terms at x=0.2 are adding up, and I'm weighing whether the constant offset of 0.93 keeps the zero-point accurate.

I'm checking that subtracting the constant offset would hurt the ramp away from zero, so I'll keep the 0.07 bias at the center and accept that it shifts the hover target by about 0.02, which is harmless near the ground.

Still writing the absolute-value step approximation...

Still writing the heuristic controller...

Still writing the heuristic controller...

Still working through the numbers for the hover and angle terms, checking how much the layer-1 linear units can cover before the tanh bends them.

Still working out the absolute-value approximation: the layer-2 hover term combines the height unit with the scaled step-based |x| estimate, and the constant part folds into the bias.

Next I'm checking the layer-2 tanh: since the comparisons are monotone and odd, scaling both sides by the same β keeps the decision boundaries intact.

Settling the output weights now: I'll set the logits to tanh of the hover and angle estimates, with the bias fixed at 0.05, and rewrite the second-layer connections so each unit carries only the terms it needs.

I'm weighing whether to zero out the unused layer-1 rows or just overwrite the needed incoming weights, since the edit count differs a lot between the two.

Still working out the weights: I'm zeroing the unused first-layer rows and biases so those units output exactly zero, and then setting only the second-layer connections from the units I actually need.

Still writing the layer-2 weights: zeroing the unused layer-1 rows and biases, and then setting the connections into the layer-2 units I need.

Still writing the first-layer weights for the remaining units.

Still writing the layer-1 weights: the positive and negative step units span the x range with spacing 0.2, and I'm checking that the staircase interpolates smoothly between steps, so at x=0.4 the summed steps land close to 0.4.

Still writing the layer-2 weights for the A and H estimates.

Still writing the layer-2 weights for the vH unit and the vG unit.

Still working out the output weights: the bias and the combined logit terms check out, and I'm wrapping up the third row and the leg gating.

Still checking the start-of-episode values for the heuristic: I'm working out what the hover term H comes to at the initial height and vertical speed.

Still setting the weights for the first 14 layer-1 units and the layer-2 connections into the three units I'm using.

Still writing the first-layer weights: the x, y, velocity, angle and leg rows, with the step units at the shared spacing.

Still writing the first-layer weights: the x-row gets 1.25 on the clip unit and ±8 on the step units, while the remaining layer-1 units are zeroed out.

Still writing the first-layer weight rows, zeroing out the remaining entries...

Still writing the first-layer and second-layer weights for the remaining units...

Still writing the first-layer weight rows...

Still checking the main-engine logit: it seems to win whenever the lander hovers, and it never picks the do-nothing action.

Checking the output biases now: logit 0 never wins, and its bias sits lowest at -0.098, which would explain why the do-nothing action never gets picked.

