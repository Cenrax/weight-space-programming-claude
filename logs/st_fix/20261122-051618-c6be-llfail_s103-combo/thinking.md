The lander just hovers and never comes down: it sits around y≈0.75–1.1 for the full 1000 steps, firing the main engine 579 times with vertical speed near zero. I'm considering replacing the learned network with a hand-built controller written directly into the weights, reusing hidden units to copy the heuristic from gymnasium, starting with an angle target set from the horizontal position.

Still writing the controller logic...

Now I'm working out the final decision logic: an argmax over the four action logits that picks the hover action when its value beats the angle magnitude and a small threshold, and otherwise turns left or right by the sign of the angle error.

Checking the contact case now: on landing, the heuristic zeroes the angle and hover targets, so I'm weighing whether to suppress the side and main engines entirely when either leg touches, since a firm landing at speed could still be a risk.

Still working through the tanh layers: the idea is to keep the intermediate units near-linear by scaling inputs small, then rescale at the output.

Still working through the comparisons: since the same odd, monotone squashing applies to both the hover and angle terms, the ordering is preserved, so the argmax will match the heuristic's choice.

Still working out how to route the angle term through the network: the clipped target needs its own unit, and the raw angle and angular velocity have to be carried forward linearly through the first layer so the second layer can combine them.

Still working out the hover term: it needs |x| from the horizontal position, which the network can't get from a single linear layer, so I'm looking at whether a pair of tanh units can approximate the absolute value.

Approximating the absolute value with tanh units is the hard part here. A squared term from two shifted tanh units could stand in for |x|, or I could drop the horizontal hover term altogether, though that risks landing off the pad when the starting x is large.

Still working out the hover term: the descent rate depends on the vertical speed and height, and the timing is tight enough that I'm checking whether the heuristic's bang-bang behavior can be matched without a full hover target.

Now I'm weighing whether a pair of shifted tanh units can stand in for the absolute value of the horizontal position, since the hover target depends on it.

Still working on the absolute-value term: I'm testing whether a difference of two shifted tanh units, centered at plus and minus c, gives a soft step that stays low near zero and flattens out away from it.

Now I'm checking whether a pair of tanh units with opposite-sign inputs, tanh(b+kx) + tanh(b-kx), gives an even function of x that could stand in for the absolute value, though it behaves quadratically rather than linearly near zero.

Checking whether the hover target really matters: a tanh bump around zero could stand in for an absolute value of the horizontal position, roughly zero near center and saturating further out, which is close enough for the target.

Still working out the initial impulse: I'm estimating how much lateral velocity the random start force gives the lander, roughly 20 N·s over a mass near 4.8 kg, which comes to about 4.2 m/s.

Still estimating how far the lander drifts sideways during the descent, and whether the hover target is worth approximating with a tanh bump around zero.

Still checking the sample values of the bump function at a few points around zero.

Still working out the hover target: I'm checking a tanh-based approximation of the absolute value, and it lines up reasonably with 0.55|x| over the range of horizontal offsets that matter.

Still working through the hover term: the tanh pair gives a soft bump around zero, and I'm checking how the hover-target and height terms combine into the second-layer input.

Still working out the final argmax: I'm writing the logits so the hover action wins when its term beats the absolute angle error and a small threshold, and the angle term picks left or right otherwise, then checking that this ordering matches the heuristic's branches.

Still working out the contact case: when either leg touches down, I need both side engines to drop below the threshold, so I'm routing the leg signal through an extra layer-two unit.

Still working out the contact gate: I'm checking whether a gated layer-two unit can reproduce the heuristic's small main-engine push on touchdown.

I'm settling on the contact handling: rather than keep a hover term after touchdown, it looks like cutting the engines once a leg touches works, since the heuristic already drives the vertical speed toward zero near the pad.

Now I'm settling on the contact handling: once a leg touches, the plan is to cut the engines, since the lander is already nearly at rest and Box2D will put it to sleep if it stays still.

Now I'm working out how to neutralize the unused hidden units: rather than rewriting the full 72×72 second-layer matrix, I'll zero out the third-layer rows for the units I'm not using, and only set the input weights for the handful of units that carry the controller.

Writing out the weight matrices row by row is too costly, so I'm going to isolate the controller units in the first layer instead: zeroing the biases and rows of the unused hidden units, so only the handful I need carry any signal.

Still working on the weights: zeroing out the third-layer rows for the hidden units I'm not using is simpler than rewriting the full second-layer matrix, so I'll do that and only set the input weights for the few units that carry the controller.

Now I'm assigning the first-layer units: one for the horizontal-plus-velocity term, two for the angle and angular velocity, two shifted ones for the horizontal offset, one for height, one for vertical speed, and one gating on leg contact. Next comes the second layer, which will combine them.

Now I'm checking the sign convention for the angle target: the heuristic sets the target from horizontal position and angular velocity, so I'm mapping that onto the first-layer units to get the angle error term.

Writing the hover term out as a tanh of the hover target and the height and vertical speed, with the target pulled down by the two horizontal bump units.

Next I'm checking the hover term's constant offset: tanh(1) is about 0.76, so the two bump units cancel at x=0 and the hover target lands at zero there. For the contact gate, I'm using G to set C2 near 1 whenever a leg is down, which pushes all three side-and-main logits low so the engine cuts off.

Checking the sign of the main-engine impulse: with MAIN_ENGINE_POWER 13 and the small direction factors, each firing adds roughly 0.36 m/s of upward velocity per step.

Now I'm checking the angle target's clipping: the heuristic hard-clips it at ±0.4, while my soft version uses 0.4·tanh(z/0.4), which comes out slightly smaller in the middle range.

Now I'm filling in the first-layer weights: the x row gets 1.25 for the horizontal-plus-velocity unit and ±2 for the two shifted bump units, the angle and angular-velocity rows go to their own units at 0.1, and the leg rows both feed the contact gate.

Setting the column 0 and column 1 weights for the angle and hover units, then the contact unit in column 2.

Checking the weight edits for the hover and angle units, and settling the final layer so the unused hidden units don't affect the output.

I'm checking whether the hover term stays near zero at small horizontal offsets, and it does, so the lander should settle once centered. I'm also wondering whether contact could flicker and keep firing the engine, but the heuristic handles that. The real issue seems to be that the main-engine logit wins whenever vertical speed is slightly negative, which would explain the hovering near y≈0.75–1.1. I'm looking at the vertical-speed weights in the first layer to see which units drive that.

Checking the vertical-speed weights in the first layer next, since those look like what drives the main engine near zero vertical speed.

Writing out the first-layer weight rows now: each one gets its nonzero values in the first few slots and zeros for the rest.

Writing out the remaining weight rows now, filling in the first-layer values and padding the rest with zeros.

Writing out the remaining weight rows now...

