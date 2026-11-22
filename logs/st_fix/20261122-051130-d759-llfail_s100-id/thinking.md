I'm planning to set the network weights directly to mimic a known heuristic controller, using the hidden units as near-linear pass-throughs so the outputs act like logits.

Checking the hover and angle conditions now: action 2 wins only when hover_todo clears both 0.05 and |angle_todo|, and the other actions follow from the angle thresholds.

I'm working through how to handle the clip and the leg-contact override, since those are the parts that don't fit a purely linear mapping. The leg override sets the angle term to zero and the hover term to a damped vertical velocity, and I'm weighing whether saturating units could approximate that switch or whether ignoring it is acceptable.

I'm now checking whether the absolute value of the angle can be built from tanh units, since a single layer can't produce it directly. The hover target depends on |x|, so that piece has to come from a two-layer approximation.

I'm now considering whether the absolute value of the horizontal position could be approximated using pairs of saturating tanh units, or whether a staircase of them would do. Another option is to drop the |x| term altogether, or replace it with an even function, since a single linear layer can't produce it.

I'm checking whether an even function of x can come from two tanh units, f(x) = tanh(kx - c) + tanh(-kx - c), and working through a few values with k=5 and c=1 to see how closely it tracks |x|.

I'm checking how the hover target would look if I drop the |x| term entirely and set it to zero, so the descent rate is limited only by the current height.

I'm going to keep the tanh-saturation trick for the angle target, since a hidden unit at 2.5·(0.5x + vx) naturally clips it to about ±0.4. I'll note that tanh is softer than a hard clip, but that should be fine for this approximation. Next I'm weighing how the leg-contact override would fit in.

I'm going to handle the leg-contact gating with a pair of tanh units, one shifted up and one shifted down by a large bias tied to the leg input. When the legs are off the ground, the pair sums to roughly twice the linear term, and when they're on it cancels to about zero, which is the override I need.

I'm considering a soft gate for the leg-contact case: a pair of tanh units shifted by a large bias tied to the leg inputs, so their sum cancels when a leg touches the ground and acts as a normal linear term otherwise. Done this way, the override comes almost entirely from the gate's bias, with only a very small residual slope left.

Still sorting out the leg-contact case: I'm considering whether to boost the do-nothing logit on touchdown and keep the vertical-speed term, since the main engine may still need to cancel a small downward speed.

I'm working out how to suppress the side and main-engine logits on leg contact, which can be done with a linear term from the leg input. The open question is the hover term on the ground, where y is near zero but the |x| contribution could still push the main engine on.

I'm settling on the leg-contact handling: subtracting a term proportional to the leg count from the do-nothing-adjacent hover logit, so the main engine only fires on touchdown if the vertical speed is clearly downward. I'm also wondering whether the lander can actually be put to sleep afterward, since that depends on the body staying at rest for a while.

Now I'm setting up the layer-2 units with the remaining weights, keeping the unused hidden units zeroed out so they don't contribute.

Rather than editing each of the 64 weights per designed unit, I'm considering a shortcut that zeroes out the whole column at once and then sets only the few entries I need.

Zeroing every first-layer unit I don't use, by clearing their input weights and biases, means their outputs are zero and whatever second-layer weights point at them stop mattering. So I'd only need to rewrite the first-layer rows and biases wholesale, then set the second-layer entries for the designed units.

Still writing the network weights...

Still writing the network weights...

Still writing the network weights...

Still checking the tanh-pair approximation for |x| across a range of x values.

Still writing the network weights...

Still writing the network weights...

Still writing the network weights...

Still writing the network weights...

Still writing the network weights...

Still checking how the leg-contact term and the |x| approximation combine at the logit level.

Still checking that the clipped angle target matches the heuristic's sign convention, and confirming the action thresholds line up.

Still checking the leg-contact handling against the heuristic's convention, where on ground contact the hover target is zeroed out.

Still working out the leg-contact term: I'm checking how the y offset on touchdown and the leg penalty compare against the small hover-target contribution near the pad.

Still writing the network weights...

Still writing the network weights...

Still writing the network weights...

Still writing the network weights...

Still writing the network weights...

Still writing the network weights...

Still writing the network weights...

Still writing the network weights...

Checking that the leg-contact override zeroes out the side engines, which it does.

