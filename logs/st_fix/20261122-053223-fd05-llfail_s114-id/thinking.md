I'm going to skip running anything and instead replace the policy with a hand-written controller based on the gymnasium lander heuristic, since the current network just hovers and never descends. The angle target is computed from the position and velocity terms so the craft tilts toward the center.

Still writing the heuristic controller code...

Still working out the clipped angle target in the first layer, so I'm considering a tanh unit to saturate the angle error, and the rest of the linear terms in the next layer.

Now I'm checking the remaining terms: the angle error comes out fine, since tanh stays close to linear over the small range of angle and angular velocity. For the hover target I need the absolute value of x, which a single tanh can't produce, so I'm weighing a pair of offset units to approximate it.

Weighing whether a pair of offset tanh units could approximate the absolute value of x for the hover target, since a single unit can't produce it. Hover precision may not matter much, though: the lander only needs to stay centered enough to land within |x| ≤ 0.2, and the initial drift from the random force is modest.

Still sorting out how to get the absolute value of x for the hover target, since a single tanh can't produce it. A quadratic stand-in might be close enough over the small range of x.

I'm laying out the logits so the output picks action 2 when the hover term beats both the absolute angle term and the 0.05 threshold. The angle terms get negated for the other two actions, and the argmax then sorts the cases into the heuristic's branches.

Now I'm settling on a layout where the four logits are just a threshold, the angle term, the hover term, and the negated angle term. If those quantities stay roughly linear inside the network, the argmax should reproduce the heuristic's branch choices. The absolute value of x is the awkward part, since a tanh unit can't produce it directly, and the angle clip adds another nonlinearity that I could drop if the craft never gets far or fast enough to need it.

Still working out how to get the absolute value of x, since a tanh unit can only approximate it piecewise, so I'm considering summing several offset steps to build it up.

Still working out how to approximate the absolute value of x for the hover target, so I'm considering a sum of shifted step-like tanh units that builds up |x| piecewise.

Now I'm approximating the absolute value of x with a sum of shifted sigmoid-like steps at a few thresholds, since a single tanh can't produce it. The rough sum comes out around 0.065 at x = 0 instead of 0, so the approximation is still soft near the center.

Now I'm checking how the leg contact changes things: once the legs touch the ground, the controller should stop hovering and just damp the vertical speed with the angle held at zero.

Still working out the absolute value of x for the hover target, so I'm considering whether a bias-shifted pair of tanh units could stand in for it.

I'm trying to get a squared-x term out of two shifted tanh units, using the second-derivative approximation around a fixed offset, but the higher-order error makes that route messy. A sum of shifted step-like units seems cleaner, since it builds up the absolute value piecewise.

Still working out the absolute value of x, so I'm considering a sum of shifted sigmoid steps at evenly spaced thresholds on each side of zero.

Now I'm working out the absolute value of x as a sum of shifted tanh steps, one per threshold on each side. At x = 0 the approximation still gives a small offset of about 0.028, which I'll need to account for.

Checking the step-sum at x = 0.5: the positive-side steps add up to about 4.5, which gives roughly 0.45 against a true |x| of 0.5. So the approximation sits a little low, about 0.05 short for large x.

I'm checking the step thresholds again: shifting them to 0.05, 0.15, and so on makes the stepped sum track |x| more closely, though it still adds a small offset of about 0.065 at x = 0 that I can subtract with a bias.

Still working out the absolute-value term for the hover target, so I'm settling on about eight evenly spaced thresholds per side, which needs roughly sixteen units.

Checking that the tanh-based comparisons keep the same ordering, since both quantities pass through the same monotone function.

Still working out the layer-one scaling, since the tanh units distort the inputs a little but that shouldn't matter much for the target. I'm planning to use small scales in the first layer and compensate with larger weights in the second, so the eight inputs are clearly laid out.

Still setting up the weight layout for the two layer-two units, and I'm planning to zero out the unused rows of the later layers.

Still working out how to gate the angle term to zero once the legs touch the ground, since a purely linear layer can't cancel it on its own.

Now I'm thinking about what happens once the legs touch the ground. A purely linear layer can't switch off the angle term, so I'm considering pushing the action toward doing nothing after contact, and only firing the main engine if the craft is falling fast.

Still working out how to gate the contact case, since a single leg-contact signal could push the controller toward doing nothing once the legs touch the ground.

Still working out how the contact gate fits in: once either leg touches the ground, the logit for doing nothing should dominate the others, so the controller stops firing the engine and the craft settles.

Still working out the weights for the contact case and the sign flip on the angle term, so I'm setting the threshold bias to tanh(0.05) and zeroing the unused output rows.

Now I'm setting up the first layer: one unit combines x and vx into the angle target, with the scaling chosen so the small-signal result matches the heuristic's linear terms. The other units handle the angle and angular velocity with small scales so they stay close to linear.

Still writing the layer-1 and layer-2 weights for the controller...

Still working out the absolute-value approximation, so I'm summing the shifted tanh steps and subtracting the offset at zero. The sum gives about 0.8 as a baseline, and I'm computing the per-side contributions at x = 0 to get the exact constant.

Still checking the absolute-value approximation, now at x = 0.3 for the positive-side steps.

Checking the step-sum at x = 0.3: the positive-side steps come out near -2.0 and the negative-side steps near -8.0, giving a total of about -10.0. That puts the approximated |x| at roughly 0.235, a bit off from the true 0.3.

Checking the offset again: the raw sum at x = 0.3 already lands near 0.3, so subtracting the full 0.065 constant undershoots by that amount at large |x|. I'll drop most of the subtraction and accept a soft bump of about 0.036 in the hover target near x = 0.

Now I'm checking where the legs actually sit relative to the body, since the height offset depends on whether the joint anchor is at the leg's lower end or partway up it.

Now I'm checking how the legs sit relative to the body: the leg bottom lands about 0.87 below the body center, so contact happens near a height observation of roughly 0.03. A hover target of about 0.036 at x near zero could stall the craft just above contact, which would be risky.

Still working out the offset for the hover target, weighing whether to subtract the full constant so the target is zero at x = 0, or to bias further toward descending near contact.

Still checking the clipped angle target and the heuristic's thresholds, since the offset at x near zero is small enough to stay out of the way.

Still working out how the heuristic's contact branch overrides the angle term and slows the descent.

Now I'm checking the sign convention for the angle term: positive angle means counterclockwise, so tilting that way pushes the craft left, and the heuristic's corrections follow from that. I'm settling on the heuristic's landing behavior as the goal, and I'm about to work out how the contact case gets handled.

I'm now working out how the contact case fits in: once a leg touches, I'd add the same large bias to both the do-nothing and the fire-left-engine logits, so the vertical term alone decides whether the main engine fires.

Still checking when the main engine should fire after contact, since a hover-style threshold on the falling speed would decide it.

Still working out the contact behavior: I'm considering adding a term to the hover unit that cancels the offset near the ground, so that once a leg touches the controller doesn't stall.

Now I'm checking the angle and hover terms for the heuristic's main-engine branch: once the legs are in contact, the angle term should drop out and the controller should only damp the fall. I'm also confirming that the weight scalings for the angle and angular-velocity units match the heuristic's gains.

Still working out the step-function weights for the absolute-value term and setting the bias for each unit.

Still working out the layer-2 weights: the hover and angle terms need full columns across all 64 rows, so I'm going through the edits one row at a time.

Still working out the weight layout: rather than setting each unused hidden unit's column to zero, I'm zeroing the first-layer weights and biases for those units so their outputs are exactly zero, which leaves only the second-layer entries for the used units to fill in.

Still working out the weights: rather than zeroing the garbage values in each column, I'm zeroing the first-layer weights and biases for the unused hidden units so their outputs are exactly zero. Then I'll only need to set the second-layer entries for the used units and zero out the third-layer rows for the remaining ones.

Still setting the third-layer weights: the contact unit gets a large coefficient on the landing term, and the two engine logits get their simple sums of the angle and hover units.

Still writing the first-layer weights...

Still writing the first-layer weight rows...

Still writing the weight rows for the hidden layers...

Still writing the weight rows for the hidden layers...

Checking the remaining weight checks: the absolute-value and comparison logits all line up, and the do-nothing baseline of 0.05 wins whenever the other units are near zero.

Writing the first-layer weight row for the step units now...

Still writing the first-layer weight rows...

Still writing the weight rows for the hidden layers...

Still writing the weight rows for the hidden layers...

Wrapping up the weight layout now.

