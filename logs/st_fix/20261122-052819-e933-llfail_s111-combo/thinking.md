The lander keeps hovering near y≈1.0 and never descends, so it is firing the main engine too often. I'm considering a hand-written heuristic controller built on the network's hidden units, and I'm sketching a known gymnasium-style one that computes an angle target from position and angle, clamped to a small range, plus a hover target scaled by horizontal offset.

Still writing the controller logic...

Still working through how to zero out the unused hidden units so the hand-built controller is the only thing driving the outputs.

Next I'm zeroing out the unused first-layer units and their biases so the hand-built controller is the only thing driving the outputs. I'll then set the remaining weights and the output-layer biases to implement the decision rule: fire the side thrusters or the main engine based on which of the two targets dominates, and do nothing otherwise.

I'm mapping the heuristic's decision onto the logits: the heuristic's choice of main engine, left, or right falls out of which of H, A, or -A is largest against a fixed 0.05 threshold, so argmax reproduces it. Since the output has to be linear in A and H, I'll route them through two tanh layers in their near-linear regime, scaling the inputs down so the network behaves linearly.

Checking whether the logits can stay monotone in A and H through the tanh layers: a shared monotone f applied to each of A, -A, H and the constant 0.05 preserves the argmax, so the two-layer tanh design still reproduces the heuristic's ordering.

I'm checking whether passing A and H through the two tanh layers keeps the ordering intact, scaling the inputs by some k so they don't saturate. Since each logit is the same monotone function applied to A, -A, H, or the 0.05 threshold, the argmax should stay the same, and the remaining question is choosing a k that avoids ties.

I'm handling the legs-contact case next: when a leg touches down, the heuristic zeroes the angle term and switches the hover term to a damping on vertical speed, which is hard to express linearly. Since vertical speed is near zero after landing, the hover term should be small anyway, so I'm weighing whether dropping the contact branch is acceptable.

I'm checking whether the side-engine term could keep firing once the lander is on the pad, since a small leftover angle term might stop it from settling. On the ground the angle should be small, so the term should stay under the 0.05 threshold, but I'm not yet sure the lander will actually go to sleep.

Now I'm thinking about the leg-contact case: I could use the leg indicators to gate the logits, subtracting a large term from the side and main engine logits when either leg touches down, so the lander stops firing once it lands.

Now I'm weighing whether to force action 0 whenever a leg touches, since the heuristic would still fire the main engine if the descent is fast enough. Landing on contact with a modest descent speed seems likely to be fine, so I'm leaning toward cutting the engines.

I'm weighing whether to cut the main engine as well as the side engines once a leg touches down. Since the heuristic's vertical term already slows the descent to near zero, I'm leaning toward suppressing all engine logits on contact, though I'm not sure that's safe if the lander is still falling fast.

I'm wondering whether the lander's height on the ground is small enough that the horizontal term alone, at the pad's edge, would keep the main engine firing, so I'm checking what the observed y reads when the legs are resting.

I'm considering whether to suppress the main engine as well as the side engines once a leg touches, since landed height should sit near zero and the hover term would then be small. I'll gate the main engine logit off on contact too, with the possibility of keeping it on if the descent is fast.

Now I'm looking at how to get an absolute value out of tanh units, since the hover target scales with |x|. One option is a symmetric pair of shifted tanh terms, which gives an even function that roughly behaves like |x| outside a small band.

Now I'm checking whether a symmetric pair of shifted tanh terms can approximate x² well enough to stand in for |x| in the hover target, with the scale chosen so the values at the pad's edge stay under the firing threshold.

I'm weighing whether the hover target's |x| term is worth keeping, since without it the lander may miss the pad on some landings. I'm considering approximating it with an even function built from shifted tanh units, which would push the nonlinear part into the second layer.

Next I'm writing out the coefficients for the angle term A, keeping the inputs scaled small so the first tanh layer stays close to linear.

I'm working out the angle target as a clipped function of horizontal position and velocity, and I can get the clip from a tanh layer by scaling the input and multiplying the output by 0.4. I also need to settle the sign convention, since the heuristic's angle target goes positive when the lander is to the right, and I'm checking that against the direction the main engine pushes.

Still writing the controller code...

Still writing the controller code...

Still writing the controller code...

Still writing the controller logic...

Still working out the hover term's even, |x|-like approximation from shifted tanh units, and how to keep the first layer close to linear.

Now I'm checking how a shifted pair of tanh units can give an even, |x|-like shape, and I'm testing a specific scale and offset to see where the transition happens.

Still working out the scale factor for the even |x| approximation, checking how a slightly different offset changes the shape near the pad's edge.

Still working out the shifted-tanh terms for the hover target's absolute value, checking which offset and scale keep the pair close to |x| near the pad.

Still working out the leg-contact gate and the layer-2 scaling, choosing a gain K so the outer tanh stays below saturation.

Still working out the rest of the network weights: the hover term's shifted-tanh pair and a scaling gain K so the outer layer stays unsaturated, then deciding how to fold the constant offsets into the biases.

Now I'm deciding whether the main engine should also be cut on leg contact, or only the side engines, since a fast descent could still need it.

Checking whether the main engine should stay on after contact: if the landed height is near zero, the hover term from the |x| approximation comes out around 0.02 to 0.04 at the pad's edge, which stays under the 0.05 threshold. So I'm leaning toward keeping the main engine logic active on contact and suppressing only the side engines.

I'm checking whether the leg-contact gate should cut the side engines only, since the lander's landed height should keep the hover term small enough that the main engine stays quiet. I'm also considering whether the heuristic still holds once the legs are down, and whether the initial height gives a safe hover term.

Now I'm checking the angle and height terms against the tanh approximations, confirming that the scaled versions stay close to the clipped heuristic for small inputs.

Still writing the network weights...

Still writing the weights for the remaining rows of the first layer...

Still writing the weights for the second layer's first-unit and second-unit connections.

Still writing the network weights...

Still writing the network weights...

Still working out the network weights, checking that the hover term's |x| approximation stays under the firing threshold near the pad.

Now I'm writing out the first-layer weights row by row, starting with the x and y rows, so the hidden units pick up the right inputs.

Writing the first-layer weights for the input rows now...

Still writing the first-layer weight rows...

Still writing the first-layer weights...

