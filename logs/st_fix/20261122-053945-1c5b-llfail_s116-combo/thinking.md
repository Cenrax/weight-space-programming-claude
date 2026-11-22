I'm working out why the lander hovers and never lands: it fires the main engine far too often, roughly 580 of 1000 steps, and ends up stuck near height 0.3. My guess is the policy is too cautious and fires whenever vertical speed dips even slightly negative. A more dependable fix seems to be writing a controller by hand, borrowing the heuristic from gymnasium's lunar_lander, and having the network's hidden units approximate its near-linear behavior.

Still working out the heuristic as a network: the angle and hover targets, with the hover term using abs(s[0]), and the branch conditions that pick among the four actions.

I'm trying to approximate the absolute value in the hover target, since tanh alone can't produce |x| directly, and weighing whether to fold it into two layer-1 units or simply drop the term and accept that the lander might drift off the pad.

I'm testing whether |x| can be built from two saturated tanh units: summing tanh(k(x-0.1)) and tanh(-k(x+0.1)) gives roughly zero far from center and a negative bump near zero, so it's an even shape but not quite the absolute value I need. I'm considering whether a bump like that is good enough for the hover target, or whether I should push the approximation further.

I'm now checking whether the absolute value could come from a sum of shifted tanh units, since a ramp-like approximation might be enough. The trace shows the lander starting near x=0 and drifting, so I'm weighing whether the hover term matters for keeping it off the ground until it's centered.

I'm sketching the layer-1 units now, keeping their pre-activations small so tanh stays close to linear across the observed state ranges.

I'm building the clipping into the angle target with a tanh unit, so that an oversized 0.5x + vx saturates near ±0.4 instead of tilting the lander too far.

I'm turning the clipped angle target into a saturating tanh unit, approximately 0.4·tanh(2.5(0.5x+vx)), so the angle term stays bounded. That gives the first-layer contribution 0.2·u_T for the angle error. I'm also planning a separate near-linear unit for the angle and angular-velocity part, using a gain of about 1 so its pre-activations stay in the range where tanh is roughly linear.

I'm writing the decision logits in layer 2: the hover term H for action 2, the angle term A for action 1, and -A for action 3, with a constant 0.05 baseline for action 0. Taking the argmax over those four should reproduce the heuristic's branch order.

I'm seeing that the four logits can be simply linear in the two quantities: a constant 0.05 for action 0, A for action 1, H for action 2, and -A for action 3. Argmax over those should match the heuristic's branch order, including the cases where H is below 0.05 or below |A|. That means the final layer only needs h2 to carry A and H linearly.

I'm now working on the contact case: when the legs touch the ground, the angle term should drop to zero and the hover term should reduce to just the vertical velocity. A plain linear layer can't gate on contact, so I'm thinking about how a nonlinear layer could switch that on.

I'm now considering the contact case: once a leg touches the ground, I could suppress the side engines and keep only the main-engine decision, since the heuristic would still fire the main engine when vertical speed is below -0.1. Doing nothing after contact is the simpler choice, but firing the main engine on a hard touchdown might soften the landing, so I'm weighing which behavior to approximate.

I'm checking what happens on contact: the pre-contact hover term is roughly 0.275|x| - 0.5y - 0.5vy, and with y near zero and |x| small it stays near 0.05, so I'd leave it unchanged. The side engines get suppressed once a leg touches, which leaves the main-engine decision to compare H against 0.05.

I'm checking whether resting on the pad with x around 0.2 would keep the hover term above the 0.05 baseline, since the |x| part alone gives about 0.055. If y sits near zero at rest, the main engine would fire indefinitely, so on contact I'd subtract something from the hover logit to keep it below baseline.

I'm making the leg-contact case work: once both legs are down, the side-engine logits get pushed far negative so they never win, and the hover logit gets a per-leg penalty so resting on the pad doesn't keep the main engine firing.

I'm turning to the leg-contact term now: each leg input feeds a tanh unit, and a second tanh layer turns that into a switch that pushes the side-engine logits far negative and lowers the hover logit once the lander is down. I'll still need to work out how to represent the |x| part of the hover term.

I'm checking whether |x| can come out of the network at all, since the hover term needs 0.275|x|. One option is a layer-1 tanh of x, which is odd, and then layer-2 units that combine shifted copies of it so the sum ends up even in x.

I'm sketching the even shape directly: two shifted tanh units, one in x−t and one in −(x+t), whose sum stays near zero far from center and dips negative around x=0. Their combination is even in x, so it can stand in for |x| as long as the bump is close enough over the range I care about.

I'm checking whether a symmetric pair of tanh units, tanh(k(x−t)) − tanh(k(x+t)), can stand in for |x|. It's even in x and bumps up to a capped value near zero, so it might approximate the 0.275|x| term on the range I care about.

I'm looking at whether a symmetric pair of tanh units can approximate the |x| part of the hover term, using small gains so the layer stays close to linear. I'm leaning toward a smooth even bump rather than an exact absolute value, since the heuristic's precise shape doesn't need to be matched.

I'm testing a symmetric pair of tanh units, tanh(4x−1) − tanh(4x+1), to see whether it bends like |x| near the center. At x=0 it sits at about −1.52, and it climbs by roughly 0.1 by x=0.1 and 0.38 by x=0.2, so the even shape is starting to show.

I'm checking the |x| approximation numerically: scaling the symmetric tanh pair by 0.1 tracks the target 0.275|x| reasonably well out to about x=0.5, though it undershoots near the center.

I'm turning the angle and hover terms into concrete tanh units: the angle target becomes 0.4·tanh(1.25x + 2.5vx), and the hover term's |x| part gets approximated by a symmetric pair of tanh units scaled by 0.1.

I'm setting up a smoothed linear layer for the angle term, scaling the angle and angular velocity by 0.5 so the tanh stays close to linear. Next I'll do the same for the vertical position and velocity terms.

Now I'm working through the layer-2 units, starting with whether the gain on the angle-and-velocity term needs compressing, since its range runs up to about 0.7 and tanh would squash it.

Now I'm checking whether comparing the tanh outputs keeps the same decisions as comparing |A| against H, since tanh is monotone and odd, so applying the same gain to both should preserve the ordering and the 0.05 threshold.

I'm adding a contact term to the hover unit's input in layer 2, a small negative weight on the leg-contact signal, so that resting legs pull the hover logit down without needing a separate adjustment afterward.

Checking the leg-contact term again: once a leg touches, I'll subtract a small amount from the hover logit so that resting on the pad doesn't keep the main engine firing. Then I'll suppress the side-engine logits with a strong negative term so they never win after contact.

I'm checking whether the heuristic reliably comes to rest on the pad, since it should end with the lander asleep well before the step limit.

Next I'm checking that the heuristic actually lands on the pad and settles, since the hover target only pulls toward center as the lander drifts. My |x| approximation is weaker near the middle, so I'm verifying the leg-contact penalty is still enough to stop the main engine from firing on the pad.

Now I'm laying out the weights: the hidden units carry the hover and angle terms, and the rest of the network gets zeroed out in the output layer. The layer-2 columns still need entries for each of the 72 rows, so I'll fill those in unit by unit.

Working out how to zero out the unused layer-1 contributions into the three layer-2 units I'm using, which means a lot of individual weight entries to set. Replacing all of W2 would be too much, and zeroing the unused layer-1 units would mean editing even more lines, so I'm weighing the cheapest way to cut those connections.

I'm working out how to zero out the unused layer-1 contributions into the three layer-2 units I'm using, which means editing a lot of individual weight entries. Rewriting all of W2 would be error-prone, so I'm weighing whether to set only the rows that matter and clear the rest one entry at a time.

Writing the first-layer weight entries for the tanh units, starting with the one that tracks horizontal position and velocity.

Still writing the layer-1 weights for the remaining units...

Still writing the layer-2 weights...

Still writing the layer-2 weights for the hover and side-engine logits...

Still working out the layer-2 weights, checking that each tanh unit's gain keeps the ordering of the hover and angle decisions.

Still writing out the weights for the layer-1 and layer-2 units...

Still zeroing out the remaining weight entries...

Still zeroing out the remaining weight rows...

Zeroing out the old layer-1 units is cheaper than editing every W2 entry: replacing the full W1 rows and the b1 vector would set every unused unit's output to tanh(0)=0, so the layer-2 weights for those rows no longer matter.

Still writing out the weight matrices for the first layer...

Still writing the layer-2 weights for the tanh units...

Still checking the start-state numbers by hand, with the hover term coming out at about zero.

Checking the sign of the angle target: with a positive angle the main engine's x-impulse goes negative, which slows the positive horizontal velocity, so the heuristic's direction is right. I also need to confirm the hover target, which reaches zero when vy equals -y.

Now I'm laying out the first-layer weights for the eight tanh units, keeping only the columns that feed the hover and angle terms.

Still writing the zero padding and bias vectors...

Still zeroing out the weight rows, and I'll lay out the padding zeros carefully.

