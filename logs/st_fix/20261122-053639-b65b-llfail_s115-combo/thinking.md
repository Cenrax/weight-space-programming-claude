The policy never descends; y stays around 0.75 to 1.1 for a thousand steps, and the main engine fires 58% of the time, which keeps it hovering. I suspect the network fires the main engine too often, maybe through a bias or a weight on y. Since the full network is hard to analyze directly, I'm considering replacing it with a hand-designed controller based on the heuristic lander from gymnasium, using hidden units as

I'm working out how to express the heuristic's decision rule as linear logits, since the argmax needs to choose between firing the main engine on hover and the side thrusters on angle. Comparing the hover term against the absolute value of the angle term is the tricky part, because |A| isn't linear, so I'm looking at whether the comparisons against A and -A can stand in for it.

I'm checking that the heuristic's decision boundary carries over exactly: with logits set to 0.05, A, H, and -A, the argmax matches the original rule in every case except ties. Next I need to get these quantities through the tanh layers, which means keeping the hidden-unit scale small enough that tanh acts linearly before clipping the angle target.

I'm considering how the leg-contact case fits in: after touchdown the heuristic zeroes the angle term and uses only a vertical-speed check for firing the main engine. Since the angle logits are linear units, a plain gate is hard to express, so I'm thinking about a separate unit that pushes the side-thruster logits strongly negative whenever the legs are in contact.

I'm checking the leg-contact case: when both legs touch, the main engine would be gated off by a large negative push on the side-thruster logits, while the hover term would stay roughly as it is since y sits near zero at the pad and hover_targ is small.

I'm still trying to get |x| out of the network, since it isn't linear and the hover target depends on it. Tanh units could give a rough approximation, but I'm not sure that would hold up.

I'm considering how to approximate |x| with the network, since it isn't linear and the hover target depends on it. One option is to use tanh units with a small-signal expansion: tanh(b+e) + tanh(b-e) is even in e, so its leading term is proportional to e squared. That gives a smooth even shape I could use in place of the absolute value, though I still need to check whether it is accurate enough.

I'm weighing whether even tanh-pair units could stand in for |x| in the hover target, since dropping it would mean the lander may drift off the pad after its sideways push.

I'm sketching the first layer: one unit that soft-clips the angle target to about ±0.4 by scaling the combined position and velocity term through tanh, and then a small-scale linear unit on top of that.

I'm working on approximating |x| with tanh units, since the hover target needs it and a plain linear unit can't produce it; I'm considering a pair of saturating units whose sum gives an even shape.

I'm trying a two-tanh construction, tanh(b+kx) + tanh(b-kx), since that sum is even in x and could stand in for |x|. Choosing a negative b should give a shape that rises with |x|, so I'm checking that next.

I'm checking the even tanh-pair shape numerically: at a few scaled offsets it gives roughly 0, 0.17, 0.93, 1.69, and 1.89, so it rises with |x| and flattens out.

I'm testing a variant with the offset at b = -1, evaluating the even tanh pair at a few scaled offsets: it gives 0 at the center, about 0.16 at 0.5, 0.56 at 1, 1.0 at 1.5, and 1.29 at 2, so it rises with |x| but stays curved rather than linear.

I'm checking how well the even tanh-pair shape tracks |x| at a larger scale factor: with k=4 it gives about 0.16, 0.56, 1.0, and 1.29 at x = 0.125, 0.25, 0.375, and 0.5. Scaling by roughly 0.38 brings it close to the true absolute values, so it underestimates small offsets but is usable for the hover target.

I'm deciding how to get the layer-2 units to act as a plain linear pass-through, and I'm considering using a small scale so the tanh stays close to linear.

I'm noting that the tanh layer can be made exact for the decision comparisons: if the A and H terms pass through the same monotonic tanh, their ordering is preserved, and the constant 0.05 can be matched with a scaled bias. The open question is how to add the leg-contact gating to the side-thruster logits without breaking that.

I'm settling on layer-1 units at a small scale, around 0.1, so they stay nearly linear, since the error for inputs up to about 0.15 is under 1%. The vertical-velocity input is the open question, since it may reach about -1 and push it out of that range.

Writing the linear combinations for A and H...

Writing the heuristic's hover term as tanh units with a small scale factor, then summing everything into the side-thruster and main-engine logits...

Still writing the heuristic logic...

Checking the heuristic's sign convention and how the leg-contact gating would hook into the side-thruster and main-engine logits.

Next I'm working out how to gate the main and side engines when the legs touch: a contact unit would push those logits strongly negative, and the hover term would come from y and vy.

I'm checking the hover term at the pad: once the legs touch, y sits near zero, so the hover piece reduces to a small vertical-speed damping. I'm testing the even tanh-pair approximation at x=0.15 to see how close it gets to the true absolute value.

I'm checking the |x|=0.3 case: the even tanh-pair term gives about 0.078 there, which clears the 0.05 threshold, so the main engine could fire while the lander sits on the pad. That would need a contact gate on the hover logit as well, because the heuristic overrides that term on contact. The difference I'd have to cancel is 0.275|x| - 0.5y.

I'm checking whether the leg-contact gate is needed: for small |x| the |x| term stays around 0.04, under the 0.05 threshold, but a slightly negative y could push it over, so I'm considering a contact term to subtract on the hover logit.

Checking whether the legs actually rest below the pad's zero height, since that decides whether the -0.5y term pushes the contact logit up or down.

I'm checking whether the resting lander's y stays near zero, so the -0.5y term barely matters once the legs touch. I'm also adding a small negative offset on the hover logit during contact, so the |x| term can't trigger a main-engine burn while it sits on the pad.

Checking the gating's effect on the threshold comparisons: the tanh mapping keeps the order of the decision terms, so subtracting about 0.04 on the hover logit during contact only shifts when the main engine fires.

Next I'm zeroing out the network's other weights so only the three layer-2 units I'm using carry signal. That means clearing the incoming W2 entries for each of those columns across all 72 rows, and zeroing the unused layer-1 units' biases.

I'm going to zero out the unused layer-1 units by clearing their weights and biases, so only the few units I need pass any signal forward. Then I'll set the layer-2 outgoing weights only for my chosen units and leave the rest at zero.

Still writing the layer-1 unit definitions...

Setting the unused layer-1 units to zero, so only the few I need pass signal forward, and limiting the layer-2 outgoing weights to my chosen units. Still working out the exact scale factors for the hover and gating terms.

Still working out the second layer: the angle-target term goes through its own unit, and I'm setting up the hover term as a tanh of a weighted sum of the first-layer outputs.

Still writing the output-layer weights...

Settling the contact offset for the hover logit: I'm leaning toward -0.03 rather than -0.04, which moves the main-engine firing threshold during contact to a hover value of about 0.08. I still need to check how the |x| term behaves at |x|=0.2 with y near zero.

Zeroing every other weight by rewriting the full W1, b1, W2 rows and b2, so the unused units output zero. The remaining W2 rows only matter for units that are already silent, so I can leave them, and the output layer only needs entries for the three units I'm keeping.

Checking whether the heuristic lands reliably within |x| ≤ 0.2 and comes to rest before the 1000-step limit, since Box2D bodies sleep once they settle; the side engines stay gated on leg contact, so that part holds.

I'm tracing why the original policy gets stuck hovering: the main engine fires about 58% of steps, holding the lander around y≈0.75–1.1 with vertical speed near zero. The weights explain it, with a large bias favoring the main engine and strong vertical-speed weights that regulate vy toward zero while altitude barely influences the output, so it never commits to descending.

Setting up the first-layer units now: each one gets a single input or a small combination, such as the x-position, the vertical velocity, or the summed leg contacts.

Filling in the remaining weight matrices now: the second-layer outgoing weights for the three units I'm keeping, the biases, and the output-layer rows.

Still working out the zeroed weight entries for the remaining layer-1 and layer-2 rows.

Still writing the weight matrices...

Still filling in the weight matrices: zeroing the remaining entries, setting the output-layer rows for the three kept units, and settling the contact offset on the hover logit.

