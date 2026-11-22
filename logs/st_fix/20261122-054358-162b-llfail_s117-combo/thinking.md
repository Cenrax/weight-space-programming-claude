The policy is firing the main engine too often, so it climbs slowly and drifts sideways without ever landing. A cleaner fix would be to swap the network for a hand-designed controller based on the gymnasium heuristic lander, with the hidden units set up to act almost linearly.

Still writing the controller logic...

Still working out how to turn the heuristic's angle and hover targets into network features, since abs() and the clipping aren't directly expressible with tanh units.

Still working out how to handle the absolute value in the hover target, since tanh units can't express it directly; one option is dropping that term and accepting a constant offset instead.

Still working out an even-function approximation to abs(x) from tanh units, since a single tanh layer can't produce it directly.

Still working out how to approximate abs(x) from tanh units, trying a bump built from two shifted tanh terms that is roughly flat near zero.

Still working out whether the abs term matters at all, since the quadratic-ish tanh bump only roughly matches 0.55|x| and the starting x values stay small anyway.

Dropping the hover target term seems workable, since the heuristic should still land without it. Still, with the lander far from the pad, the angle target keeps steering it back toward zero, and landing outside the pad would count as failure, so I'll keep the approximation. I'm also tying the altitude target to the bump approximation so the lander doesn't descend too early. For the clipped angle target, a single tanh unit on 1.25x + 2.5vx scaled by 0.4 should cover it.

Now I'm working on how to gate the controller when the legs are touching the ground, considering whether a large bonus on the do-nothing logit would suppress firing on contact, though falling fast after a bounce might still need the main engine.

Making the leg bonus large, around 1.0, should keep the main engine from firing on contact unless the lander is falling hard.

Now I'm considering how the leg contact bonus should work, using a saturating unit built from the leg inputs so the main engine stays quiet on the ground unless the lander is falling hard. I'm also checking that the bonus keeps the lander at rest so it can fall asleep.

Now I'm working out the angle term: the target angle minus the current angle, halved, minus the angular velocity, written as a single linear combination for the network to compute.

Now I'm laying out the lander's network units, starting with a saturating unit for the angle target and then small linear units for the angle and vertical terms.

Working out the constant offset that comes with the abs approximation: at x=0 the two tanh units give about -1.523, so the hover term picks up a fixed 0.38 that I need to account for.

Still working out the layer-two units, now an input for the angle term that is roughly linear in the angle and angular velocity.

Still working out the layer-two units, now putting the angle and height terms through a scaled tanh so they stay roughly linear.

Now I'm settling the leg-contact gate: the do-nothing logit gets a bonus that grows with the number of legs touching, so the main engine stays quiet on the ground unless the lander is falling fast.

Still weighing whether a large leg bonus would stop the main engine from firing on touchdown. If it fully blocks firing, a fast first-contact descent might go unchecked, which could mean a harder landing than the heuristic would give.

Still working out how the main engine should behave on contact: I'm checking whether the hover term already gives a sensible firing signal on the ground, since near the pad the target is close to zero and the term reduces to the downward velocity.

Still working out the leg-contact case: pushing the side-engine and other logits down by a large leg-based amount, so the main engine only fires when the hover term itself is positive.

Still working out the side-engine gate: I'm putting the leg-contact bonus through a saturating layer-two unit and weighting it negatively into the side-engine logits, so they stay suppressed on the ground.

Still working out the layer-two units: the angle term, the hover term, and a gate for leg contact, each built from the layer-one outputs so they stay close to linear.

Still working out the weights for the remaining layer-three outputs, keeping the do-nothing bias and the side-engine penalties as the only nonzero entries.

Still working out the weights so the first-layer units can be zeroed out, which means replacing the W1 columns and biases for the unused units.

Still zeroing out the first-layer weights and biases for the unused units, then the second-layer rows that feed them.

Still zeroing out the first-layer weights for the remaining units, then setting their biases.

Still writing the network weights...

Checking the heuristic's sign conventions on the angle target next.

Still checking the heuristic's sign conventions: the angle target is a weighted sum of the two position terms, clipped to ±0.4, and the angle error gets damped by angular velocity.

Still working out the bias term for the do-nothing logit and why the original network hovers.

Now I'm writing out the first-layer weights, starting with the row that feeds the main hover and angle units.

Still writing out the first-layer weight rows.

Still writing out the remaining weight rows...

Now I'm finishing the bias setup: the do-nothing and side-engine biases come out as the final entries, and the last check is the edge case at startup.

