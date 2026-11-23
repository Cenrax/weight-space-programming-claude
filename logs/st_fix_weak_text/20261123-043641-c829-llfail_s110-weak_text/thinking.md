I'm checking why the policy just hovers near y≈1.0 and never descends, firing the main engine about 58% of the time. Hovering means thrust roughly matches gravity, so the policy seems to be holding vertical velocity near zero on purpose.

I'm considering a different route: write a heuristic controller straight into the network weights, using hidden units that act as near-linear functions so the output logits can pick an action. I'm sketching out the gym heuristic's angle and hover targets that way, and I'll still need to check whether the weaker main engine's thrust can actually overcome gravity.

I'm estimating the main engine's per-step velocity change: the impulse works out to roughly 0.28 m/s per step at power 10.4 against a gravity step of about 0.2 m/s, compared with 0.35 m/s at the original 13. That means the weaker engine still overcomes gravity, so the heuristic's hover logic should hold.

I'm checking the main engine's per-step impulse against gravity, and that works out to a thrust-to-weight ratio of about 1.4 with the weaker engine, compared with 1.75 before. So braking is weaker, and the net upward acceleration when firing drops to roughly 4 m/s², down from 7.5, which means a harder landing is possible.

I'm working out the scaling from the observation units: the world-to-observation conversion for height and velocity, which gives the lander's starting height as roughly 1.4 in observation terms. I'm then checking the heuristic's hover rule, where the controller fires once the vertical speed drops below the hover target minus the current height, so at a height near 1 the target descent speed comes out around -1 in observation units.

I'm checking whether the heuristic's descent profile is even achievable with the weaker engine: requiring the speed to fall in step with height implies a deceleration near 8 m/s² at the start, which is more than the roughly 4 m/s² the main engine can give.

I'm checking the free-fall numbers against the height-velocity profile: the profile is reached around h≈6.6 m at about 7.4 m/s, but full thrust can only stop the lander in roughly 6.9 m, so it would still hit the ground.

I'm checking whether a gentler descent profile, with a target speed tied to height plus an offset, would keep the landing speed low enough for the legs to absorb.

I'm settling on a descent profile with a gentler slope, roughly 0.56 m/s per metre of height plus a small offset, so the lander can stay within the weaker engine's braking limit and still touch down softly.

I'm setting a descent target of about -0.45 times the height, minus a small offset, so the lander slows gradually. I also need to account for the random initial push, which could start the lander moving downward at around 4 m/s.

I'm adding a sanity check that the profile keeps a reasonable touchdown speed near the pad, and that the bang-bang switching stays stable close to the target curve. I'm also considering how the horizontal term, angle target from x and vx, will steer the lander toward the pad.

I'm working out the angle controller now: positive tilt pushes the thrust toward the left, so a rightward offset calls for a positive angle target, and I'm checking how the angle error and angular velocity feed into the side-engine choice.

I'm now planning how to write the heuristic into the network: zeroing out the third-layer weights except for the units I'm reusing, then adjusting the second- and first-layer weights so those units carry the controller's logic.

I'm writing the main-engine and angle features into the network's first layer, using a smooth clipped form of the angle target so large horizontal offsets don't overshoot. I'm also setting up the fire decision to trigger when the vertical speed drops below a descent profile tied to height.

I'm defining the descent switch as a scaled combination of height and vertical speed, with a small offset so the target touchdown speed stays modest. I'm still weighing whether that offset of about 0.75 m/s is too high for the legs, and comparing it with how the original heuristic sets its threshold.

I'm still settling the fire threshold, keeping the 0.1 offset as in the original heuristic. Then I'm considering the case where the lander is resting on its legs: there the heuristic stops the angle logic and damps vertical speed, but my version has no leg input, so side engines could keep firing and stop the episode from settling.

I'm weighing whether to give the no-op action a bonus when both legs touch the ground, so the side engines stop firing once the lander has landed. The bonus would scale with how many legs are in contact, and I still need to check its size against the other action logits.

I'm setting the logits so the action choice matches the heuristic: a constant baseline for no-op, the angle term for the side engines, and the hover term for the main engine. I'm also adding a bonus to no-op proportional to how many legs touch the ground.

Now I'm setting up the angle term as a tanh-squashed feature so the side-engine decision stays linear near zero, using a second hidden unit that carries the angle and angular velocity terms with a small scale factor.

I'm checking how much the tanh saturation in the second layer distorts the comparisons, and whether a small gain keeps it close to linear so the action logits still match the heuristic.

I'm settling on a tanh-squashed form for the height term too, so the hover decision scales with height and vertical speed. Since the intermediate layer runs nonlinear regardless, I'm keeping it close to linear and rescaling the output weights to match.

I'm still weighing whether the |x| term matters: with a horizontal offset the lander could drift off the pad if it only descends, so I'm considering adding an abs-style hover term, possibly via two tanh units, while the angle target keeps steering x back toward zero.

I'm considering whether to add an absolute-value term for the horizontal offset, since the lander could drift off the pad if it only descends. I'm weighing a way to approximate x² with tanh units, but the even-function trick gets messy, so I'm not settling on it yet.

I'm working out a soft absolute-value term for the horizontal offset: two tanh units, centered at a negative offset, combine to give something even in x that grows quadratically for small x and levels off for large x.

I'm checking the lateral dynamics: with the angle target set to 0.05·x + 0.2·ẋ in raw units, the average sideways acceleration works out to roughly -0.5x - 2ẋ, so the horizontal offset should damp out over the descent.

I'm working out how fast the horizontal drift dies out: with the damping terms, the sideways velocity of about 4 m/s would carry the lander roughly 2.8 m off center before it settles back.

I'm checking whether the heuristic's landing behavior holds up here: freefall for about a second lets horizontal drift build to several meters before the angle correction can act, though the hover term should keep the lander high while it is far from center.

I'm estimating the drift during the initial freefall: the profile puts the target descent near -5.5 m/s, so the lander reaches it in under a second, and lateral control starts working quickly. I'm judging that the horizontal offset stays well within the pad, so I'm leaving out an explicit x² term.

Next I'm looking at the landing phase: once the lander touches down, the side engines could still fire if the angle term goes above the threshold, so I'm weighing a no-op bonus tied to leg contact. The risk is that a large bonus would stop braking when only one leg touches while still descending fast, so I'm trying to size the per-leg bonus so that both legs in contact clearly favor no-op.

I'm working out the leg-contact bonus: a per-leg bonus of about 0.2 would give 0.25 with one leg down and 0.45 with both, so the no-op choice wins once the lander is on the ground. I'm also checking that the main engine stays off at touchdown, since the hover term there comes out near 0.05.

I'm checking the leg-contact setup now: the legs feed a dedicated tanh unit that carries their combined signal into the second layer, so the no-op bonus can act on it.

Zeroing out the other first-layer units, so they output nothing and can't leak into the chosen second-layer units, is simpler than editing every column of W2 entry by entry.

I'm zeroing out the first-layer weights and biases for the units I'm not using, so they output nothing. Then I'm replacing the second-layer rows for the chosen units and clearing the output-layer rows that would add constant contributions to the logits.

Writing the layer-1 weights for the chosen units...

Writing the layer-1 weights for the chosen units...

Writing the layer-2 weights for the side-engine and hover units...

Now I'm working out the leg-contact bonus in the output logits: a constant offset on the no-op logit, scaled by the leg-contact unit, so a single leg or both legs on the ground clearly favor doing nothing.

I'm checking the side-engine signs now: with the orientation engine firing in the left direction, the force components come out as positive horizontal and vertical terms, so the mapping from the angle decision to the chosen action looks consistent.

I'm checking the sign of the side-engine torque: firing the left orientation engine pushes the lander left at a point above center, which rotates it counterclockwise, so the angle grows and action 1 is the right choice when the angle target is positive. I'm also making sure the no-op threshold of 0.05 still holds when both the hover and angle terms are small.

Now I'm checking how quickly the lander descends and how long the lateral correction takes to settle within the episode limit.

I'm adding an absolute-value term for the horizontal offset using two tanh units, so the lander can hold altitude while it's far from center, and I'm checking whether the lateral correction settles fast enough within the episode limit.

I'm checking the even-function approximation for the horizontal offset: the two tanh units sum to a curve that rises from zero as |x| grows, and I'm testing values near 0.1 and 0.4 to see how closely it tracks the absolute value.

I'm considering whether to fold the absolute-value term for the horizontal offset into the hover signal, scaled by half. The extra complexity might be worth it if a larger target altitude buys enough time for the lateral correction, though I'm still weighing whether that's harmful when x is large.

I'm checking whether to add the even-function term for horizontal offset into the hover signal, which means two more tanh units and a bias that has to cancel exactly at x=0. The rounding risk near zero makes me want to verify the bias value before committing to it.

I'm checking whether adding the even-function term for horizontal offset hurts landing on the pad: at x=0.15 it shifts the target descent only slightly, and at x=0.2 the lander still keeps descending, so it seems fine.

I'm checking whether the terrain outside the pad could make the hover target sit too low, since the pad only covers a few chunks and the ground beyond it rises.

I'm checking whether the terrain beyond the pad could pull the hover target too low, and I'm concluding that near the pad the ground is roughly level, so the altitude target holds up.

I'm checking the sign of the angle term against the action mapping again, and the damping on angular velocity looks right. I'm also confirming the combined first-layer signal in the second layer, and the hover bias for the horizontal offset term.

Writing the weight matrices for the remaining layers...

I'm checking the remaining sign and bias details for the leg-contact path, and that a single leg touching down still keeps the main engine off.

I'm noting that the main engine only fires when the hover signal outweighs the angle correction, so during large tilt corrections the lander descends faster without it. I'm also tracing the observed trajectory, where altitude drops from about 1.4 to 0.94 over 1000 steps while vertical velocity stays near zero.

Writing the first-layer weight rows for the inputs now, with only the few nonzero entries for the chosen units, and filling the rest with zeros.

Now I'm filling in the second-layer rows for the first few hidden units with the specific coefficients for the orientation and hover terms, and leaving the rest at zero. After that I'm writing the remaining full rows and biases.

Still writing the weight rows...

Still writing the weight rows...

