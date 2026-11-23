I'm trying to figure out why the policy keeps hovering near y≈1.0 and never descends, with the main engine firing about 58% of the time. I'm wondering whether a weaker engine would need even more firing to hold altitude, and how that changes things at 13.0 power.

I'm settling on replacing the policy with a hand-written controller, a gymnasium-style heuristic that steers toward an angle target and a hover target. I'm checking whether the 10.4 thrust against gravity of 10 still leaves enough main-engine authority, and I'm starting to estimate the lander's mass from its polygon area.

I'm working out the lander's mass from its polygon area and leg boxes, landing near 4.96. Then I'm comparing the per-step velocity change from the main engine at 13 and at 10.4 against gravity, where the weaker engine still leaves a small net upward push.

I'm estimating the per-step velocity change in the observation units, and working out how quickly the heuristic would start firing as the lander descends toward the hover target.

I'm working out the descent profile under the heuristic, tracking vertical velocity against height in world units, where a target of vy ≈ -y works out to a descent that slows exponentially as the lander nears the pad.

I'm checking whether the 4.4 m/s² of net upward acceleration at full throttle can match the roughly 1.27·Y needed to track the descent line, which only works for heights under about 3.5 m. Above that, the lander would fall faster than the heuristic's target allows.

I'm weighing a sqrt-shaped descent profile, VY = -sqrt(2·d·Y) with d around 2.5 m/s², as a way to keep the required upward deceleration under the 4.4 m/s² the weaker engine can deliver.

I'm working out a descent target that scales with height, VY ≈ -0.5·Y, so the required upward deceleration stays well under the weaker engine's 4.4 m/s² and the lander still reaches the pad within the step limit. I'm also checking how the observed height behaves near the legs, since the touchdown speed depends on it.

I'm checking the descent target near the ground, where a gentle sink rate should keep the leg contact speed manageable. I'm also estimating the initial random push, roughly 4 m/s, and converting the observed velocities back to world units to see where the lander started. Next I'm turning to horizontal position, which has to get within about 0.2 of the pad.

I'm checking which way the orientation engine should fire, and I'm tracing the sign convention: a positive angle target tilts the lander counterclockwise, so the main engine pushes it back toward the pad when it drifts right.

I'm going to turn the heuristic into a tanh network, with the logits close to linear in the angle and hover errors so that argmax reproduces the firing rules.

I'm mapping the heuristic's decision rules onto the network's outputs: the main engine logit tracks the hover error, the two side-engine logits track the angle error with opposite signs, and the no-op logit sits at the 0.05 deadband. With linear logits, argmax should reproduce the firing rules exactly. To keep those logits linear, I'm planning two tanh layers with small input weights so they stay in their near-linear range.

I'm settling on how to keep the clipped angle target inside ±0.4, using a tanh soft clip on the input so that layer stays roughly linear. Then I'm planning to repurpose a few first-layer units for that and zero out the rest of the network's influence.

I'm working out how to zero out the unused weights: the W3 rows for unused layer-2 units, and the W2 entries reading from unused layer-1 units. Rather than editing every entry, I'm considering replacing whole rows of W2 for the units I'm repurposing.

I'm going to zero out every layer-1 unit by replacing all its weights and biases, so the leftover layer-2 weights stop mattering and I don't have to edit 64 entries per column.

I'm weighing whether to replace whole rows of the first-layer weights so the unused units output zero, which would let me skip editing individual entries. I'm considering zeroing the second-layer rows for the repurposed units and resetting the second-layer biases, then deciding whether the third-layer rows still need to be cleared.

I'm settling the tanh layers so the two logits come out linear in the angle and hover errors, with the unused units zeroed out to keep the rest of the network from interfering.

Writing the soft-clipped angle target and the hover error terms in code...

I'm weighing whether the |x| term in the hover target can be approximated by summing two tanh units, since a pure even function is hard to get from one layer, and I'm considering whether dropping the hover target altogether would be fine because the slow descent gives enough time for horizontal control.

I'm checking whether the hover target's |x| term can be approximated by summing two tanh units: their sum is even in x and dips with a negative quadratic curvature near zero, so it behaves like a smooth stand-in for distance from the pad.

I'm checking whether a quadratic stand-in for the hover term is good enough, since it only matches 0.55|x| roughly near the pad. I'm also wondering whether an even function can be built from layer-1 units, or whether the layer-2 nonlinearity could produce something closer to |x|.

I'm dropping the hover target for now, since a quadratic stand-in is too rough to matter. Once the legs touch down, I want the main and side engines off, so I'm considering a large bonus on the do-nothing logit when either leg reports contact.

Now I'm checking whether the legs-contact bonus on the do-nothing logit is enough to cut the engines once the lander touches down, and I'm asking what height range the observed y value covers at rest.

I'm working out the descent rule now: fire the main engine when the vertical velocity plus a fraction of the height is too negative, with a small deadband. I'm also checking the gain and threshold values I'd use for that.

I'm converting the heuristic's descent target into world units: the vertical speed target becomes roughly -1.125·α·Y - 0.75 m/s, so I'm picking α = 0.5 to get a gentler sink rate of about 0.56 per second.

I'm checking whether the initial vertical velocity, which could be roughly -4 m/s or up to +4 m/s from the random push, would let the lander fall into the descent target before it reaches the line. I'm also settling on a small final touchdown speed of about -0.75 m/s by setting the offset β to 0.1.

Checking whether the lander can still meet the descent target if it starts with a fast downward velocity near y≈1.4. The time to reach the ground at this gentler rate comes out to roughly 3.7 seconds, so I'm weighing whether α=0.5 leaves enough braking room.

I'm checking how fast the lander would meet the descent line if it starts falling freely from y≈1.4, which works out to roughly t≈0.14 seconds before the two curves cross.

I'm now checking whether a 0.3 rad tilt cap leaves enough horizontal authority, since the heuristic's 0.4 rad limit may be too generous for a weaker engine.

I'm worried the horizontal authority is too thin: at a 0.3 rad tilt with the main engine firing about 70% of the time, stopping a 4 m/s drift takes roughly 1.3 seconds and carries the lander about 2.7 m. That's a lot of ground to recover before touchdown. I'm considering either adding a hover-style term to keep it higher while it's far off the pad, or slowing the descent with a smaller α to buy more time to correct.

I'm trying smaller values of α, around 0.2 to 0.3, to see how long the descent takes, which comes out to roughly 5 to 7 seconds, still well within budget. A slower sink rate leaves more time to correct horizontal drift, though it means tracking the vertical velocity target more precisely.

I'm checking a soft |x| term for the hover target, built from two tanh units, and testing values at x = 0.1 and 0.2 to see how closely it tracks distance from the pad.

I'm checking the soft |x| term for the hover target, testing a scale of 0.2 against the 0.55|x| goal to see how closely the tanh-pair version tracks distance from the pad.

I'm settling on the soft |x| term for the hover target: scaling the tanh-pair version by 0.25 gives roughly 0.025 at x=0.1, 0.095 at x=0.2, and saturating near 0.38, which should keep the lander from sinking too low while it's still far off the pad.

Now I'm working out the angle control: the target tilt is a soft-clipped function of horizontal position and drift, and the correction is driven by how far the current angle sits from that target.

I'm checking the legs-contact rule: I'd add a bias to the do-nothing logit when either leg touches, since a bounce right after landing could still fire the main engine.

I'm checking where the hover target lands if the lander touches down at x≈0.15: the soft |x| term gives about 0.055 in observation units, so it would try to hover roughly 0.37 m above the ground. I'm wondering whether that would cause the heuristic to keep firing the main engine and stop it from settling.

I'm settling the descent parameters now: with α = 0.35 and the gain g = 0.5, the threshold works out to an effective offset β = 0.1, so the lander still sinks at about -0.1 near the ground. I'm checking whether g matters relative to the angle correction, since the main engine only fires when the descent term outweighs it.

I'm noticing the hover term only works if its gain is large enough, since with α=0.35 the steady-state altitude would sit too low, so I'm considering scaling the hover target separately from the descent slope.

I'm weighing how to scale the hover term so it actually shifts the descent target: a raw offset near 0.4 at x≈0.2 would add roughly a 0.15 upward shift, and a larger one at x≈0.3 would raise the steady altitude further.

I'm checking how the hover term's slope near the pad works out: at x≈0.15 the lander would still sink very slowly, about 0.09 m/s, which keeps the landing correct but drags the final descent out.

I'm settling on a soft-abs hover term with a coefficient around 0.35 on the raw difference, and checking whether k=4 and b=1 behave well near the pad boundary. At x≈0.2 that gives a shift of about 0.13, which would hold the lander slightly above the ground until it drifts inward.

I'm checking whether the hover term at x≈0.27 stays sensible, and then I'm worried the horizontal correction could oscillate since the heuristic's gains are tuned for a stronger engine. With the angle target built from position and drift, the PD-style correction should still be stable, but a tilt cap of 0.4 rad would cut vertical thrust enough to matter.

I'm working out the angle command as a function of the tilt target and the current angle and angular rate. I'm also setting the hover-shift term to a coefficient of 0.35 on the raw soft-abs difference, so the descent target comes out to roughly 0.175 times that difference minus the altitude and vertical velocity terms.

I'm checking the descent time with α = 0.35, working out how long the lander takes to sink from about y ≈ 1.4 down to the threshold offset, using the decay rate α/0.889.

I'm working through the descent numbers: with α = 0.35, the vertical deceleration needed stays well under what the main engine can supply, so there's comfortable margin. I'm also checking the case where the lander starts below the descent line, which should just mean the engine fires right away. Next I'm thinking about what happens at contact, and I'm considering adding a small bias to the main-engine logit when either leg touches down.

I'm adding a leg-contact bonus of 0.3 per leg to the do-nothing logit, so that once the lander is down, side-engine firing from a small x-driven angle term gets suppressed.

Next I'm setting up the first layer of the network, starting with a unit that applies a tanh to a combined horizontal position and velocity term, and I'm about to define the remaining units.

I'm laying out the first-layer units: one unit is a tanh of the small linear combination of angle, angular rate, and descent terms scaled down by 0.1, another applies tanh to the horizontal offset with the pad-edge shifts at ±4x, and the last one handles the descent position and velocity the same way.

Still writing layer-2 weights...

Still writing the hover term weights...

Still writing the logit weights for the legs and the bias term...

Writing layer-2 weights...

Still writing layer-1 weights...

Still writing layer-1 weights...

Still writing layer-2 weights...

Still writing the output weights and checking how the side-engine signs line up with the heuristic.

I'm checking whether the angle controller still settles x to zero at higher altitudes, and how far the hover cap stays from the ground.

I'm checking the time constant on the horizontal return, roughly 4 seconds, and estimating that the lander would take about 5 seconds to come back and descend from x=0.5. Then I'm looking at the angle deadband, where the correction only kicks in once the tanh term passes 0.05.

I'm checking whether the angle deadband stalls the lander at around x≈0.2, since the correction only kicks in past the 0.05 threshold and a small offset there sits just under it. Hovering near the ground might persist there unless the main engine's small disturbances break the tie.

I'm worried that a timeout could happen, so I'm considering making the side-engine threshold lower than the main-engine one, or doubling the horizontal position gain in the angle target. Doubling the gain would tighten the horizontal return to about 2 seconds, but it might introduce oscillations, so I'm weighing that against simply scaling the side logit by 2.

I'm weighing scaling the side-engine logits by 1.5 so the side engines kick in at a smaller angle error, and I'm thinking about whether to also bump the horizontal position gain a bit to keep the lander from stalling around x≈0.2.

I'm thinking about the side-engine deadband: the angle correction only kicks in past 0.05, so at x≈0.2 it could stall, and scaling the side logits by 1.5 would lower that threshold.

I'm checking that the hover profile actually reaches the ground: at x=0 the shift is zero, so the descent target near y=0 is still negative and the lander keeps sinking until the legs make contact.

I'm checking the leg-contact bonus and the side-engine scaling, and confirming that the main engine won't fire once the lander is down. I'm also thinking about whether the logits stay in a sensible range once I scale them by 1.5.

Now I'm checking the sign of the first-layer inputs and confirming the arithmetic for the hover term.

I'm checking the logit scaling: the main engine only fires when the hover term beats 1.5 times the angle term and clears the 0.05 threshold. I'm also going back over the starting phase, where a lander moving upward with no main firing should just rise and then fall.

I'm wondering why the policy keeps hovering instead of committing to landing. My guess is that it fires the main engine whenever vertical speed is slightly negative, and the bias on the main-engine output favors firing, so the descent never really happens.

I'm going over why the policy keeps hovering around y≈1.0 with the main engine firing about 58% of the time. My working guess is that its main-engine output is biased toward firing whenever vertical speed is slightly negative, so it holds altitude instead of descending, and the trace shows y stuck between about 1.02 and 1.18 with no leg contact.

Still writing the first-layer weights, setting the row for horizontal position and the row for vertical velocity.

Still writing the weights for layer 2 and the output layer.

Now I'm filling in the first-layer weight matrix, starting with the row for horizontal position.

Still writing the first-layer weight matrix, filling in the row for horizontal position and the first ten entries of the next row.

Still writing the first-layer weight matrix, filling in the remaining rows and the bias vector.

Still writing the remaining weight rows and the zero padding.

Checking the side-engine sign at t=0: the angle term is small and the hover term sits around zero, so the left engine should fire first and tilt the lander. Once the angle target is reached the main engine takes over.

