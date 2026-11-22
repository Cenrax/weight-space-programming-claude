The policy is firing the main engine about 727 out of 1000 steps, so it keeps rising and drifting rather than descending. With the weaker engine, thrust at 10.4 isn't enough against gravity, and I'm wondering whether the policy learned to hover or whether the main engine bias is simply too high. I'm also considering building my own controller inside the existing network, reusing some of its hidden units.

Now I'm working out how to implement the gymnasium-style heuristic controller inside the MLP, so that argmax reproduces its action choice.

I'm checking the logic now: the controller picks the hover action when its value beats the absolute angle term and clears the 0.05 threshold, otherwise it goes with the sign of the angle term, and I want to confirm the logits reproduce that exactly.

Still working out how to make the MLP's logits match the heuristic's choice: the hover, angle, and zero options all reduce to comparisons of two linear terms against a threshold. The tricky parts are the absolute value on the hover target, the clipping of the angle target, and the leg-contact override, since those aren't linear in the inputs.

I'm working out how to make the clipped angle target and the absolute value on the hover target come out of tanh units, since those are the parts a plain linear layer can't produce. Clipping looks workable with a tanh saturation on the angle target, while |x| is harder to get directly.

I'm thinking about approximating |x| with a sum of shifted tanh units, since a single tanh can't produce the absolute value the hover target needs.

I'm still trying to get |x| out of tanh units, and the problem is that a sum of tanh steps only gives a staircase rather than a smooth ramp. I'm checking whether a staircase of shifted tanh units can stand in for the absolute value well enough.

I'm checking whether a sum of tanh units can produce an even, bump-shaped function that grows with |x|, using a symmetric pair of shifted tanh terms. Then I'll pick the gain and offset so it fits 0.55|x| over the range of horizontal positions I care about.

I'm settling on how to get |x| out of tanh units: a symmetric pair of shifted tanh terms gives an even, bump-like function that grows roughly quadratically near zero, so it only approximates the absolute value, and I'm considering whether that's good enough for the hover target.

Checking a sum of shifted tanh units as an approximation to the hover target, I'm testing values of the gain and offset at a few horizontal positions to see how closely the bump tracks 0.55|x|.

Now I'm checking the tanh approximation of |x| at a few more horizontal positions, comparing the bump values against the 0.55|x| target.

I'm checking the tanh approximation numbers at x = 0.5 and x = 0.2, and the scaling factor comes out around 0.276 against the 0.55|x| target, which fits reasonably well. I'm going to keep the gains as they are rather than tuning them further. Next I'm turning to the legs-contact override for the angle target.

I'm handling the legs-contact case now: the heuristic zeroes the angle term and uses a hover term of -0.5·vy, so the sticking point is that a contact gate isn't linear. My plan is to just bias the do-nothing logit strongly whenever a leg touches, since vertical speed is usually small at touchdown anyway.

I'm weighing whether to simply boost the do-nothing logit whenever a leg touches, or to let a strong fall still trigger the main engine. That leaning toward a large boost on action 0 makes sense, and I'm considering whether a moderate bias would keep that override from blocking a hard landing.

I'm estimating the main engine's impulse at the reduced power, about 1.39 per step, and I'm about to work out the lander's mass from the polygon's area to see how that compares.

I'm working through the lander's mass from its polygon and leg areas, which comes to about 4.96, so the main engine's per-step push of roughly 0.288 m/s against gravity's 0.2 m/s leaves a small net upward gain.

I'm checking the remaining thrust-to-weight margin and the vertical speed scaling, since the heuristic's hover target depends on both.

I'm comparing the descent-speed target against the observed velocity units, converting between the two scales to see how quickly the lander would need to slow down.

I'm estimating how fast the lander falls from its starting height, since the weaker engine only gives about 4.4 m/s² of net braking against the 8.4 m/s² the heuristic's speed target would demand at high descent rates. That suggests the original engine has headroom the weaker one lacks, at least once the lander is already moving quickly.

I'm checking how fast the lander can brake: to follow the speed target at a given height, the required deceleration grows with the current descent rate, and I'm converting that into m/s² to compare against what the weaker engine can provide.

I'm checking how the lander's speed relates to its height, and the weaker engine can only brake at about 0.52 obs units per step before it falls behind the reference line. Once the descent rate passes that point, the main engine stays on continuously and the controller loses the ability to track the target.

I'm working out the braking-versus-ground question: with the weaker engine's 0.587 obs/s² of deceleration, a meeting point around y≈0.7 should still leave room to stop above the pad. To check it more carefully, I'm converting the starting fall into meters and looking at how fast it would be moving when it reaches that height.

I'm checking the braking distance in meters: engaging the engine at about 7 m up with 7.9 m/s of downward speed needs roughly 7.1 m to stop, which is barely enough room and leaves almost no margin before the ground.

I'm checking the heuristic's limits: with the engine on only sometimes, a gain that's too low tracks the descent speed poorly. A stronger velocity term would keep the descent rate tied to the height, so I'm considering a higher gain on vertical speed.

I'm weighing a looser reference line, with the speed target set to half the height gap, so the engine engages earlier and the required braking stays within what the weaker engine can provide. That would slow the descent and let the lander approach the ground more gently, though the approach would take longer.

I'm settling the ground-contact speed: at the landing height the reference descent rate is only about 0.05 obs units, roughly 0.19 m/s, so the engine only fires once the descent rate climbs past that small threshold.

I'm checking whether the main engine can still win against the side engines during braking: if the angle demands are around 0.05 to 0.2, a heavier weight on the hover term might be needed so the descent isn't blocked.

I'm settling on giving the main engine some priority over the side engines, and I'm working through the horizontal control next: the angle target follows the x-position and horizontal speed, and I'm checking that a positive angle pushes the lander left, toward the pad. I'm treating that sign convention as already validated, and I'm setting the side-engine trigger at a small threshold on the angle error.

I'm trusting the heuristic's angle signs and checking that a positive angle target pushes the lander left, so the side-engine trigger will hold. The horizontal control relies mostly on tilting while the main engine fires, and I'm also aiming for a soft landing near the center.

I'm deciding to zero out the unused network units and rewrite the output weights so that only my new hover and angle units contribute, and I'm also keeping the hover target term since it's a cheap even-function pair.

I'm going through how to rewrite the network's weights: the second layer's columns for my new units would have to be zeroed out across all 64 input rows, which means a lot of individual edits.

Rather than rewriting every weight entry by entry, I could zero out the other first-layer units and their biases so they output nothing, which would cut down the layer-two edits I'd need.

I'm going to zero out the unused first-layer units by rewriting all eight W1 rows and the b1 vector, so their outputs are exactly zero and only my units feed the second layer. Then I'll set the biases and the few W2 entries for my units, and handle the output layer separately since the leftover second-layer units still have nonzero activations.

Rewriting the 64 output weights so they only read from the new hover and angle units, I'll need to zero the rest.

I'm setting the first-layer units: one saturating unit for the angle target from horizontal position and velocity, and one small-signal unit for the angle error terms, keeping the rest of the layer zeroed out.

I'm setting up the hidden units for the horizontal and hover terms, with one unit saturating the angle target and a small-signal unit tracking the angle and its rate.

Next I'm laying out the leg-contact units: a pair of saturating units that turn on when either leg touches down, feeding a gate that writes into the hover logit so the network can tell when the lander is on the ground.

I'm working out the layer-two angle unit next, combining the clipped horizontal target with the angle error and its rate, and choosing a scale so the argument stays small enough to be nearly linear.

I'm making the hover term's tanh argument scale with a factor of 0.5, which leaves a fair amount of saturation at the high end, so I'll accept roughly 15% compression there.

Next I'm working out the gain and the logit weights in the third layer: the angle unit gets scaled by gamma over 0.3 with opposite signs for the two side engines, and the main engine gets the hover unit scaled by the main-engine weight.

I'm settling the leg contact case: once a leg touches, I'll let the network do nothing, since landings usually happen with only a small downward speed.

I'm thinking about whether the main engine weight should be higher than 1, since the hover term is set to k_v=1 rather than 0.5, and I want the threshold against the side-engine and contact logits to work out.

I'm settling on k_v = 1 and keeping the main engine weight at 1, with the main engine threshold at H > 0.05. I'm checking that the hover target of roughly 0.55|x| is reasonable, since at moderate horizontal offsets it gives a small extra lift while the lander translates. I'm also estimating whether the steady fall speed near the ground stays slow enough with this threshold.

I'm checking how the main engine's thrust holds up against gravity over the rest of the descent, and whether the horizontal tilt can still be produced with the weaker engine. Starting from a sideways speed of about 0.58, the angle target clips at 0.4 rad, and at that tilt the main engine's horizontal pull comes to roughly 3.8 m/s² once its firing duty is averaged in.

I'm checking whether the tilt at 0.4 rad still leaves enough vertical thrust to brake, which works out to a net of about 2.9 m/s², and I'm weighing whether to clip at 0.3 instead. The difference turns out to be marginal, so I'll keep the 0.4 clip.

I'm checking whether the engine can still engage in time: the reference climbs with height, so I'm estimating where free fall would cross the threshold and whether the lander would brake before the ground.

I'm checking the braking distance: from about 8.7 m up, the lander would need roughly 3.2 m at full upright thrust, or about 4.7 m at the weaker tilted rate, so it has room before the ground. I'm also noting that the side engines only win when the horizontal term exceeds the main-engine signal.

I'm checking the angle sign against the side-engine geometry, working through how the left orientation engine's thrust components translate into horizontal and vertical offsets.

I'm checking the torque sign for the left orientation engine: its force points left, applied above and to the right of the center, which gives a counterclockwise torque.

I'm checking the sign of the main engine's tilt: with a positive angle, its thrust pushes left, so a positive angle target for a rightward offset is correct. I'm also noting that the observation scaling for angular velocity works out to 0.4 times the raw rate.

I'm looking at why the policy keeps the main engine firing even with positive vertical speed, and I'm noting that the main engine bias b3[2] = +0.135 is the largest of the output biases. The lander drifts toward x≈0.98 without correcting, which suggests the network never commits to descending and treats hovering as the goal.

Now I'm writing out the first-layer weights for the rest of the hidden units, starting with the angle-target unit that reads horizontal position and velocity.

Setting up the second-layer units now: the angle target unit is getting weights that combine the angle error with its rate, and I'm checking the scaling so its argument stays small enough to be nearly linear.

Writing the hover unit's weights now, with the main-engine term scaled so the target stays near zero when the lander is centered.

Setting the hover unit's bias and the legs unit's weight, then wiring the third layer so the angle and hover units feed the main and side engine logits.

I'm checking the leg-contact case, where the third-layer logit for legs comes out around 20, so it dominates once a leg touches. I'm also wondering whether a lander that stays near the ground while drifting sideways could keep hovering at the threshold.

I'm checking whether the hover target at x=0.3 lifts the lander to about 0.19 m above the ground, which would keep the legs from touching.

I'm checking how the horizontal convergence behaves near the pad, since the angle target is a simple proportional-plus-velocity term on x.

I'm going over the remaining edge cases: the contact logic is sound, though bouncing off the ground would just hand control back to the main controller. The open question is whether the lander can end up resting outside the pad, so I'm checking that |x| stays within 0.2 at landing.

I'm considering whether to strengthen the hover target so it pulls the lander away from the ground more firmly when it drifts sideways, since the current version only weakly protects against landing off-pad.

I'm switching the hover target to 0.4 times the shaping term, which raises the hover height near the pad so the lander only lands once |x| drops below about 0.21. That means changing the two hover-unit weights to -0.06 and adjusting the bias to match.

Still setting the weights: I'm finishing the angular-velocity coefficient for the first-layer unit that drives the angle term.

Still checking the hidden-layer weights: I'm confirming that the hover and angle units are wired so the hover term gets the right sign and scale.

Now I'm filling in the first-layer weight rows, one per state input, and setting the bias for the two units that feed the engines.

Writing out the remaining weight matrices now...

Still filling in the first-layer weight rows, one row per state input.

Still filling in the first-layer weight rows, one row per state input.

Still filling in the weight rows, writing the zero padding and the third-layer output weights.

I'm seeing that the policy fires its main engine on roughly 73% of steps and keeps vertical speed at or above zero, so it climbs from about y=1.0 to 1.6 and never descends. The main-engine output bias is the largest of the output biases, and the hidden units feeding that action carry strong weights, so altitude and vertical speed don't reduce that preference enough. That leaves it settling into a hover near zero vertical speed.

