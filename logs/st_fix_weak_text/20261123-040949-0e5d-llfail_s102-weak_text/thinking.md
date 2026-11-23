I'm going to skip training and hand-code a controller that copies the heuristic in lunar_lander.py into the network weights. Looking at the trace, the lander hovers and climbs at about x≈0.7 without landing, with the main engine firing 58% of the time, and I'm wondering whether the policy was trained with a weaker engine and that's why it overshoots.

Still climbing, which suggests the policy isn't descending and leans toward the main engine. I'll swap the network for a hand-built heuristic controller.

Writing the heuristic controller code...

Next I'm checking how the controller's logits can be set up linearly, so each action's score lines up with the heuristic's comparisons.

I'm working out how to get the tanh layers to pass the linear terms through without much distortion, keeping the inputs scaled so the activations stay roughly linear. I also want to check whether the main engine's power is strong enough to hover against gravity, since the weaker setting might not be.

I'm working out the lander's mass from its polygon: about 0.96 m² of hull area at density 5 gives roughly 4.8, and the two legs add a little more.

Now I'm working out how much thrust it takes to hover. Each firing adds about 0.29 per step against gravity's 0.2, so the main engine has to fire roughly 69% of the time to stay level, versus about 56% at full power. The 58% firing rate in the trace sits close to that threshold, which is why the lander barely climbs.

Checking whether the main engine's thrust is enough to hold the lander level, since the firing rate implies a net upward push of about 0.345 per step against gravity's 0.2.

I'm checking whether the weaker main engine still gives enough upward push to hold the lander, since the heuristic is a feedback controller that should handle the reduced thrust. Its vertical target eases toward a gentle descent as the lander nears the ground, so the slower engine should still let it settle.

I'm checking whether the controller's boundary actually needs more braking than the weaker main engine can give. Converting the heuristic's hover target into real units, it works out to a descent boundary that decays at about 1.1 per second near the ground, so I'm looking at what deceleration that demands.

Working the intersection of the free-fall curve with the controller's descent line, with the boundary's slope and the starting height setting where they meet.

The weaker engine looks like it can't keep up with the controller's descent boundary: around y≈6.3 the free-fall curve meets the boundary at roughly 7.8 m/s downward, and holding the line would need about 8.8 m/s² of deceleration, more than the roughly 7.2 m/s² net upward push the 58% firing rate suggests.

I'm considering a gentler descent gain so the lander has more vertical margin, though the current boundary should already let it stop before the ground.

I'm weighing whether to soften the descent slope a bit, maybe trading the vertical gain for more margin, though the current boundary still looks workable since the lander should settle before touching down. I'm also noting that once the legs make contact the controller mostly goes quiet, so the lander should come to rest instead of jittering.

I'm making the side-engine logic leg-aware so that once the legs touch down, a small angle offset can't keep the engines firing and the lander can settle.

I'm gating the main engine on leg contact too, so that once the lander is resting on its legs, a small offset in the target height can't make it fire again.

Adding gating terms so that once the legs touch down, the side and main engines stay quiet and the lander can come to rest.

Working out how to zero out the unused units in the network, since the cleanest route is to clear their input columns and output weights rather than editing every entry of the second layer.

Working out how to zero out the unused units in the network, since the cleanest route is to clear their input columns and output weights rather than editing every entry of the second layer.

I'm setting the network up so most of its units are zeroed out, using the first-layer weights and biases to silence the unused ones and leaving the second layer to carry the linear terms. Then I'll define the actual logits: a constant term for the no-op action, a side-engine term, and a main-engine term, with the leg-contact gating subtracted from the side and main logits.

I'm turning the angle target into a soft clip using tanh, so the angle term becomes a single unit built from 1.25x + 2.5vx.

I'm mapping the angle and angular-velocity terms onto a squashed unit, with a scale chosen so the response stays close to linear in the working range. The next step is to fold that unit and the vertical term into one layer-two activation, then rescale its output to recover the logit values.

Still working out the legs gating: I'm putting a leg-contact term into the second layer so that a single leg touching cuts the side and main logits by roughly 0.86 while the other contributions stay in range.

Working out how to get the absolute-value term in the hover height without spending a whole unit on it: I'm considering a pair of tanh units on the horizontal position, one with each sign, though their sum cancels out, so that alone won't give me |x|.

I'm trying to get an absolute-value term for the |x| hover target without spending much capacity on it. A sum of tanh units with opposite signs cancels out, so that won't work, and an even-symmetric approximation would only saturate rather than track |x| cleanly. I'm wondering whether I can just drop the |x| hover term, since it only makes the lander hold altitude while drifting sideways.

Checking whether an even-symmetric tanh combination can approximate |x| for the hover-altitude term. Testing a width of 3 around a bias of 1, the shape tracks |x| at small offsets with only a modest overshoot.

I'm testing whether an even-symmetric tanh pair can approximate |x| over the working range. With a=3 and offset b=1 the curve overshoots badly past x≈0.4, so I'm trying a gentler width and bias to see if the shape tracks |x| more closely.

I'm checking whether a pair of tanh units with an offset can approximate |x| over the working range, and with a=2 and b=1 the curve tracks |x| reasonably well, though it grows a bit superlinearly past x≈0.4.

I'm approximating the absolute value |x| with a pair of shifted tanh units, since a plain sum of opposite-sign tanh terms cancels out. Then I'll fold that into the hover-height term together with the vertical position and velocity.

I'm checking whether comparing the two tanh-squashed logits keeps the same ordering as the raw heuristic values, since both pass through the same monotonic squash at unit scale.

I'm checking whether gating the hover term on leg contact would keep the lander from firing again once it's resting, since the heuristic drops the altitude term to just the vertical velocity when the legs touch.

I'm checking how the main engine would behave once the lander is resting on its legs. With the leg-contact gate added to the hover unit, the residual term should stay below the firing threshold.

Checking the leg-contact gating on the side engines, and whether the main-engine term still stays under the firing threshold once the lander is resting.

Checking the leg-contact gate on the side engines: with one leg down the side logits drop well below the firing threshold, and with two legs they drop even further, so the lander shouldn't sideways-fire once it's touching down.

Now I'm checking whether the main engine's vertical thrust actually holds the lander steady, since the side engines barely contribute any lift when the lander is upright.

I'm comparing the main-engine impulse against gravity to see whether the 58% duty cycle in the trace makes sense. By my estimate the hover duty should be closer to 71%, so the numbers don't line up yet.

Checking whether the main-engine impulse really matches the 58% duty cycle in the trace, since my mass and impulse numbers point to roughly 71% to hover. The gap could come from the effective mass or from how the impulse is applied, so I'm going back over that estimate.

Now I'm working through the lander's descent with the weaker engine, where the net upward acceleration is about 7.5 m/s² rather than the standard ~12. I'm stepping through how the controller would track its velocity target as the height drops from about 6.3 m.

Checking where the lander would catch the descent line: at about y≈4.1 m the velocity matches the target, and from there the needed deceleration stays under the weaker engine's limit, so the touchdown speed should be fine.

I'm re-checking the worst-case descent with a faster start, and the lander still catches the target line around y≈6.6 m, well above where the weaker engine runs out of stopping distance. I'm also looking at how the tanh term on the vertical arguments behaves near the current height.

Checking the start-of-episode values: the tanh on the hover term at y=1.4, vy=-0.5 gives about -0.42 against a linear -0.45, which barely matters near the decision threshold. The angle and angular-velocity term uses a coefficient of 2, also close to linear around 0.05. Next I'm setting up the horizontal tanh term.

I'm checking the sign conventions for the side-engine terms, which come from the tanh of the horizontal position and velocity scaled by 0.4, so their contribution to the main-engine logit is 0.2 times that tanh. I'm confirming the official heuristic's action mapping: firing the left orientation engine when the angle target is above +0.05, the right one when below -0.05, and the main engine when the hover target beats the angle target and exceeds 0.05.

I'm restating the heuristic's targets: the angle target is half the horizontal position plus the horizontal velocity, clipped to ±0.4, while the hover target is 0.55 times the absolute horizontal position. The angle and hover corrections are each driven by a proportional term on position and a damping term on velocity, and while resting on the legs the angle correction drops to zero.

I'm keeping the heuristic's original gains rather than tuning them for the weaker engine, since it's already been tested. The one thing I'm still weighing is horizontal drift and whether the tilt-based correction is slow enough under the weaker engine.

Now I'm fixing the bias on the zero-output unit to tanh(0.05) ≈ 0.050, so the threshold check becomes a plain comparison against 0.05. Next I'm setting the first-layer weights for the two units that track the hover and angle signals.

Writing the layer-2 weights now...

Writing the hover and leg-gating weights for the output layer now...

Checking the touchdown case: with one leg down and a slight downward speed, the gated hover term falls below the threshold, so I'd rather shrink the gate to about -0.1 and see whether the lander still fires once it's settling.

Writing the output-layer weights for the third layer now...

Filling in the weight matrices now: first-layer rows for the hover and angle signals, then the bias and output-layer weights.

Still writing the weight matrices...

Still working through the side-engine sanity check: I'm plugging in the starting state and seeing that the left-tilt term comes out positive, so I'm sorting out which way the thrust points.

Still filling in the zero rows of the weight matrices.

Still filling in the first-layer rows with the weight values.

Still writing the weight matrices...

Still pinning down why the hover duty sits near 58% here, and I'm tying that to the vertical-speed weights in the first layer.

Now I'm checking the trace's last stretch: the lander's altitude creeps up from about 1.16 to 1.67 with vertical speed near zero, so it never descends and runs out the clock.

