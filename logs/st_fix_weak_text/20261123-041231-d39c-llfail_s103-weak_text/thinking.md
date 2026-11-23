I'm going to set the weights by hand to replicate a known heuristic landing controller, since I can't run code to tune them.

I'm working through the thrust numbers now: the lander's mass comes out to roughly 4.8 kg from its polygon area, and I'm checking whether a main-engine impulse per step would beat gravity's per-step pull.

Now I'm checking the thrust numbers against gravity: at the weaker engine setting, firing gives about 14.4 m/s² of upward acceleration versus gravity's 10, so the lander still climbs when the engine fires. I'm also noting that the lander should still be able to hover at roughly 70% engine duty, and that the heuristic usually scores around 200 or more, so hover gains might need a small adjustment. Looking at the current network, it overfires the main engine and hovers indefinitely near y≈0.7–1.1, drifting right to x≈0.6 without ever descending to land.

I'm noting that the weaker engine would make it fall rather than hover, so the hovering must come from the policy compensating on its own. The diagnosis is that it holds steady around y≈0.75–1.1, never commits to descending, and drifts off the pad toward x≈0.3–0.6 without correcting sideways. Next I'm planning to build the heuristic into an 8→64→64→4 tanh MLP with greedy argmax, starting from the linear angle and hover terms.

Now I'm mapping the heuristic's two quantities onto the output logits: the hover term H goes to the main-engine action, the angle term A goes to the right and left side engines with opposite signs, and a constant 0.05 sets the do-nothing baseline. Taking the argmax over those gives the heuristic's decision rule exactly, ties aside. Next I'm figuring out how to make those logits linear in the features through the hidden tanh layer.

Now I'm trying to get an absolute value out of the tanh layers, since abs(s[0]) isn't linear and I'm looking for a way to approximate it.

I'm trying to build an even function out of tanh units, since abs(x) isn't linear. Two tanh units offset by ±d give a bump near zero, but that isn't |x| itself, so I'm looking for another combination that gets closer.

I'm checking whether two tanh units with opposite-signed inputs can give an even, increasing function of x, which would be a usable stand-in for abs(x). With a modest offset c and a scale k, the sum rises with |x| and levels off, so it looks workable on a small range.

I'm weighing whether to approximate the absolute value in the hover target with a quadratic from two tanh units, since a sign-symmetric combination could work. Then I'm thinking that the abs could instead go into the first layer, letting the second layer carry it linearly.

I'm weighing how to gate the leg-contact switch, since a binary condition multiplying a linear term isn't directly expressible in a tanh layer. Saturating units might approximate it, but I'm still looking for a clean way to do that.

I'm thinking about whether to handle the leg-contact case by adding a large bias to the do-nothing logit whenever a leg touches, so the lander stops firing after landing. Since the heuristic only fires the main engine at touchdown when the descent speed is still above a small threshold, I'm checking whether a simple shutdown after contact is acceptable.

Now I'm checking whether a leg-contact shutdown is safe: the heuristic sets the angle target to zero and only fires the main engine at touchdown if the descent is still fast, so doing nothing after contact is close to what it would do anyway. The worry is that a tilted lander touching one leg first might bounce if the engine stays off, though it should settle on its own.

I'm checking whether the heuristic still holds if the main engine is weaker, and whether doing nothing after a leg touches the ground is safe for the landing itself.

I'm weighing the main-engine duty cycle: with the weaker engine the lander needs roughly 70% firing just to hold altitude, and the side engines would cut into that whenever attitude correction takes priority. Raising the hover gain relative to the angle term should keep the main engine firing enough to avoid sinking.

I'm thinking about doubling the hover gains so the main engine gets priority over the side engines, which would keep the lander from sinking during attitude corrections. That would slow the target descent a little, and the side engines still add torque on top of that.

I'm checking the impulse from the initial random force, which works out to about 4 m/s of downward speed, and converting the starting velocities into observation units. The heuristic should still handle that, though with the weaker engine the recovery from a fast initial descent is more demanding.

I'm checking the heuristic's angle convention: a lander to the right needs a positive angle target, and the side engine firing direction follows from that sign. I'm planning to clip the angle target to ±0.4, which I'll handle with tanh saturation in the linear layers.

Now I'm turning to the angle target, which I'll approximate with a tanh unit on 0.5x + vx scaled so it saturates near ±0.4, giving a smooth clip. The hover target is 0.55|x|, so I'll need an even-function approximation for the absolute value in the first layer, with the second layer combining everything linearly. I also need to choose scales for the passthrough units so each input stays in the small linear range of tanh.

I'm settling on the precision for the layer-one passthrough units: a scale of 0.1 keeps the tanh nearly linear, with relative error under 0.3%, which is enough for the hover-versus-attitude comparison. The outputs stay small, so the second layer can scale them up.

I'm settling the layer-one units: one saturating tanh for the clipped angle target, and a small-scale linear unit for the angle and angular-velocity terms, so the main signal stays inside tanh's near-linear range.

Building the layer-two units now, scaling the combined angle term by 0.1 so it stays in tanh's near-linear range.

Now I'm writing the leg-contact indicator into the second layer, then setting the logits from the bias and that indicator.

I'm checking the leg-contact case now: on touchdown the heuristic still fires the main engine if the descent is faster than about 0.1, so a blanket shutdown might not match it. I'm considering a softer gate that suppresses side-engine output on contact and only partly suppresses the main engine instead.

I'm checking the leg-contact case against the heuristic's touchdown rule: on the ground the hover target sits near 0.11 for a lander at the pad's edge, so the doubled hover term would bias the main engine's on/off threshold. I'm wondering whether that offset is acceptable or whether the contact boost needs to be sized to cancel it.

I'm weighing whether to make the contact boost strong enough to shut the engines off on touchdown, or to use a smaller bias that still lets a fast descent fire the main engine. I'm leaning toward the smaller bias, since a hard landing would be the case where firing actually matters.

I'm checking the landing threshold: main fires when the height-plus-descent term exceeds about 0.05, so near the pad the descent should settle gently, around 0.375 m/s. I'm also checking that the per-step thrust impulse beats gravity's pull, so the bang-bang control can still arrest the fall. Next I need to work out where the leg-touch height actually sits relative to the helipad.

Now I'm looking at where the leg touches: the leg's tip sits lower than its center because of the leg angle, so contact should happen around y ≈ 0.

I'm weighing a small bonus on the main engine during leg contact, so that a side-engine spike on impact doesn't fire sideways while a fast fall still triggers the main engine.

I'm checking the leg-contact case once more: the hover target scales with |x|, so near the pad the lander settles toward center while lowering, and a blanket shutdown on touchdown is probably fine since the risk is falling off the pad, which ends the episode either way.

I'm checking how the absolute-value approximation behaves for small inputs, using a tanh-based form and testing it at a few points near zero.

I'm testing a tanh-based approximation of |x| by picking a scale so that the curve tracks the linear 0.55|x| target over the range of x I care about.

I'm testing the tanh form for |x| near zero, and it underestimates the 0.55|x| target there, so the hover target would come out too low close to center.

I'm checking how the absolute-value approximation behaves at the center: with the tanh form, the curve sits a bit low near zero, so the hover target would come out slightly under 0.55|x| close to the pad's center. I'm considering whether a different offset constant would tighten that, though the mismatch is small enough that I'll likely accept it.

I'm settling the absolute-value approximation with tanh terms at a scale of about 4, then fitting an output scale so it matches 0.55|x| near x = 0.4. Checking it at x = 0.2 is the next step.

Checking the absolute-value approximation against the hover target, I see the scale of 0.23 gives roughly 0.09 at x=0.2 and 0.25 at x=0.4, which is close enough to 0.55|x| for the tuning. Now I'm reconsidering how the hover term enters the height estimate, since the half-weighted form doesn't match what I wrote earlier.

I'm checking whether doubling the hover term hurts attitude control: when falling fast, the main engine would fire continuously and ignore tilt, but once the descent slows, the angle corrections would kick in again, so I think it's acceptable.

I'm weighing whether doubling the hover term is too strong: with the main engine firing as long as the lander is falling, attitude corrections only resume once the height term drops below the angle term, so the error in vertical speed could grow before the side engines take over.

I'm settling the hover term at double weight: the main engine then fires whenever the lander falls faster than about half the attitude error, which keeps the vertical-speed error from growing far before the side engines take over. I'm also noting that near touchdown the threshold puts the descent rate at roughly 4 m/s at a height of about 3 m, which is a fast fall the main engine should still catch.

Now I'm checking the descent profile: the target velocity drops in proportion to height, which would need about 1.27 m/s² of deceleration per meter of height, more than the main engine can supply from the top of the pad.

I'm working out the descent profile now: the lander would meet the target velocity curve around 6.6 m up at about 7.4 m/s, then can't decelerate fast enough to follow it, so the main engine fires continuously and the stopping distance comes out to roughly 6.2 m, which is borderline.

Checking the starting case now: with a downward speed of 4 m/s at the top, the lander meets the target velocity line around 7 m up at about 7.9 m/s, which leaves a stopping distance near 7 m, so the original heuristic might crash.

I'm considering a lower gain on the target descent rate, since a linear law would need to be gentle enough that the lander can stop from its speed at each height. A tanh-shaped profile might give a speed that tracks the stopping limit better, though I'm still working out the shape.

I'm settling on a target descent speed that saturates at about 3.5 m/s, with a slope of 1 near the ground, since that shape should keep the required deceleration within what the main engine can supply. I'm checking that the deceleration stays around 1.35 m/s² at most, which is comfortably below the roughly 4.4 m/s² available, though a fast initial descent would still exceed the target and need the main engine to brake.

Now I'm setting the horizontal correction: the target angle will be a mix of the lander's offset from center and its sideways speed, clipped to keep the tilt small. That should settle it toward the pad's center.

I'm working out the vertical target now: the hover term should equal the hover target minus the height, so I'm writing the target vertical speed in observation units as a function of height.

I'm scaling the target descent speed with a tanh curve, worked out in the observation units, and solving for a width that gives a ground slope close to the heuristic's gain of 1.

I'm making the hover term's tanh argument depend on both the height and the hover target, and that will need a second layer since the absolute-value unit is only available there.

Now I'm laying out the first layer as a set of tanh units: one for the horizontal target, and two that approximate the angle and vertical-speed terms in small linear form.

Still writing the network layers...

Still writing the hidden-layer weights...

Still writing the output layer's weights...

Now I'm checking the hover threshold: the main engine fires when the height-based term beats the attitude term, so the vertical speed settles a little faster than the target, about 0.375 m/s, and the touchdown speed works out to roughly that value.

I'm checking the horizontal side now: the initial sideways speed could reach about 4 m/s, and with the tilt clipped at 0.4 rad the main engine's sideways push would slow it within a second or two, moving it only a few meters.

Now I'm checking the angular term: the attitude command should be half the angle target minus the current angle, so I'm setting up that part of the control law.

Still working out the touchdown case: with the legs on the ground and the height near zero, I'm checking how the hover and attitude terms combine to set the main engine's logit.

Checking the bounce case: with the legs touching the ground, I'm looking at whether the main engine could fire again during a brief lift-off, since the hover term would then be small and the vertical-speed term could still tip it.

Now I'm checking the case where the lander rests with its legs in contact: the leg term should override the other logits so it does nothing and settles. I'm also considering an off-center landing, where the hover height at x = 0.2 works out to about 0.087 in observation units, which is around 0.58 m.

Now I'm checking the off-center case: the hover point drops as the lander moves toward the middle, and at around x = 0.15 the target height falls low enough that it can actually reach the ground.

Checking where the legs make contact: the resting height in observation units should sit near zero, so I'm judging whether touchdown happens right at the pad or a little above it.

So the landing condition works out to the lander only touching down when it is nearly over the pad, with the hover target near 0.55 times the horizontal offset, the same as the original heuristic. I'm still a bit worried it could drift outward near |x| ≈ 0.18, though lateral motion should be pulling it back toward center.

Checking the lateral loop's sign and gain against the weaker engine, I'm also confirming that the tilt target T = tanh((0.5x + vx)/0.4)·0.4 stays close to 0.5x + vx at small values. Next I'm verifying the angle-correction sign against the source: the heuristic fires the left orientation engine when the angle target is above 0.05.

I'm checking the sign of the torque from the left orientation engine: it pushes the right side of the lander up and to the left, which rotates it counterclockwise. That means firing it raises the angle, so a positive angle correction maps to action 1, and that matches the heuristic.

Now I'm checking the angle sign against the target: for a positive x, the thrust has to point left, which means a positive angle target, and the same holds for a positive sideways speed, so the correction slows it down.

Still working on the weight layout: I'm planning to zero out most of the first layer and the second-layer outputs that don't matter, keeping only the units I need.

Still working out how to zero the first-layer weights: if I set the unused first-layer units to zero output, their second-layer contributions disappear, so I only need to overwrite a few rows rather than hundreds of individual entries.

Still working on the weight layout: I'm overwriting the layer-1 rows I need and zeroing the bias for the unused units, then setting the layer-2 connections for my four units.

Still writing the first-layer weights...

Still writing the first-layer weights...

Still writing the second-layer weights...

Still writing the third-layer weights...

Still writing the weight matrices...

Still working out the impulse sizes, since the dispersion swings them by about half either way.

Still checking the top-of-descent case: at y around 1.4 the hover target comes out to about -0.46, so the main engine is clearly the right call there.

Checking whether the lander could clip a leg tip while tilting near the ground, since the tilt target here is small.

Raising the hover target's scale to 0.28 gives a wider safety margin near the edges. I'm recomputing the corresponding weights from the new scale and bias.

I'm settling the hover scale at 0.28, so the second-layer weights become -0.5333 and the bias becomes -0.8124. Then I'm checking that a lander drifting off-center from x = 0.2 would take about a second to drift back toward the middle.

I'm checking the terrain beyond the pad, where chunks near the edges can sit a bit above pad height after smoothing.

Now I'm checking the off-center case at the edges: the terrain near x ≈ 0.6 could reach about 0.33 in observation units, which is just under the hover target, so the margin is thin but the lander should be heading back toward center anyway. Next I'm looking at why the original controller failed, since the trace shows it hovering around y ≈ 0.75–1.1 and drifting outward instead of descending.

I'm looking at why the original controller hovered instead of landing: the action counts show it never picked the do-nothing action and fired the main engine about 58% of the time, so the side engines and gravity seemed to balance into a hover.

Still writing the first-layer weights for the vertical and lateral inputs...

Still writing the first-layer weights...

Still writing the weight matrices...

Still writing the weight matrices...

Still checking the target values against the expected results, confirming the hover target matches the weights.

