The lander keeps hovering: it fires the main engine too often, climbs, and drifts to the right without ever landing. Since the engine is strong enough to lift it, the network probably learned behavior for a different setup. I'm going to swap the learned policy for a hand-written controller based on gymnasium's heuristic lander.

Next I'm writing out the heuristic's logic and checking whether hidden layers can reproduce its branching: the angle and hover targets, then the action choice.

Now I'm working out how to get the absolute value of x, since the hover target depends on |x| and a single tanh can't produce it directly.

Now I'm weighing whether a fixed-weight network can reproduce the hover target, since it depends on |x| and that's hard to get from tanh units. I could approximate the absolute value with a bump built from tanh pairs, or approximate the hover target with something smoother, or drop it entirely and set it to zero, which risks landing off the pad if the initial horizontal drift is large.

Now I'm sketching how the heuristic's clipped angle target could be approximated with a soft clip in the first layer. The absolute value for the hover target is still the hard part, since tanh units can't produce it directly.

Now I'm trying to get |x| out of tanh units, maybe as a box-like bump around zero, though that doesn't quite give an absolute value.

Now I'm testing a two-tanh construction for an even function, tanh(ax+b) + tanh(-ax+b), to see whether it can stand in for |x| as a valley.

Now I'm checking a two-tanh construction, tanh(ax+b) + tanh(-ax+b), as an even stand-in for |x|. With a=2 and b=-1 it bottoms out near the center and rises roughly linearly with |x|, which should be close enough for the hover target.

Now I'm checking whether the main engine's thrust is actually enough to lift the lander, by estimating its mass from the polygon's area and comparing it against the 10.4 versus 13 thrust figures.

Now I'm checking the mass and thrust numbers: the lander's body comes to about 4.8 kg plus roughly 0.14 kg for the legs, and the weakened engine still gives a net acceleration of around 14 m/s².

I'm checking the vertical scaling now: the heuristic's descent-braking term uses velocity, and the observation scales differ from physical units, so I'm converting the observed vertical speed and position back to meters per second and meters.

I'm checking whether the controller's descent tracking can actually brake in time: at the start height the required deceleration is about 8.4 m/s² while the engine only provides around 4 m/s² of net braking, so the lag could matter, though the controller acts continuously from the first step.

Now I'm checking how the lander's speed compares to the height it has left: the controller only tracks the descent if the engine can brake fast enough, and near the top it can't, so the speed overshoots before the gap closes.

Working out the controller's gain: if the hover term uses a full velocity weight of 1.0 instead of 0.5, the descent target halves to about 0.56 per second, so the engine only needs around 3 m/s² of braking from the top, which is within its 4 m/s² margin. Slower descent should also give more time to correct the horizontal drift before landing.

I'm checking whether the hover target should wait until the lander is near the pad's center. When the legs touch down, the heuristic switches to braking on velocity alone, so I'm working out whether a vertical speed target of zero at the ground level could cause trouble.

Now I'm checking where the lander's legs end up at rest: the leg joints sit a bit below the lander's center, and the rotated leg tips set the true contact height, which may sit slightly below zero on the observation scale.

Now I'm working out where the legs actually sit at rest: the leg bottoms land around 0.8 below the lander's center, which puts the resting observation near zero. With that, I want the vertical speed target to be about -0.5y minus a small dead band, so it's roughly -0.05 in observation units right at touchdown.

Now I'm checking the descent rate in observation units: the vertical velocity converts to meters per second at about 0.133, and height to meters at about 0.15, so I'll compare those against the gain I'm planning.

I'm checking how the vertical speed target and the observation scaling combine, which puts the descent near 0.56 per second, and estimating that the lander reaches the ground in about 240 steps. The landing speed should stay around 0.5 m/s, which is safe. I still need to make sure the lander goes to sleep once the legs touch down, so I'm looking at how the heuristic sets its angle and hover targets after contact.

Now I'm settling on the decision rule for the network's outputs: action 0 when the legs are touching and the vertical speed is small, so the body comes to rest and sleeps. I still need the legs to gate that behavior.

Now I'm working out how to gate the A term when the legs touch: with logits set to [0.05, A, H, -A], I can't zero A directly, so I'm looking for a way to suppress it once contact happens.

I'm settling the side-engine logic: adding a large negative term to both side logits when the legs touch suppresses them, so only the hover logit can fire. Without contact, the hover logit stays as the normal descent target, which is close to the negative of the vertical speed at touchdown.

Now I'm settling on a small penalty for the hover logit when legs touch, rather than cutting the main engine outright, so a tilted lander that's still descending fast doesn't lose its braking.

I'm settling the side-engine logic: with legs in contact the side logits get suppressed, and I'm leaving the hover logit alone, since its normal value already sits near the touchdown speed. Next I need to lay out the network's layers so the four logits come out as linear functions of the hidden units.

I'm setting the logits so the four outputs are 0.05, A, H, and -A, with the argmax matching the heuristic's choice. Since a common positive scale doesn't change the argmax, I can scale everything by α, so the hidden units carry α·A and α·H and the output bias becomes 0.05α.

Checking the ranges of the angle and height terms, I'm settling on α=0.3 so the tanh layers stay close to linear, accepting a small compression of about 3%.

I'm confirming that tanh with α=1 keeps the comparisons between the hover and side channels intact, so the bias on the main-engine logit can just be tanh(0.05), about 0.05.

Writing the first-layer units as tanh functions of the angle, angular velocity, and target terms, and choosing scale constants so they stay close to linear.

Next I'm setting up the first hidden layer as tanh units over the angle, angular velocity, height, and vertical speed, with scales chosen to keep them close to linear. I'm also adding two units for the horizontal offset and a leg-contact unit so the network can gate the side engines.

Now I'm sizing the leg-contact unit: it gets a strong negative weight on both side logits so they drop below the main-engine threshold whenever a leg touches.

I'm going to zero out the unused hidden units in the second layer, since sweeping through all 64 rows of weights one by one would be tedious and error-prone.

Next I'm weighing whether to rewrite the second-layer weights entry by entry or to neutralize the unused hidden units some other way, since editing all 64 rows for each of my three units is getting unwieldy.

Now I'm zeroing out the hidden units I don't need by clearing their first-layer weights and biases, so they output exactly zero. Then I'll fill in the weights for the few units I'm actually using.

Writing out the weight edits now: first the first-layer weights and biases for the hidden units I'm keeping, then the second layer, then the output rows.

Now I'm checking the heuristic's angle target, which mixes the angle and horizontal velocity with weights 0.5 and 1.0, then clamps it to ±0.4.

The heuristic's controller logic is written as code, so I'm continuing the decision rules: the hover and angle checks, with the side engines chosen when the lander tilts too far.

I'm weighing whether a larger vertical-speed gain would shift the priority between the hover and angle checks, since the hover term would then dominate attitude correction more often. The deviations should stay small near the planned trajectory, so I'm checking whether a slightly lower gain keeps the needed deceleration within the engine's limits.

Checking whether the heuristic's hover target still lands the lander safely: the slight boost to the vertical-speed gain should hold the descent within engine limits near the top, and the hover target scaled by horizontal offset gives room to correct sideways drift.

Still setting the weights for the angle and angular-velocity units.

Checking the fit for the horizontal target term now: the tanh pair should track 0.55|x|, but the midpoints look a bit low, so I'm rechecking the scaling.

Checking the sign of the height term: I'm verifying how tanh(0.2y) maps to the height before I finalize that hidden unit.

Setting the remaining hidden unit for leg contact: the network gates the side engines by subtracting from their logits whenever a leg touches down.

Writing the third-layer weights now: one row for the hover-versus-angle logit, one for the hover target, and one for the leg-contact gate on both side engines, with a small bias on the main-engine logit.

I'm adding a leg-contact term to the hover logit so that once the lander touches down, a slightly negative vertical speed won't keep it firing the main engine and bouncing back up.

I'm checking the leg-contact term so the main engine stays off after touchdown, and I'm settling the hover gate at about -0.1 so the lander doesn't bounce back up once it's down.

Checking the horizontal velocity range now: an initial force could push it to about ±0.8 in observation units, and the heuristic still copes with that.

Still checking the main-engine priority and whether the heuristic's angle logic holds with the weaker engine. Next I'm working out why the original policy hovers instead of descending, since the trace shows it firing the main engine most of the time.

Now I'm checking why the original policy hovers: it fires the main engine whenever vy is slightly negative, and its tilt pushes the lander left while it drifts right, so the drift never gets corrected.

Now I'm writing out the weight rows for the first layer, starting with the x-position row and the y and vx rows.

Writing the remaining weight rows for the first and second layers: the angle and angular-velocity inputs, the leg-contact inputs, and the biases. I'm zeroing the unused entries and setting the second-layer columns for the hover and leg-gating units.

Still zeroing out the hidden units and setting the third-layer weights for the hover, angle, and leg-contact rows, with a small bias on the main-engine logit.

Now I'm working through the first hidden unit's response to the starting state: with zero angle and a tanh of 0.848, the angle target comes out to 0.339, and the height term makes the hover logit come out negative. Since the angle term is still larger than the threshold and the hover logit is negative, I'm checking which side engine the rule selects, and the left orientation engine looks like the one that should fire to rotate the lander counterclockwise.

Checking the landing logic once more: after touchdown the hover term could keep the main engine firing, so I'm verifying the leg-contact gate on the hover logit holds and the descent stays inside the engine's limits.

