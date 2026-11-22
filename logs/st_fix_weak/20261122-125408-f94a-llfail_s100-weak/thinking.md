I'm working out why the lander hovers instead of descending: its altitude sits around 0.5 to 0.9 with near-zero vertical velocity, and the policy fires the main engine about 73% of the time. A weaker main engine should make it fall more, so the hovering doesn't fit that explanation, and I'm wondering whether the policy was trained on a different environment setup.

Still writing the hand-coded controller in code...

Next I'm working out how the hand-coded controller's logits can reproduce the heuristic's choice: a constant for the do-nothing action, the angle-correction term for the side engines, and the hover term for the main engine, so whichever is largest wins.

Working through the lander's mass from its polygon and leg boxes: the body comes to about 0.96 m² at density 5, roughly 4.8 kg, with the legs adding a little more, so about 4.96 total. That puts the per-step impulse from the main engine at around 1.73.

Checking the main engine's per-step impulse against gravity: at the weaker power it gives about 14 m/s² of upward acceleration against gravity's 10, so the heuristic should still be able to land, just with less margin. I'm also noting that the observed vertical velocity is scaled down, so the hover term has to account for that.

I'm working out the target velocity for a proportional descent controller: it should be roughly -1.125 times the altitude in meters, so the lander slows as it nears the ground, and I'm checking how much deceleration that would take.

Working out the target descent speed for the controller: at this height it can fall freely for a while before the proportional term needs to start braking, and I'm estimating where the free-fall speed meets the target line.

Working out where the lander's descent would meet the target line: the free-fall speed works out to about 7.8 m/s at roughly 6.9 m up, but the net upward thrust only gives about 4 m/s² of braking, so it would lag the target and the stopping distance comes out longer than the remaining height.

Still working out how to tune the controller's response: I'm considering a higher gain on vertical velocity so the target descent speed comes down near the ground.

Working out the descent target with a stronger velocity term, I'm estimating where free fall would meet the new target line and whether the main engine can brake in time.

Estimating whether the proposed velocity gain keeps the lander's free-fall meeting point and stopping distance safe, the numbers seem to work out with room to spare. Its speed should drop to about 0.375 m/s near the ground, so a soft touchdown looks feasible within the step budget.

I'm settling on the hover term, which I'd drop the horizontal-distance part of: it pushes the target altitude up while the lander is far from the pad, but the sideways offset already gets handled by the angle correction. Since the main engine's tilt does the horizontal work, the angle target stays as half the position error plus the full horizontal velocity, and the ordering of the logits still holds.

Still working out the absolute-value term for the horizontal correction: the initial sideways drift can reach about 0.8 in observation units, so I'm thinking about approximating |x| with tanh-based units rather than an exact abs.

I'm weighing whether the absolute-value term for the horizontal correction can be approximated with a pair of tanh units, since a single layer can't produce |x| exactly.

Still working out the smooth approximation for |x|: I'm considering a pair of tanh units with a narrow offset, so the target altitude rises with horizontal distance from the pad.

I'm checking whether the tanh pair approximates the absolute-value target well enough, testing a few points like x=0.25 and x=0.1. The approximation looks close, so I'm considering whether the absolute-value term is worth keeping at all, since landing off the pad is the risk it guards against.

Still working out the network layout: the first layer uses tanh units on each observation input, scaled small so they stay roughly linear.

Still working out the first layer: I'm setting each observation input through a small-scale tanh so it stays roughly linear, and adding two tanh units around the pad's horizontal edges for the distance term.

Still working out the controller's logits: the angle target gets clipped through a tanh so it stays within bounds, and the main-engine term combines a height target with vertical velocity. When the legs touch the ground, I'm considering suppressing the engine actions so the lander settles instead of bouncing.

Still working out the leg-contact case: I'm thinking about gating the main-engine and side-engine logits with a large negative term whenever either leg touches, so the lander settles rather than bouncing back up, though I'm unsure whether a brief contact mid-air could trigger that gate too early.

I'm deciding whether to gate the engine logits on leg contact, since a leg touching while the lander is still falling fast could make cutting the engine crash it. I'm leaning toward a simpler approach where contact pushes the main-engine logits down by a moderate amount instead of a large one, and I'm still checking what the resting height looks like on the pad.

Now I'm checking where the leg anchor sits relative to the lander's center, to work out the resting height the controller should expect.

Still working out the leg-contact behavior: I'm checking where the leg anchors sit relative to the lander's center, which sets the resting height the controller should expect when the legs are down.

Still checking the side-engine gating on leg contact: I'm wondering whether a lander that lands slightly off-center would still get its angle correction pushed on the ground, and whether the leg gate is enough to keep the side engines quiet.

Still sketching the second layer: the angle term gets a tanh squash, and I'm folding the angle and angular velocity into a single pre-activation.

Still working out the second layer's logits: I'm planning to keep the comparison between the altitude term and the angle term on a common scale, since passing both through tanh with the same factor preserves their ordering.

Still checking the logit design: the hover-versus-descent comparison holds after tanh because it's monotonic, so the threshold and the sign flip carry over, and I'm writing out the first logit with its constant term.

Still setting the logits: the side-engine logits get pushed down by the leg-contact term, while the main-engine logit stays as the plain height-and-velocity term.

Still working out the weight layout: I'm thinking about zeroing out the first-layer weights for the h1 units I don't need, so they contribute nothing to the logits whatever the second layer holds.

Still working out the weights: I'm zeroing the first-layer rows past the units I use, then trimming the second-layer columns and the output rows so only the three logit features remain.

Setting the first-layer weights now: I'm zeroing out the leftover rows and placing the specific tanh units for the vertical position, vertical velocity, angle, angular velocity, and leg contact, plus the two units around the pad's horizontal edges.

Still setting the first-layer weights: I'm planning to zero out the unused rows and keep only the tanh units for the angle, angular velocity, and the pad-edge distance, with the angle target taking its sign from the horizontal position.

I'm settling on the gain for the descent term, which I'll make 1.0 times vertical velocity. I'm also checking that the late landing stays timely: near the ground the vertical-velocity target comes out to about -0.375 m/s, which is a soft enough touchdown.

Next I'm checking the timing of the initial descent: from an observed height of 1.4, the lander would cross the hover target in roughly half a metre of fall, so it should reach the slower tracking speed quickly.

I'm estimating the descent timing: the lander should cover roughly 8.6 m and settle toward the pad in about 7 seconds. I'm also checking whether the engine can keep up with the tracking speed, since the deceleration needed is close to the maximum thrust available at a tilt.

Writing the weights for the main-engine logit now...

Still setting the second-layer weights: I'm pinning the output columns for the main and side engine terms, and the bias for the hover term, while the remaining first-layer units stay zeroed out.

Checking the weight edits for the second layer, I'm confirming that the comparison between the hover and descent terms survives the tanh, since a tie at saturation would just fall back to the lower index.

Still settling the weights: I'm setting the leg-gating term for the main engine logit and checking the scaled values for the second layer.

Still setting the main-engine weights: I'm working out the third-layer rows so the main engine fires based on the height-and-velocity term and gets suppressed when the legs are in contact.

Still checking the leg-gating values: if the lander rests near zero height, the main-engine term stays below the firing threshold.

Now I'm filling in the first-layer weight rows, setting the x and vx coefficients for the soft-clipped angle target and the y and vy terms.

Still filling in the first-layer rows: the x, vx and angle terms, and the vertical-velocity and angular-velocity terms, each with its own coefficients and zeros everywhere else.

Still filling in the weight matrices: I'm working through the remaining rows of the first layer and the second-layer coefficients for the hover and descent terms.

Still setting the second-layer weights: I'm zeroing the leftover rows for the hover and descent units and pinning the scaled coefficients for the angle and angular-velocity terms.

Checking the angle sign: a positive tilt with no targets gives a negative angle term, which fires the right engine, matching the heuristic. Now I'm looking at why the trained policy hovers: the main engine fires about 73% of the time and vertical velocity sits near zero while altitude stays between 0.55 and 0.9, so it never descends.

I'm considering why the trained policy hovers rather than descends: it seems to be an equilibrium where the main engine reacts strongly to vertical velocity, braking any downward motion, with no altitude-dependent descent schedule to pull it lower.

Now I'm finishing the hover-vs-descent diagnosis, reasoning that the main engine's logit reacts strongly to vertical velocity, so any downward motion gets braked and the lander settles into an equilibrium instead of descending.

