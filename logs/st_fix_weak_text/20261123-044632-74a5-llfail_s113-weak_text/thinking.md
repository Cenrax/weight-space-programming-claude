I'm going to have to craft the policy by hand, since the network keeps firing the main engine (581 times) and hovering around y≈1.4 while rising slowly. Weakening the engine should make it sink rather than hover, so the hover is more likely a sign the learned policy is just poor.

I'm writing the hand-coded controller next: a heuristic that computes target angle and hover adjustments from the state and picks one of the four actions. Since argmax over linear logits can only approximate the threshold comparison, I'm going to scale the hover and angle terms into logits and let the largest one win.

Still writing the controller...

I'm estimating the lander's mass from its polygon outline and leg boxes, working out the area in square meters to get roughly 4.9 total.

Working out the lander's mass, the thrust-to-weight margin for the weaker engine still looks workable, so the hover should be reachable at a higher duty cycle.

I'm thinking about the landing phase now: the weaker engine might brake less during descent, so the PD gains may need to go up, and the legs can only absorb a modest landing speed. I also need to remember that success means staying within x ±0.2 and coming to rest, and that the heuristic's off-center hover target helps steer back toward the middle.

Still working out how to suppress the angle and hover terms once the legs touch down, since a linear network can't easily switch them off directly.

Still writing out the weight edits: I'm working through which W1 and W2 entries need zeroing so the unused units drop out and the used layer-2 units only see the intended inputs.

Still setting up the weights: zeroing the first-layer rows and biases so the unused units output nothing, then fixing the outgoing weights of the used units.

Still working out the first hidden unit, which computes the target angle from the x position and horizontal velocity.

Still writing the heuristic's angle and hover terms, checking how the target angle is clipped and how it feeds into the corrections.

Still writing the controller's hover and angle logic, which is a continuation of the heuristic I've been describing.

Still working out how to get |x| from tanh units, since there's no multiplication available. I'm considering a bump made from two shifted tanh terms, which is roughly constant near zero and falls off away from it.

Still working out the |x| term from tanh units: I'm combining two shifted tanh terms that sum to a roughly constant bump near zero, so the hover target can rise with distance from center.

Still working out the |x| approximation: I'm testing a shifted-tanh sum that equals about -1.43 at center and climbs toward zero as |x| grows, checking values at a few points.

Checking the |x| approximation numerically: the shifted-tanh sum gives about 0.06 at x=0.1, 0.49 at x=0.3, and 0.99 at x=0.5. Scaling by roughly 0.28 brings it close to 0.55|x|, which is accurate enough. I'm also weighing whether the hover target matters at all, since it keeps the lander high while it's off-center so it has time to correct sideways before touching down.

Still writing the layer-1 units: one computes the clipped angle target from x and horizontal velocity, two shifted tanh units handle the |x| bump for the hover target, and three more pass y, vertical velocity and angle through near-linearly.

Still writing the layer-1 linear terms: the angular velocity unit, the leg-contact indicator, and then folding the angle and hover corrections into single units.

Still working out the gating: when the legs are touching, the side engines get shut off, and the hover term falls back to damping vertical speed.

I'm checking whether the ungated hover term could still exceed the threshold once the legs are touching, since a small positive value there would fire the main engine at rest. The y and vertical-velocity terms are near zero at landing, so the leftover is mostly the scaled |x| bump, which stays below the 0.05 cutoff for a centered landing.

I'm working out the legs gating on the hover term, since without it the main engine could keep firing once the lander is resting on the pad. I'm weighing a small offset on that term so it only fires when the lander is falling fast, though that would loosen the landing speed requirement a bit.

Checking the |x| approximation at x=0.2: the shifted-tanh sum comes out near 0.11, so the hover target stays under the landing cutoff. With the legs penalty in place, the main engine only fires when the vertical speed is about -0.11 or faster.

Still working out the lander's resting height: I'm checking what the y observation should read once the legs are on the pad, since that sets whether the hover term goes quiet at landing.

Still working out the leg-contact height: I'm guessing the landed y reading sits near zero, and if it's a bit off, the hover term would shift slightly, so I'm checking whether a small offset there would cause the engine to fire repeatedly.

Still working out the gating: I'm checking how the main engine's firing would register in the vertical-speed observation once the lander is resting, and noting that Box2D's sleep behavior means any firing on the pad would just wake the body again.

Still working out the hover gain: the condition comes out to vy < ht − y − 0.1, so I'm checking what descent speed that implies at the current height of about 1.4.

Working out the target descent speed now: in the physical units, the speed I want falls off linearly with height, scaled by about 7.5 over 6.67.

Working through the side-thrust estimate: the descent line implies a deceleration of about 1.125 times the speed, which at around -5 m/s needs more than the weakened engine can deliver. I'm checking the starting vertical speed next, which the random initial force could push to roughly ±4 m/s.

Working the crossing point by hand: free fall from about 9.3 m at -4 m/s, against a target line that sits near -11 m/s at that height. Setting the two equal gives a crossing somewhere between 6.5 and 7 m.

Working out the crossing point by hand gave about 6.7 m at roughly -8.3 m/s, so the engine at its weaker thrust would leave the lander touching down near 3.9 m/s. That's fast enough that the body would likely crash, not just the legs.

I'm setting the gain ratio to 0.4 so the descent target becomes a gentler line, since the weaker engine can't decelerate fast enough to follow the steeper one.

I'm checking the descent line again with a gentler gain, working through where the free-fall path crosses it near 9 m; the result is a speed of about -4.8 m/s there, and the deceleration needed to follow the line is about 2.2 m/s², which the weakened engine can manage.

I'm checking how the slower descent would play out: the line should bring the lander down to about 0.75 m/s at touchdown, and with the weaker engine there's enough room left to correct the tilt and sideways drift on the way down.

Next I'm weighing the hover gain: I'll use Kp=0.2 with Kd=0.5, a ratio of 0.4, so the descent target stays gentle. A high-altitude hover term will be strongly negative early on, leaving the side engines in charge, and when the lander sits below the target line the positive hover term may override the angle corrections.

I'm keeping the hover gain at Kp=0.2 so the equilibrium descent stays gentle near the ground, which lands around 0.75 m/s. I still need to check how a single leg touching changes the gating on L2, and then I'll work out the horizontal angle target.

I'm sketching the network's layer-one units now, starting with the angle target from the horizontal terms and a couple of gated units for the side-engine thresholds.

Still working out the network weights: I'm settling the remaining layer-one units for the hover remainder, keeping the same small scale factor so the tanh nonlinearity stays nearly linear over the typical observation range.

Still writing the layer-two units: I'm setting up the angle and hover terms as gated tanh units, keeping them close to linear so the outputs stay proportional.

Still writing the network's second layer: I'm working out how the hover term combines the two height units and the constant offset, and how the leg-contact signal folds into the final logits.

I'm adding a gate for the legs here: once they touch, the hover target should drop so the main engine stops firing on the pad. The landed hover term is roughly 0.013 minus the height and speed contributions, so it would fire slightly sooner than the heuristic, and I need a penalty to counter that.

Still working out the network's second layer: the side-engine and hover terms are kept nearly linear with a small tanh scale, and I'm checking how much the tanh distortion matters for the comparison between the two logits.

Still writing the network weights: I'm assigning the first-layer units to the angle target and the side-engine thresholds, and giving the remaining unit a small scale so its tanh stays nearly linear.

Still writing the network weights: I'm filling in the second-layer coefficients for the angle and hover terms, keeping them small so the tanh stays close to linear.

Still writing the network weights: I'm wiring the hover term to the second layer, with the side-engine and landing contributions kept small so the tanh stays nearly linear.

Still writing the network weights: I'm zeroing out the remaining connections and setting the final-layer coefficients for the action logits.

Still writing the network weights: I'm checking the sign convention in the heuristic's angle target before I finalize the layer-two coefficients.

Still writing the heuristic: I'm transcribing the angle and hover targets, with the leg-contact case zeroing out the angle term.

Still writing the heuristic: I'm checking the action priorities, where hover wins if it's large enough, then the side engines decide the tilt correction.

Still checking the sign convention: a positive angle target pushes the lander back toward the center, and the side-engine choice follows from that.

Checking the scale of the horizontal observation against the initial push: a velocity of about 4 m/s maps to roughly 0.8 in the observation, but the heuristic clips the angle target at 0.4, so the clipping covers it. I also want to confirm the slower descent won't run out of time, and 1000 steps at this pace still leaves plenty of room, so that should be fine.

I'm checking the tanh term in the angle output: at a contact value of -0.25 it comes to about -0.245, so multiplied by 4 it lands near -0.98, close enough to the -1 I'm aiming for.

Still working out the network's last-layer weights: I'm making the leg-contact term stronger so it can't be overpowered, then checking the constant offset so the comparison against the hover term comes out right.

Still checking the thrust budget and time limit, and I'm going back over why the original policy keeps hovering around y≈1.2 so I can pin it to specific weights.

Now I'm going back over the original policy's weights. Its main-engine logit stays on top whenever vertical speed is slightly negative, so it hovers near y≈1.1–1.4 and never commits to descending. I'm also writing out the first-layer weights, starting with the row for x, which gets a few large values and zeros elsewhere.

Still writing the network weights: I'm filling in the first-layer rows and the second-layer coefficients for the two hover units, keeping them small so the tanh stays close to linear.

Still writing the network weights: I'm filling in the remaining second-layer rows and the final-layer coefficients for the hover and leg-contact terms.

Still writing out the first-layer weight rows, filling each one with zeros except the few nonzero entries.

Still writing the first-layer weight rows, filling in the remaining nonzero entries and padding each row with zeros.

Still writing the first-layer weight rows, padding each one with zeros.

