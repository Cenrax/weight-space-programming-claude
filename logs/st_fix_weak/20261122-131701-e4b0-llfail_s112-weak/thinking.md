I'm going to design the policy by hand-setting the weights rather than training, using a heuristic controller modeled on the gymnasium lander approach, with the hidden units acting as near-linear features. The heuristic computes an angle target from the state and starts on a hover target from the absolute value of the first state component.

Next I'm working out the hover and angle corrections, and checking the switch to hover-only once the legs touch. Then I'm estimating whether the weaker main engine can still beat gravity, by computing the lander's mass from its polygon area.

Still estimating the lander's mass and whether the weaker engine can beat gravity, so I'm working through the impulse and acceleration numbers. Next I'm setting up the logits so the controller can pick between the branches.

Now I'm checking that the logits come out linear in the two quantities, A and H, so the comparisons can be done by the argmax: a logit for the hover action, one for the angle branches, and a fixed threshold for the idle action.

Now I'm turning the angle target into a saturating tanh unit, since the clip to ±0.4 can be approximated that way, and the hover target needs an absolute value I'm still trying to get from a couple of tanh units.

I'm looking for a way to get the absolute value |x| out of tanh units, since plain sums of odd functions can't produce it. I'm considering a bump made from two shifted tanh units, which comes out even in x and fades as |x| grows.

I'm weighing a quadratic in place of the absolute value: summing tanh units offset by a constant gives an even function whose x² term is a rough stand-in for |x|, which is accurate enough since the hover target barely matters near the pad.

I'm considering dropping the hover target altogether, since it is close to zero near the pad, and letting the angle control steer the lander toward the center. I'm checking whether a large initial sideways push could still carry it off the pad, and estimating the starting height and descent time from the observations.

I'm going to approximate the hover target's absolute value with a quadratic instead, since tanh sums can't produce |x| directly. Matching the slope near x = 0.3 gives a coefficient of about 1.83, though it overshoots at larger offsets.

Checking the even-function candidate g(x) = 2tanh(ac) + tanh(a(x-c)) - tanh(a(x+c)) at a few points, it is zero at the origin and gives about 0.22 at x = 0.3 and 0.74 at x = 0.6. I'm now evaluating it at x = 1 to see how far it saturates.

Checking the even-function bump g(x) at x = 1 gives about 1.29, so it is not quite linear in |x| near zero, but it is close enough for the hover target. I'm now weighing whether to pass the combined angle and hover quantities through the second layer as a near-identity, with small input weights and large output weights, so the final logits stay linear in them.

Now I'm making the leg-contact override work, so when the legs touch the controller switches to hover-only and damps the vertical speed.

I'm using two tanh units with opposite leg-contact offsets, so their sum gives roughly 2tanh(εA) when no leg touches and cancels to zero when one does.

I'm now on the leg-contact gating, and I'm keeping the side-engine firing on the ground in mind: if it continues there, the body may stay awake. I'm checking whether the angle error stays inside the ±0.05 threshold once the lander comes to rest at a nonzero x.

I'm checking whether the leg-contact gating holds up for the hover term too: with the hover target at about 0.27|x|, an off-center landing at x = 0.3 would push H past 0.05 and fire the main engine, so the gate has to cover H as well as A.

Now I'm setting the first layer's features: one unit for the angle target with a tanh on the position and velocity, and two shifted tanh units whose difference gives the even bump for the hover target. I'm still deciding the scale for the remaining state units, since the threshold of 0.05 means the precision has to be tight.

I'm writing the linear combination for A directly into the first layer, with the angle and angular velocity terms in one unit and the vertical position and speed each scaled into their own tanh units.

Now I'm combining the two estimates: the angle term comes from a tanh unit on the angle and angular velocity, and the hover term from the even bump plus a tanh on height and vertical speed.

I'm setting the leg-contact unit to a steep tanh of the two leg signals, so one touching leg already pushes it close to saturation and the gating is sharp.

Now I'm setting the gating term so it is zero when no leg touches and about 9.9 when one does. Two tanh units with opposite signs of that term will then sum to roughly 2εA without contact and cancel with contact.

Still working out the gating for the main-engine term: on the ground I want the vertical speed to drive it, so I'm considering a separate pair of tanh units that only switch on when a leg touches.

Now I'm splitting the hover term into its own pair of gated units, so that with legs touching it reduces to the plain vertical-speed term and otherwise vanishes.

I'm checking whether the leg-contact gating should also cover the main-engine term on the ground, since a simple heuristic without that term would leave touchdown speed uncushioned. I'm weighing whether the extra pair of gated units is worth the added cost, given that one leg touching then the body impacting is still a plausible case.

Checking whether the sign comparisons survive the tanh scaling: in the no-contact case the sum reduces to an odd monotone function of each estimate, so comparing H against |A| and the 0.05 threshold still gives the right result.

Now I'm settling the bias for the gating term, which cancels to nearly zero when no leg touches, and I'm checking whether the decimal precision of the weights is enough to keep that cancellation clean.

Checking the leg-contact case: with one leg down the gate is about 9.9, so the paired sums cancel and stay near zero no matter what the angle estimate is.

Setting the output logits now: a constant bias on the "do nothing" action, and the main-engine and side-engine logits driven by the gated sums. Every other row of the output weights gets zeroed so it doesn't interfere.

Weighing whether to write out all the W2 and W3 entries one by one or to replace the full rows, since either way it means a lot of numeric edits.

I'm zeroing out the unused first-layer units, so their outputs are always zero and their second-layer weights don't matter. That leaves only the six units I need, so I'm filling in their second-layer entries for the columns that feed the used outputs.

Now I'm defining the first layer's units, starting with a tanh on position and velocity for the angle target and a pair of shifted tanh units for the hover bump.

I'm defining the remaining first-layer units: one tanh on the angle and angular velocity, one on the vertical position and speed, and one on the vertical speed alone, plus a leg-contact unit. Then I'm considering whether the hover heuristic should use a weaker engine setting.

Working through the lander's vertical speed tracking: the target sinks with height, so at the top the descent is fast and it slows near the ground.

Now I'm working out how the lander's descent speed tracks its height: the target velocity scales with altitude, so the deceleration needed grows with speed, and the engine may not supply enough upward thrust to keep up early on.

I'm checking how the hover gain behaves at higher altitude, and I'm weighing whether to raise it so the lander doesn't fall behind the descent curve when the engine is weak.

Now I'm weighing a larger velocity gain on the hover term, so the descent slows more gently and the lander can keep up with a weaker engine. Working through the tracking curve with that gain, the speed drops roughly in proportion to height, and the deceleration needed stays within what the engine can supply.

Next I'm checking whether the sides can be ignored: with the main engine firing only when the hover term beats the angle term, the bang-bang switching near the target curve might chatter, so I'm considering whether to keep the position gain at 0.5.

Still checking the horizontal side: I'm keeping the angle target tied to position and velocity, since the heuristic already steers correctly in the standard environment, and the weaker main engine should only reduce the correction rather than break it. Initial horizontal speeds up to about 6 m/s seem manageable with the same controller.

Now I'm checking the hover-target scaling against the heuristic values at a few horizontal offsets, and I'm considering a factor of about 0.55 on g so the target sits a bit higher at larger offsets.

I'm checking the heuristic's angle target, which is half the horizontal position plus the horizontal velocity, clipped to ±0.4. Its hover target scales with |x| at 0.55, so I'm considering a factor of 0.5 on g in the main-engine term, which would make the coefficient 0.25 on g.

Checking the sign of the main-engine force: tilting the lander so the thrust points left should push it left, so the x-component of the impulse comes from the sine of the angle.

I'm now weighing a change to the velocity term in the hover heuristic, since my earlier logits use the same structure: the main engine fires when the hover term beats the angle term and clears 0.05, so altering the damping on vertical speed would shift when it switches.

I'm weighing a stronger velocity damping on the hover term, roughly 0.8 instead of 0.5, which would tighten the descent curve, though that also lets the main engine outweigh angle corrections more often.

Working through the descent timing: the lander free-falls from about 9.3 up to the tracking curve, which should meet it somewhere near height 7.9 at a speed of roughly 6.4 m/s.

Checking the descent timing again: the free-fall meets the tracking curve near height 8, and from there the lander can't quite match the required deceleration at first, so it lags a bit with the engine fully on. That's fine, since there's plenty of room left to stop. At the start the hover term is negative, so the main engine stays off and the lander just falls.

Checking the landing speed next: with the vertical gain at 1, the descent curve hits about 5.2 m/s near height 8.65, and the engine can still supply enough deceleration to keep up from there.

I'm checking the landing speed against the heuristic's own curve: with a gain of 0.5 it lands at roughly 0.75 m/s, while my version with the stronger velocity term should come in slower, around 0.4 m/s. That makes the touchdown softer, though the descent takes longer, which the step limit still allows. I'm also estimating how fast the height decays under this tracking curve.

I'm checking whether the horizontal side can be left alone. The hover target pulls the lander up slightly at large offsets, but the pad is narrow, so I'm counting on the angle target to converge on the center within a few seconds. Once the legs touch down, the angle correction gets zeroed out, so the lander simply rests.

Now I'm setting the first-layer weights, starting with the unit that reads horizontal position.

Setting the first-layer weights for the hover unit: I'm fixing the vertical-velocity coefficient at -0.5 so the unit tracks the descent curve, and checking that its output stays small near the start and grows when the lander falls fast.

Next I'm scaling the middle units: the descent and attitude features get a 0.25 factor inside tanh, so their outputs track the hover and angle terms closely without saturating too early. The fast-descent case comes out with only a few percent error. I'm also setting up the unit that responds to the leg contacts.

Setting the weights for the remaining first-layer units now, and the final layer comes after that.

Still working out how the hover and angle terms combine into the main-engine logits, and checking whether the sum stays monotone.

Checking the gating pair now: with no legs touching, the two ground-contact terms nearly cancel, so the main-engine logit is just set by the hover term.

I'm checking the ground-contact gating: with one leg touching, both terms reduce to the same tanh of the ground-hover value, so the main-engine logit only fires once that value exceeds 0.05, which matches the threshold I want.

Working out the bias for the ground-contact gate now: the threshold term c is set so that with no legs touching the pair cancels, and with one leg touching it doubles. That puts the leg-contact bias at about -4.93, so the gate opens only when the ground-hover value is high enough.

Checking the gate pair for the side-engine term with legs down: the two tanh terms should cancel out, so the angle correction stays switched off once the lander is resting on its legs.

Still writing the second-layer weights...

Still filling in the second-layer weights, writing out the remaining entries for the gating units.

Setting the output weights now: the first two rows of the final layer get K = 10 on the hover-and-angle sums, with the third entry left at zero.

Still checking the weights on the angle side, and whether the angle term stays sensible once the legs are down.

Now I'm checking the first-layer scaling: the angle and angular-velocity terms are compressed with a 0.25 factor so the sum stays close to linear. At the starting state the attitude term comes out around 0.31 and the hover term is slightly negative, so the left engine's logit is the largest and it would fire.

Still checking the hover weighting: the current gain gives a weak hover target at small horizontal offsets, so I'm considering a larger scale factor to tighten the approximation near the pad.

Checking the hover scaling numerically now: with the steeper tanh slope, the hover target is closer to 0.55 times the horizontal offset near the pad, so I'm testing a scale factor of 0.3 on that term.

Still setting the weights by hand: I'm scaling the hover term with a=3 and c=0.3, so the hover target tracks about 0.55 times the horizontal offset near the pad. That puts the second-layer weights on the hover units at ±0.15 and gives the constant term 0.21489, so I'm setting the bias for the hover unit to 5.14796.

I'm checking the leftover numbers in the bias setup, and I'm satisfied the bias for the second hover unit works out to -4.71818. Then I'm double-checking that with no legs touching, the ground-contact gates stay at zero, so the policy defaults to doing nothing on the ground. I'm also considering whether the original heuristic's action-2 dominance explains the failure I saw earlier.

Now I'm working through why the policy keeps firing the main engine and tilting the wrong way, which pushes the lander right toward the edge.

Still filling in the first-layer weights, and now writing out the second-layer rows for the hover and angle units.

Still filling in the remaining second-layer rows and biases for the hover and angle units.

Still writing out the third-layer weights row by row, with the first seven entries set and the rest zero.

Still filling in the first-layer weights, now the rows for the remaining input features.

Still filling in the remaining first-layer weights, with the rows for the leg-contact and attitude inputs.

