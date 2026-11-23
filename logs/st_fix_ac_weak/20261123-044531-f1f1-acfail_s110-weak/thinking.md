I need a policy that solves Acrobot with less torque, ideally within about 100 steps. Looking at the weights, the network seems to output action 2 no matter what, since logit 2 stays above the others because of the bias and the hidden-layer contributions.

I'm weighing a simple sign-of-velocity heuristic, where torque follows the sign of the first joint's angular velocity, since that might pump energy into the swing.

I'm comparing a few candidate heuristics, like the sign of the first joint's velocity, and I'm reasoning about which one actually pumps energy into the swing. Torque applied at the second joint reacts on the first link with the opposite sign, so the energy input is just torque times the second joint's relative velocity, and I'm checking whether a simple sign rule can still build up a swing that reaches the upright.

I'm setting up the linearized equations near the bottom, with the book's parameters and the mass matrix entries at theta2 = 0. Next I'm writing out the gravity term for the first joint.

I'm writing out the linearized Acrobot equations near the bottom, setting up the stiffness and mass matrices with the book's parameters, and inverting the mass matrix to see how torque maps onto the joint accelerations.

Working through the linearized mass-matrix inversion now, I'm getting a torque-to-acceleration mapping. Checking how sign(dt2) would feed energy into the modes, I'm computing the M^-1 K product entries for the linear modes.

I'm working through the eigenvalues of the linearized system, which come out to about 7.93 and 3.55. The slower mode, with the smaller eigenvalue, has the second joint moving in phase with the first and with a larger amplitude.

I'm now thinking about whether the bang-bang torque on the second joint would excite both modes at once, and that's a problem if I need large swings with only about 0.7 of full torque. The original policy may not even be the real issue, since its output stays at action 2, so I'll set that aside and design a new controller.

I'm now recalling a common hand-crafted Acrobot heuristic that keys off the sign of the first joint's angular velocity. Linearizing at the bottom shows that positive torque pushes the first joint negatively, so sign(dθ1) would counteract it directly, and in the slow mode dθ2 has the same sign as dθ1, which would feed energy in.

I'm considering whether driving torque with the sign of the second joint's velocity pumps energy most directly, since the power input is just torque times that velocity. A bang-bang rule like that should keep total energy rising, provided the 0.2-second hold is short compared with the oscillation period.

I'm checking the potential energy at the bottom against a target where the tip is above the pivot by more than 1, using the centre heights of each link. A configuration with link 1 horizontal and link 2 straight up only just reaches that height, so I'm looking for the lowest-energy configuration that clears it.

I'm working out the potential energy at a target configuration where the tip clears the pivot by more than 1, and the lowest-energy option comes out to about 4.9 above the reference. Measured from the bottom, that's roughly 24.5 J that has to be pumped in. With torque capped near 0.7, I'm checking how fast the tip-dependent energy can build up from the joint velocity.

I'm estimating that pumping about 24.5 J at a torque near 0.7 would take roughly 88 steps if the second joint's speed averages around 2 rad/s, which is tight against the 100-step target. The tip-height goal might still be reachable since energy can sit in kinetic form, but I'll need the right configuration. Comparing against typical agents at full torque, I'm wondering whether the original policy might have worked in the standard setup and only fails under the weaker motor.

I'm checking whether the network's weights could be reliably distinguishing actions 0 and 2 by computing the logit difference over the hidden activations, but a full 64-unit forward pass by hand looks too costly to be worth it.

I'm going to skip the full forward pass and build a small controller with the network instead: one hidden unit computes a tanh of a linear function of the observation, a second layer squashes it, and the output weights make action 2 win when that value is positive and action 0 when it is negative.

Now I'm weighing which torque rule pumps energy fastest: sign of the second joint's velocity versus sign of the first's. I'm also recalling a hand-crafted Acrobot heuristic that I may be able to reuse.

Checking whether sign(dθ1) or sign(dθ2) is the better torque rule, since the energy input is torque times the second joint's velocity.

I'm considering whether to drive the torque with the sign of the second joint's velocity, since that maximizes the energy added at each step. The concern is that with a bang-bang rule the motion could stall or oscillate without building enough energy, and I'd need to check how the two modes respond.

Now I'm working out the modal decomposition of the input vector, splitting it into the slow and fast eigenvector components to see how much torque lands in each mode.

I'm now splitting the input into slow and fast modal components, and the torque mostly lands in the fast mode, so a sign-of-dt2 rule would mainly flail link 2. For a proper swing-up I'd want torque tied to the slow mode's velocity, which I can only approximate with sign(dθ1) for now.

I'm checking whether isolating the slow mode with sign(1.79·dθ1 + dθ2) would pump energy into the swing better than sign(dθ1) alone, since the torque would then mostly drive the mode that actually lifts the first link.

I'm considering the Spong-style pumping strategy next, where link 2 is driven toward a desired angle set by the arctan of the first link's velocity, using PD on that error and clipping it to the bang-bang torque limit.

I'm recalling Spong's swing-up idea, where the second joint is driven toward a desired angle set by the arctan of the first joint's velocity, which mimics pumping energy at the bottom of each swing.

I'm considering a Spong-style pumping rule next: drive link 2 toward a desired angle set by the velocity of the first link, so the controller bends the elbow in the direction of motion at the bottom of each swing. I'd implement that as a sign rule on a combination of the first joint's velocity, the second joint's angle, and the second joint's velocity, and check whether the first layer can carry those terms cleanly.

I'm weighing whether a sign rule on the first joint's velocity could pump enough energy, and I'm checking whether the slow-mode combination 1.79·dθ1 + dθ2 would do better as a torque signal. I'm not sure the simple rule reaches the target in 100 steps at 0.7 torque, so I'm considering whether a simpler energy-pumping rule is reliable enough.

I'm considering whether tau = sign(dθ1) is the classic heuristic: positive torque on the second joint while the first link moves forward makes the elbow lead in the direction of motion. Since the energy input is torque times the second joint's velocity, and those two move together in the slow mode, the energy gain should be positive. I'm only about 60% sure this is reported to solve the task.

I'm going back and forth on whether a bang-bang rule like torque equal to the sign of the first joint's velocity can actually pump enough energy at this torque level. I'm still not sure it reaches the tip height in time, so I'm leaning toward a simple energy-pumping heuristic and checking it against the 100-step target.

I'm weighing a combined signal, sign(1.79·dθ1 + dθ2), against the plain sign of dθ2, since the combined rule could lose energy whenever the two velocities point in opposite directions.

I'm working through a modal simulation of a sign(dθ1) torque on the Acrobot, checking how the energy input behaves in the linear regime, and comparing the slow-mode mass against the fast one.

I'm working through the modal equations for the slow and fast modes, checking the effective masses and forcing terms. With the torque set by the sign of the first joint's velocity, I'm seeing how the slow mode would respond if it dominates the relay.

I'm working out the half-period estimate for this pumping scheme, where each half cycle adds roughly 2F/ω² to the slow-mode amplitude, and plugging in the numbers gives about 0.046 rad per half cycle.

Working through the energy gain per half cycle in physical units: the slow mode's energy scales with its amplitude, and the per-half-cycle pumping comes out small. At this rate a linear estimate suggests the swing would take far longer than 100 steps to build up.

Working out the fast-mode pumping now: each half cycle adds about 0.14 rad to its amplitude, with roughly 5.6 steps per half cycle. That's much quicker than the slow mode, so it could matter for the swing.

Now I'm comparing how fast each mode would gain energy: the fast mode reaches the target in roughly 65 steps, while the slow mode would take around 138, so the combined sign rule is the next thing to check.

The fast mode's energy sits mostly in the relative motion of link 2, and the linear estimate stops holding once link 2 starts whirling. Still, the tip only rises if both modes contribute, and nonlinear coupling may move energy between them. Efficient swing-ups probably mix the two signals rather than relying on either alone. Scaling torque down to 0.7 should slow pumping by roughly the square root of the reduction, which fits the slow timescales I've been estimating.

Still checking the weight pattern in W3, since the columns look oddly structured for a trained policy.

Checking the weights again: columns 0 and 1 of W3 are nearly identical, so the policy barely separates actions 0 and 1. Column 2 is roughly the negative sum of the other two, which looks unusual for a trained network. The bias difference between actions 2 and 0 is small, so the hidden layer must be driving the consistent choice of action 2.

I'm working through whether an energy-based swing-up approach would handle this, since hand-computing the 64x64 hidden layer isn't practical and I'd rather design a controller of my own.

I'm weighing an energy-based approach now, checking whether a simple sign rule on the second joint's velocity might be a known heuristic for Acrobot and how it would compare in physical terms.

Spong's swing-up controller aims link 2 to lean in the direction of the first joint's velocity, scaled by an arctan. Pure sign(dθ1) torque would push link 2 in that direction with no limit on how far it bends, so it's a different strategy from the original. I'm not sure how that plays out at 0.7 torque.

I'm comparing tau = sign(dθ2) with the energy-optimal idea: the energy rate is bounded by 0.7|dθ2|, so greedily matching the torque to dθ2 maximizes pumping. The catch is that energy in the fast, link-2-flailing mode doesn't lift the tip, since with θ1 hanging the tip height stays at or below zero, so the first joint also has to swing.

I'm settling on a blend for the controller, using the sign of a weighted combination of both joint velocities, since that targets the slow mode in the linear regime. The linear estimate still gives around 138 steps, so I'm thinking nonlinear effects could change that.

Mixing in the second joint's velocity seems like the next step: a relay on sign(dθ2) maximizes the energy input rate, but the energy it pumps into the fast mode doesn't lift the tip on its own. That's why I'm leaning toward a blend that drives both modes, since the slow-mode-only approach looks too slow at around 140 steps.

So the relay would probably lock onto the fast mode, which reaches the energy target in about 65 steps but doesn't actually lift the tip. Still, I'm wondering how RL agents manage this in roughly 70 steps, since a slow-mode swing with torque 1 would need several back-and-forth periods to build up enough energy.

Working through the slow-mode numbers at torque 0.7: about 139 steps, versus roughly 98 at full torque. Real RL agents manage around 70 to 80 at full torque, which beats the linear estimate by roughly 30 percent, so nonlinear effects must be helping a lot.

I'm weighing the energy cost of pumping, noting that average |dt2| would need to reach about 2.1 rad/s over 100 steps to gain the needed energy, and that slow-mode swinging only gets to about 1.3 rad/s on average, so I'll also think about how to make link 2 swing harder.

I'm checking whether the energy could build faster by flailing link 2 hard instead of just pumping the slow mode. If the second joint spins at around 5 rad/s, that would pour in energy quickly, but the question is whether that energy ends up lifting the tip or just sits in the rotation of link 2.

Thinking about whether a bias toward action 2 can be explained by a 30% weaker motor alone. Weaker torque would scale the pumping rate, not flip the policy to one fixed action, so the weakness itself doesn't obviously account for the behavior. The more plausible cause is something in the weights or in how the deployed observations differ from training, which is worth checking before redesigning the controller.

Now I'm checking whether the network's step-0 output, at a near-rest state, would be reasonable at all, since it keeps choosing action 2 for every state over the whole episode. That points to the network itself being broken, not just weakened torque. I'm also wondering whether a bias or a weight column was deliberately altered, though the bias gap alone may not be large enough to explain it.

I'm looking at the input weights for the velocity dimensions, which look small, about 0.1 to 0.4. Since velocities near rest are small too, those inputs would barely shift the hidden activations, so the network may be ignoring the information it needs most. I'm wondering whether the original velocity weights were scaled down, but I can't tell that from the weights alone.

I'm now considering whether a simple relay or a stiffness-based controller could achieve the swing-up within the step limit, and I'm thinking about running a rough simulation of the nonlinear dynamics for a candidate design.

I'm testing whether a sign rule on link 1's velocity works, the way the familiar push-with-the-velocity heuristic does for MountainCar. Torque in the direction of link 1's motion would push link 2 ahead, but the reaction would slow link 1, so I need to check how that trades off.

I'm checking whether the relay's torque can actually pump the slow mode, since the drive switches at the slow frequency, below the fast resonance. That would put link 2's response roughly in phase with the torque, so its velocity leads the drive by about 90 degrees.

I'm now looking at whether a relay on sign(dθ2) would excite the fast mode first, since link 2 moves opposite to link 1 at the start and the absolute angle of link 2 shifts as energy builds.

Checking the tip height from the fast mode: with θ1 near 1.65 rad and θ1+θ2 near -1.30 rad, both cosine terms leave the sum negative, so the tip doesn't reach the target. The linear estimate is clearly losing accuracy at these amplitudes, so I want to simulate the nonlinear dynamics directly.

I'm considering whether to run a careful nonlinear simulation, which would be very slow by hand. Instead I'm thinking about recalling a known simple Acrobot heuristic from the RL literature, such as driving torque by the sign of the first link's angular velocity.

I'm checking the nonlinear case for a sign(dθ1) torque rule, looking at how link 2 would swing ahead while link 1 slows down from the reaction.

I'm testing a combined rule where torque follows the sign of dt1 plus a weighted dt2 term, since that would favor the slow mode and keep the energy gain positive most of the time.

I'm working out how the linear estimate might be off for torque 1, since the slow-mode pumping should be roughly 1.79dt1 + dt2 and the fast mode drops out of that combination entirely.

Working through the energy bound, I'm noting that the pumping has to deliver at least about 24.5 J, since the tip must rise to the target height from the hanging position. With torque capped at 0.7, the maximum power is 0.7 times |dθ2|, so the time needed is at least the energy divided by that power, and the estimate looks tight.

I'm working out the average link-2 speed needed to beat 100 steps: the energy bound means |dt2| has to average about 1.75 rad/s across the whole episode, so it has to grow to a peak of roughly 3.5 rad/s or more.

I'm working out the slow-mode energy growth rate: the average link-2 speed gives roughly dE/dt ≈ 0.36·√E, so the energy rises like the square of time.

Working out the energy pumping rate for the fast mode next, since that gives a much quicker estimate than the slow mode alone. Then I'll check how the sign(dt2) rule behaves once the amplitude grows large enough for the nonlinear coupling to matter.

I'm setting up the nonlinear equations for the Acrobot and plan to do an approximate simulation, since the linear estimates are losing accuracy at these amplitudes.

I'm writing out the Acrobot equations of motion now, with the inertia terms and Coriolis and gravity contributions, and I'm checking the mass-matrix entries at the zero-angle case.

Simulating the full nonlinear dynamics by hand would take hundreds of evaluations, which is too error-prone to be worth it. I'm considering instead whether I can recall a published sign-based heuristic for Acrobot that already solves the task within the step limit.

Next I'm recalling an energy-based swing-up controller for the Acrobot, where torque is pushed toward a target energy and a PD term pulls the second joint back toward zero. With the energy still far below the target, the torque should be dominated by the sign of the second joint's velocity.

I'm considering an energy-based swing-up law where the torque pushes link 2's velocity toward the target energy and a stiffness term pulls the joint back toward zero. Combining the two gives a sign rule on a weighted mix of link 2's velocity and angle, which acts like a spring with negative damping.

I'm thinking about using the action pattern that trained agents show in Acrobot videos, alternating blocks of torque of roughly 4 to 5 steps each, which matches the fast mode's half-period better than the slow one.

I'm now recalling a specific interpretable-RL result where the Acrobot policy is a simple tree on the angular velocities, though I can't pin down which paper or what its root split was.

I'm now checking the sign-of-dt1 torque rule in the linear regime, comparing its response to the sign-of-dt2 rule, since the first link is the one I can observe directly.

Now I'm comparing the transfer functions from torque to each link angle, with the slow and fast modes weighted differently in θ1 and θ2.

Now I'm checking where the slow-mode transfer function crosses zero, which lands at a frequency just below the slow mode's natural frequency. Since the relay switches on the sign of the first link's velocity, I'm looking for where the loop gain turns positive real, which would sustain an oscillation.

I'm checking the sign(dt1) rule against the modes: it pumps the slow mode while damping the fast one, whereas sign(dt2) pumps both. The mixed rule sign(1.79dt1 + dt2) cancels the fast-mode contribution entirely, leaving only the slow-mode pumping. The linear estimate for torque 0.7 comes out around 139 steps.

I'm now testing whether sign(dt1) gives roughly a -100 step outcome at torque 1, and whether the mixed rule sign(dt1 + weighted dt2) could do better by combining the slow-mode pumping with some extra energy from link 2.

I'm checking how the fast mode shapes the motion: link 1 swings one way while the absolute angle of link 2 swings the other, a zigzag. I'm estimating the tip height for that configuration, with the nonlinear terms starting to matter at this amplitude.

I'm comparing a mixed rule, sign(dt1 + c·dt2), against the pure sign(dt1) and sign(dt2) cases, checking how the slow and fast mode residues shift with c. I'm considering whether a rough hand simulation of sign(dt1) would show how the oscillation grows.

I'm checking the energy growth in the nonlinear regime for sign(dt1), where the power input is 0.7·dt2·sign(dt1). Near the slow mode, link 2's absolute angle swings to roughly 3.8 times link 1's, so at larger amplitudes link 2 does most of the work.

I'm checking whether the tip can get high enough: with link 2 pointing straight up and link 1 swung past 90°, the height reaches about 1, but with link 1 at 0.6 rad it's still well below the top. Getting there would mean link 1 has to swing far, so I'm not sure the energy budget gets there, and I'll just go with a best guess for now.

I'm going to try a rough step-by-step simulation of the sign(dt1) policy at a coarse step size, to see how the amplitude grows over the first several dozen steps.

I'm weighing whether sign(dt2) would pump energy fastest, since its power input is larger, though the nonlinear regime makes the linear 139-step estimate unreliable.

Now I'm thinking that once the total energy is well above the threshold, the double pendulum's chaotic motion should reach the target height quickly, and pushing with sign(dt2) keeps adding energy. I still need link 1 displaced past about 60° while link 2 points up, which requires cos θ1 to go negative.

I'm checking whether link 1 can swing far enough past horizontal for the tip to clear the target height, since link 2 has to be straight up for that. I'm also wondering if the energy in link 1 needed to get there is within reach, given its potential energy near 90°.

I'm now recalling that a random policy sometimes finishes Acrobot within 500 steps, while a constant torque never does. I'm checking a sign(dt2) policy next, starting with a rough linear estimate of how the fast mode grows over the first thirty steps.

I'm thinking about how the swing would go once link 2 starts flipping over around step 50 to 60. With sign(dt2) applied, the torque stays in one direction while link 2 keeps rotating, so it just spins faster and the energy goes into its rotation, which doesn't help reach the target. I'm also wondering whether the stiffness term could pull link 2 back and keep it from flipping.

I'm wondering whether sign(dt2) could spin link 2 out of control, which might push me toward sign(dt1) as the safer slow pump. Its linear estimate is roughly 100 to 140 steps, which makes it a reasonable middle ground, and I'm considering a blend like sign(dt1 + c·dt2) with c around 0.5, since that would damp the fast mode while still adding some energy.

I'm noting that with the fast mode damped, any c under about 0.56 gives the same switching as the pure slow pump, so the pumping rate doesn't change. Whether that holds up in the nonlinear regime is the open question, and the linear estimate of roughly 139 steps is the only figure I have so far.

I'm checking the linear model by verifying the inertia terms at zero elbow angle, and they come out consistent with what I had before.

I'm working through the equations of motion, substituting the expression for the first joint's acceleration into the second joint's equation so that the second joint's angular acceleration is isolated.

I'm checking the linear gravity terms and how they shape the slow-mode dynamics. The large inertias make the system sluggish, which explains why Acrobot is hard. With torque 1 the RL baseline gets around -60 to -70, and my linear pumping estimate of about 97 steps suggests a cleverer use of the fast mode could gain some speed.

Working through the timing estimates, a near-optimal policy at torque 0.7 would land somewhere around 85 to 105 steps, so the 100-step target is borderline even for strong policies. I'll aim for the best I can manage rather than a guaranteed result, and look for a design that uses the fast mode more effectively.

I'm considering a policy that mimics near-optimal Acrobot trajectories, where the second link whips back and forth early while the first link's swing builds slowly, then a final phase drives the second link over the top. For a linear system, the time-optimal bang-bang switching depends on a combination of both modes, so I'm weighing a rule like sign(dt1 + c·dt2) with c somewhere around 0.5 to 1.

I'm testing whether a sign(dt2) policy pumps energy in the linear regime, where the fast mode grows but the slow mode barely responds. At around 0.8 rad of fast-mode amplitude, the second link is getting close to flipping over.

I'm considering pumping the slow mode at twice its swing frequency by changing link 2's effective length, the way a gymnast pumps a swing, which the linear model can't capture. That would mean the second joint oscillates around 3.76 rad/s, above the fast mode's frequency, and the power still comes from torque times angular velocity.

I'm considering whether the parametric pumping effect, where energy grows with the square of the amplitude, might combine with the direct pump. I also note that Spong's form, which sets the second joint's angle from the sign of the first joint's velocity, works as a first-harmonic pump that applies power at the extremes of the link-one swing.

I'm weighing whether a nonlinear simulation would be more reliable than my linear estimates. A stepped integrator with a coarse time step could work if it holds up at that resolution.

I'm going to estimate the RK4 cost, which works out to roughly 400 evaluations for 100 steps, and conclude that a full numerical simulation is impractical here. I'm leaning toward a qualitative choice instead. I also have a vague recollection that a policy driven by the second joint's angular velocity, torque following its sign, is a common baseline for Acrobot, though I'm not certain of it.

I'm weighing a pure energy-shaping rule against a combined sign(dt1 + c·dt2), and I'm leaning toward exploiting the slow mode harder by letting link 2 swing more widely, since the nonlinear effect there could add power beyond what the linear estimate predicts.

I'm checking how the static deflection from a constant torque of 0.7 would shape link 2's motion, which comes out to roughly 0.2 to 0.3 rad, so link 2 doesn't swing far from that baseline.

I'm weighing a sign-based controller that resembles Spong's swing-up, with the torque set by a tracking error on the second joint minus a damping term on its velocity. I'm not sure that damping would help pump energy under such weak torque, since the reference does the work rather than the torque directly. I'll set that aside and wonder whether the trained policy's behavior reveals a better structure.

I'm checking the first-layer weights for an obvious sabotage, but the velocity rows and biases look ordinary in size. The last-layer columns are the suspicious part, since logit 1 nearly matches logit 0. Maybe a sign flip in one of the output weight columns is the culprit.

I'm checking whether the network's last-layer weights explain the all-2 output, and wondering if an output column was flipped or whether the trained policy just stays in a region where action 2 wins.

I'm checking whether the network's decision boundary depends mainly on link 2's position. If it flips only when sin(θ2) passes about 0.45, and the weaker torque keeps the deflection near 0.2 to 0.4, the policy never switches away from action 2.

I'm deciding against tuning the network's decision boundary, since I can't evaluate it by hand and the 100-step target is uncertain even with a working policy. I'll design my own controller instead, and I'm about to check whether a sign(dt1 + c·dt2) rule can be reasoned through using the linear model.

I'm estimating how the slow mode's energy grows over time under the linear model, and it comes out short: at about 100 steps the amplitude reaches only around 0.55 rad, well below what a swing-up would need. So a pure slow pump won't get there in time.

I'm checking the fast-mode pump estimate, which gives about 14 J at 10 seconds and 24.5 J by 13 seconds, so energy would build much faster than the slow mode. The catch is that the energy sits in the wrong mode and would need converting, and the link-1 swing would get large.

I'm checking the tip height for the fast-mode case: link 1 at about 73° gives one contribution, and link 2's absolute angle around -1.0 rad gives another, adding up to a negative total that doesn't look like a clean swing-up. The motion seems to zigzag, though nonlinear effects will likely mix the two modes. I'm also considering whether a combined rule like sign(dt1 + dt2) might be a reasonable middle ground.

Checking whether link 1 has to get past horizontal for the tip to reach the target height, which works out to roughly 1.8 to 2.2 rad for θ1 depending on where link 2 sits.

I'm considering an energy-based controller from the literature, where torque is chosen to pump energy into the system as long as it's below the target level, so that the swing-up builds up gradually.

I'm considering a bang-bang version of the energy-pumping law, where torque switches based on the sign of a combined term: a large gain on link 2's velocity scaled by how far the energy is from the target, minus a stiffness term on link 2's angle. That keeps link 2 roughly aligned while energy builds.

I'm considering whether a bang-bang law based on the sign of dθ2 minus a scaled θ2 term could keep the links roughly aligned while energy builds, though I'm not sure about the mode shapes it would produce. I'm inclined to test one candidate on a small nonlinear simulation rather than keep reasoning about it in the abstract.

I'm considering a sign(dt1) pumping rule, which matches how a person would push the lower link in step with the big swing, though 0.7 torque may be too weak for it to work. I want to recheck the linear energy estimate for the slow pump, since the time bound depends on it.

Working through the slow-mode energy gain: each half-cycle adds about 3.9A, which shrinks the amplitude growth per half-cycle to roughly 0.046 rad. Reaching the target energy that way would take around 138 steps, and the large amplitude would push the dynamics into a strongly nonlinear regime where this estimate gets shaky.

Now I'm weighing the time-optimal benchmark for Acrobot with torque 1: a slow pump would need about 97 steps by the linear estimate, while the best known policies seem to finish in roughly 60.

I'm comparing the torque-0.7 estimates: a slow pump would take around 138 steps and a fast-energy pump about 65, so the best policy probably lands near 85. That suggests a policy needs real contributions from the second joint's velocity, not just the first's. I'm wondering whether sign(dt2) pumps energy fastest, though it's unclear whether the system can reach a tip height above 1 before the motion gets too wild.

Now I'm checking whether a mixed rule, sorting torque by the sign of the first joint's velocity plus a scaled second-joint term, could pump both modes at once, and which mode would end up dominating the switching.

I'm weighing whether to pump the fast mode through link 2's relative motion and then transfer that energy into link 1, which means stopping link 2 abruptly at the right moment. I'm also considering a nonlinear simulation of one candidate to check what the linear estimates miss.

I'm going to check whether a sign(dt2) rule can be evaluated with a rough energy estimate. Since that rule never lets energy decrease, I'll see how quickly the energy builds over about 60 to 100 steps and whether that is enough to reach the upright region.

I'm checking the energy level at the upright configuration, which works out to about 39 J above the bottom. The 37 J build-up would put the system close to that level, so a chaotic swing could reach the upright region within a few seconds. The concern is that once link 2 starts spinning, the sign(dt2) rule keeps feeding it energy while link 1 barely moves, so the tip only rises if link 1 swings past horizontal.

I'm considering that link 2 might behave like a flywheel, since its rotational inertia is larger than its point-mass term, so its spin is only loosely tied to link 1. If link 2 starts spinning, the constant torque keeps feeding it energy, and link 1 would feel the reaction torque and the centrifugal effect from the end mass.

I'm checking whether a sign(dt2) rule could spin link 2 up like a flywheel and trap the energy there, so I'm considering an anti-spin term that pulls θ2 back toward zero, possibly switching the torque based on the sign of dθ2 minus a scaled sin θ2.

I'm weighing a sign(dt1 + c·dt2) rule against an anti-spin term, since a pure sign(dt2) rule could trap energy in a flywheel-like spin of link 2. I'm leaning toward just testing a candidate in simulation rather than settling it by reasoning alone.

I'm considering a policy that steers θ2 toward a target of α·sign(dt1), so link 2 swings between ±α at the slow frequency. The transitions happen near link 1's extremes, where dt2 is large, so the torque 0.7 would add roughly 1.4α of energy per half-cycle.

I'm working out the energy budget for the second joint: since each half-cycle gains only about 0.7 times the total travel of θ2, I'd need roughly 35 radians of θ2 travel to reach the target energy, which sets a minimum on how much the second joint has to move within 100 steps.

I'm working out how much θ2 has to travel in total: at least about 35 radians within 100 steps, which means a fairly large average swing speed. Checking the slow and fast mode periods against that budget, the fast mode gives more sweeps and so a better chance of meeting it, though early swings will be smaller.

I'm sketching the fast-mode pumping: each sweep grows the second joint's amplitude by about 0.25 rad, so after roughly 11 sweeps, around 63 steps, the total travel reaches the energy target. To finish within 100 steps, the pumping has to run near the fast frequency, and the energy has to then carry over into the first link's swing.

I'm checking the energy in the fast mode by computing the potential energy for the link-1 and link-2 combined motion, which comes out to about 8.9 times the squared amplitude. The nonlinear behavior at large amplitude, where link 2 flips near π, is still unclear to me.

Accepting a heuristic seems more practical than optimizing this by hand, so I'm weighing a sign(dt2) rule with an anti-spin term against the classic energy-controller form. I'm also revisiting whether the original network might be a decent policy at torque 1 that is only stuck at rest, since its output never switches even though dt2 oscillates, which suggests its decision boundary isn't tied to the sign of dt2 near the fixed point.

Now I'm weighing a switching rule like sign(dt2 − λθ2), a bang-bang law that acts as negative damping with a spring term, and I'm keeping the anti-spin idea in mind as I consider how it would behave near the switching boundary.

I'm trying to recall a known Acrobot heuristic, maybe from the RL Zoo docs, though nothing concrete comes up. Linear policies did well on other continuous-control tasks in the ARS and Rajeswaran work, and a linear argmax over the state features is effectively a sign test on a linear function. That suggests a simple linear switching rule might solve Acrobot well, so I need to work out which linear combination would do it.

I'm settling on a switching function that combines link-1 and link-2 velocities with sine terms, since energy flow depends on how the two links' velocities line up. In the fast mode the velocities run opposite, so the reaction torque pushes link 1 along its own motion, which makes that mode worth checking.

I'm going to test a crude nonlinear simulation of the sign(dt2) rule, using RK2 with a step of 0.2 for about 60 steps once the nonlinearity kicks in.

I'm weighing whether to simulate the sign(dt2) rule by hand, which would mean many careful trig-heavy steps for a single candidate. Since the sign(dt1) pump looks too slow for 100 steps, I'm leaning toward a sign(dt2)-based policy, even though I can't verify its timing without computing it.

I'm checking whether a sign(dt2) rule could make link 2 spin and trap energy, since the fast-mode energy is only around 9 times the squared amplitude and a full flip would need a lot more. A mixed rule, sign(dt1 + c·dt2) with c above about 0.56, might pump both links without that risk.

I'm considering what happens once link 2 flips over its joint under a constant sign(dt2) torque: the spin would keep energy flowing, and the centrifugal term would start pushing link 1 around at the spin frequency.

Now I'm working through how a spinning second link would behave, and whether the centrifugal forcing on the first link stays small because its frequency sits well above link 1's natural frequency. I'm also wondering whether a PD-style switching term on the second joint could keep it from spinning, and I'm estimating the effective inertia of link 2 with link 1 held fixed.

I'm considering a bang-bang switching law on sign(dt2 − λ·sinθ2), where the torque flips when the second joint's velocity crosses a line tied to its angle, so that it brakes as it nears the top. Torque would be positive above that line and negative below it, which should act as damping on the swing.

I'm considering an anti-spin safeguard: when the second joint swings far enough from the vertical, switch to braking the joint by applying torque opposite its velocity, so it can't keep spinning.

I'm now considering an anti-spin safeguard that would switch to braking when the second link swings too far, and I'm wondering whether a mixed rule like sign(dt1 + c·dt2) could pump both links while avoiding runaway spin.

I'm now estimating how the nonlinear slow pump would actually perform, since the bang-bang square wave also nudges the fast mode. Linear analysis gives about 140 steps, and I doubt nonlinearity gets that down by the 1.4x I'd need. I'm also checking whether a slightly larger mixing coefficient, around 0.8, pumps both modes, with the energy split depending on which mode dominates the switching signal.

I'm reasoning that with both modes pumped, the dominant mode keeps winning since the other gains almost nothing on average, so the starting conditions decide which one grows. That doesn't look like a good outcome. I'm also going back to recall typical action patterns from RL-trained Acrobot policies, which seem to switch torque in blocks rather than flip every step.

I'm recalling that Acrobot episodes with an RL agent often show four or five big swings within 70 to 80 steps, which fits a slow-mode pump. That would mean the nonlinear dynamics speed things up beyond my linear estimate of about 97 steps, so with torque 0.7 I'd expect somewhere around 100 to 115 steps.

I'm checking the energy budget: the target is about 24.5 J above the bottom, and I'm questioning whether the slow-mode pumping estimate holds once the bang-bang forcing pushes link 2 into larger swings than the linear model predicts. Comparing the roughly 97-step linear estimate against the 75-ish steps I half-remember from RL agents suggests nonlinear effects might give about a 1.3x speedup, so I'm working out what that implies for torque 0.7.

Now I'm estimating the torque-0.7 case at around 106 steps, which would just miss the 100-step target, so I'm thinking about whether a more powerful mixed policy could do better. I'm going to set up a rough nonlinear simulation with a modest step size to test a candidate, and I'm checking whether I can streamline the dynamics formulas enough to make that tractable.

I'm writing out the equations for the second joint's acceleration, the first joint's acceleration, and the inertia terms, and I'm reconsidering a full simulation since each step is costly by hand. I'll try a simpler check, perhaps a linear analysis of the regime, before deciding on an alternative policy.

I'm considering whether a sign(dt2)-based policy could reach high energy faster, since the fast mode might grow toward the slow frequency and transfer energy through nonlinear coupling. I'm also weighing the risk that a constant torque once link 2 starts spinning could trap energy.

I'm checking whether link 2 spinning would force link 1 hard: the centrifugal-type term scales with the square of the spin rate, so at the moment spin starts it could give link 1 a large oscillating torque near its natural frequency.

I'm checking how the dt2 spin would interact with link 1, and the wrapping term in the overall motion looks small until the angle passes about π/2. So the energy-pumping sign(dt2) idea needs an anti-spin term, and I'm considering a switching function that subtracts a sinθ2 piece from dt2 to keep the second link from looping.

I'm checking whether a stiffness term on the second joint would dominate the switching early on and kill the pumping, so the term should stay small. The anti-spin braking would then need to come from a separate gate based on the cosine of the second angle.

I'm now considering a switching rule that brakes link 2 near its limit, using the sign of its angle to push it back toward alignment, and letting the sign of its velocity drive the torque inside that limit so the swing keeps gaining energy.

I'm checking whether the inside-zone pumping and the wall braking net out to positive energy, and they seem to, since inward motion at the wall gains energy while outward motion loses less. Link 2 then stays bounded, so its energy has to move into link 1 over time. I'm wondering whether that transfer actually happens through the fast-mode coupling, since link 1's swing would come from the fast mode carrying θ1 along with θ2.

I'm noting that the slow mode can only be pumped so fast in the linear picture, since the power into it is capped by the torque times the slow-mode velocity. That makes me doubt that the fast mode, even with a nonlinear transfer, reliably gets the tip up.

I'm noting that even the nonlinear slow-mode transfer can't be counted on to beat the linear pump limit, so the 0.7 torque case probably lands around 100 to 110 steps. Comparing that against RL-style results, I think hitting 100 reliably may not be achievable, and I should aim for the best fraction I can get instead.

Checking the slow-mode energy against the linear model: with amplitudes of about 0.76 rad and 2.1 rad, the potential energy at the extreme comes out to roughly 24.4 J, which matches the 24.5 J target.

I'm checking the nonlinear potential energy at that configuration, which comes out to about 13.6 J, well below the linear estimate, so gravity softens the result. Redoing the pumping budget with the nonlinear shape, I'm working out the energy gained per half-cycle from torque 0.7 over the joint travel.

I'm working out the energy gain per half-cycle, which depends on how the potential energy changes with the swing amplitude. Using the nonlinear form, the shape I assumed never gets the tip above height 1, so I need a different arrangement of the joints. I'm checking the rate of change of the amplitude with respect to each half-cycle to see how quickly it grows.

Now I'm checking how quickly the amplitude grows at each step, and the rate speeds up once the second link nears vertical, since the gravity term weakens and the energy gained per half-cycle starts to rise sharply.

Working through the half-cycle count, the amplitude growth speeds up as link 2 nears vertical, and I estimate roughly 110 steps to reach A≈0.9. Even then the tip only gets to about 0.33, so link 1 needs to go higher than this shape allows, and I expect the torque-0.7 policy to land somewhere past 120 steps.

I'm considering Boone's minimum-time results for the Acrobot as a reference, since a well-tuned energy-based policy might do better than my rough pumping estimates suggest.

I'm weighing whether a quick simulation of a sign(dθ1) pumping policy would be worth the cost, or whether I should just reason from the known heuristics and move on.

I'm switching to absolute angles, with the second link's angle measured from the vertical rather than relative to the first, since its rotational inertia then couples directly into the dynamics.

Switching to absolute angles, I'm now writing the mass matrix with link 2's inertia, and the cross term depends on the cosine of the angle between the links. Gravity acts on each link separately, and the torque pushes the two absolute angles in opposite directions.

Switching to absolute angles, I'm checking the pendulum modes in that frame: the slow mode is mostly link 2 swinging, and the fast mode is mostly link 1 with link 2 counter-swinging.

Switching to absolute angles makes the picture clearer: link 1 is the heavy one, so the fast mode is really link 1 swinging with link 2 counter-swinging, while the slow mode is mostly link 2. Since the torque pushes the two links in opposite directions, its power splits into a term for each link's motion, and the total is just the torque times the change in the relative angle.

I'm seeing that the antiphase motion is what pumps both links at once: the fast mode, with link 2 counter-swinging against link 1, lets the torque add energy to each pendulum together. Checking the tip height for an antiphase extreme, with link 1 at one side and link 2 on the other, the sum of the two downward offsets gives the reach I'd need.

Now I'm checking whether link 2 can go over the top on its own: if it has the energy, it keeps rotating through the top each revolution. For the tip to rise above 1, link 1 has to be high while link 2 sits near vertical. Next I'm working out the energy needed to lift link 1 to 100°.

I'm working out the energy needed for link 2 to clear the top, about 9 J, which brings the total to roughly 26 J. The antiphase motion looks like the efficient pump, since both pendulums gain energy at once when the torque follows the sign of the relative velocity.

I'm checking whether the sign of the second joint's velocity gives a cleaner pump, since it seems to push both links at once. The residues of the two modes are both positive under that choice, so sign(dt2) looks like the policy worth testing.

I'm noting that with link 2 now rotating fully, the relative-angle sign can stay stuck positive, which would leave link 1 unpumped, so I'll switch to driving the torque from link 1's velocity once link 2 has enough energy.

Testing τ = −sign(dt1) as a policy: it pumps the fast mode, which is mostly link 1, and damps the slow mode. Since link 2 moves antiphase in that mode, it gains energy too, so the policy should roughly match sign(dt2) during the pumping phase.

Settling on the policy: torque opposite to link 1's angular velocity, so the reaction pushes link 1 along its own motion, like a motor at the elbow working against link 2's flywheel-like inertia. That's the direct pumping route I was after.

Checking the linear growth rate of the fast mode: about 0.14 rad per half-cycle, and the amplitude needed for link 1 to reach 100° in the antiphase configuration, with link 2 near −79° so the tip sum comes out around zero.

Link 2's own energy, roughly 4.9(1 − cos(0.79·A1)) plus the coupling, would need to reach the 9.8 J needed to clear the top, so I'd have to pump link 2 directly as well. Meanwhile, as link 1 gets near 90° the gravity term saturates and its period stretches out, so the two links drift out of step.

I'm now looking at how the torque gets split between the two links, and whether link 2's energy grows fast enough to carry it over the top. Pumping link 1 directly with the opposite sign of its velocity seems to feed link 2 at the same time, as long as the two are moving in antiphase.

I'm checking the reaction-based pumping idea against the modes: the fast mode looks like the one to excite, but whether it's really dominated by link 1 depends on the absolute-coordinate shapes and the uncoupled frequencies.

Checking whether −sign(dt1) actually suits link 1 better than the slow pump: under that rule the reaction opposes link 1's velocity, so link 1 is damped directly while link 2 gets the pumping, which would explain why link 1 stays low. I'm now testing a constant torque of +0.7 against the same trace to see how far each angle deflects.

Now I'm working out the linear fast-mode pumping rate under the reaction-torque policy, which comes to about 0.141 per half-cycle.

Now I'm estimating how fast link 1's amplitude grows: the fast mode's energy rises roughly with t², so link 1 would reach about 90° near the 60-step mark. Nonlinearity should help the amplitude a bit, though the longer period makes the timing less exact. Link 2 then has to swing up near the top while link 1 is high, which is the harder part.

Next I'm checking whether pumping link 1 alone can bring the tip high enough without relying on link 2. If link 1 reaches about 150°, the tip clears the threshold almost regardless of where link 2 sits, which would take roughly 27 J of energy, or closer to 35 J once link 2's share is counted.

Now I'm checking the power balance: the torque's work goes into link 2 as τ times its relative motion, so the pumping depends on how the two velocities combine in the energy sum.

Now I'm checking how the energy moves between the links: link 1 gains energy from the torque whatever the direction, while the coupling between the links can shift some of it across, and that's why the ratio matters.

I'm considering whether adding a small positive term on link 2's velocity to the sign rule might help, since it would damp the slow mode while still pumping the fast one. In the linear regime the difference looks small, so the real question is how it behaves once link 2 starts flipping relative to link 1.

I'm checking whether keeping the pure −sign(dt1) rule is enough, or whether it needs a tweak near the turning points. I also want to make sure pumping starts right away from the small random initial velocities, and that the policy doesn't run into trouble if link 1 swings all the way over the top.

I'm checking where link 2 ends up when link 1 is near the top, since the tip only clears the threshold if link 2 isn't hanging straight down. Working through the antiphase numbers, the tip height gets well above the line at link 1 = 150°, but is only around 0.29 at 110° and 0.87 at 130°.

I'm estimating how much energy link 2 needs to clear the top in exact antiphase, around 31.8 J total. That gives roughly 74 steps on a linear growth rate, though nonlinear effects could shift the timing.

I'm checking whether link 2 stays in phase with link 1 as the nonlinear softening stretches their periods, since if it drifts, link 2 could start giving back energy instead of absorbing it.

I'm considering a blend of the two signs, something like sign(dt2 − k·dt1), to see whether a weighting k around 3 can damp the slow mode while still pumping the fast one.

I'm checking whether pumping only with the opposite sign of link 1's velocity could stall in the nonlinear regime, like when link 1 is high and moving slowly, and I'm keeping the simple rule in mind.

I'm checking the sign rule against the energy split: the torque acts on the relative angle, so its reaction lands on the two absolute coordinates with opposite signs. Pushing link 1 with −sign(dt1) should drive the fast mode, so I'm verifying that with a linear check.

I'm checking whether the fast mode stays physical in the simulation, since the relative angle would be θ2 = −1.79·θ1. At a θ1 amplitude near 1.75 rad, I need to see whether that relation pushes θ2 past π.

I'm checking whether a small position term could give the switch a bit of phase lead, since the sign flips within each 0.2 s step and costs a little efficiency.

I'm considering a position term to give the switch a slight phase lead, since the zero-order hold delays each switch by about half a step. Adding a term proportional to sin(θ1) would flip the action a bit earlier near the extremes, though it would also shift where the pumping happens.

I'm weighing whether a position term, like k·sin(θ1), would give the switch a phase lead, but it could also create a resting point near zero where the torque just holds the arm in place.

I'm considering a small sin(θ1) term to give the switch a slight lead, since the half-step hold delays each flip by about 0.1 s. With a modest coefficient of 0.5, the extra term should centre the switching better without creating a stuck point.

I'm settling on the switching term as a sign rule on the first joint's velocity, with a small sine-of-angle lead so the torque flips slightly before the turning points, where the gravity-driven deceleration is roughly proportional to sin(θ1).

I'm checking the switching term across the full cycle: as the arm swings back from the top, the sign of the combined term stays on the side that keeps pushing link 1 in the right direction, and the early switch near the extremes still holds after the bottom.

I'm settling on a position-lead coefficient near 0.6, since the decel near an extreme scales roughly with sin(θ1), so the early switch should line up with the zero-order hold. I'm also checking the timing: the decision is fixed at the start of each 0.2 s step, so the extreme can land anywhere inside that window.

Now I'm checking the timing of the switch: the action is held for 0.2 s, so the late switch averages about 0.1 s, and a lead of the same size should center the error. I'm settling on implementing the switching unit in the first hidden layer with a strong gain on the negative first-joint velocity and a sine-of-angle lead term.

I'm wiring up the first hidden unit so it takes the sign of the switching term, with zero weights on the other inputs and a strong gain on the velocity and lead parts. The next layer sharpens that into a clean on/off, and I'm working out how the output weights should map it onto the two action logits.

I'm comparing two ways to write the switching weights: either zero out 63 rows of the output layer, or give the unit a large weight that dominates the other contributions. The dominant-weight option looks fine as long as the hidden signal is large enough, though small switching errors could still let the other rows interfere.

I'm deciding to zero out the other output-layer rows rather than rely on the dominant weight, since that keeps the switching clean, and I'll write out all 64 rows plus the biases.

Instead of zeroing out the whole first column of the second layer, I'm considering making the weight from the switching unit very large, so it dominates whatever the other hidden units contribute. The leftover noise could still shift the threshold slightly, so I need to check whether that's acceptable.

I'm settling the zeroing question: I'll just write out the zero edits explicitly for every input row of that unit, with no shortcut through a large dominant weight.

I'm checking the fast-mode sign once more: applying a positive torque drives link 1 negative, so to pump it the torque should be −sign(dt1), which makes the energy injection positive in that mode. The slow mode still gets damped by this, and I need to keep that in mind for the final target.

I'm checking whether the fast mode's relative angle stays physical: at a link 1 amplitude of about 1.2 rad, the link 2 absolute angle comes out near −0.95, so it doesn't flail. I'm also noting that as link 1's swing grows, its frequency drops toward link 2's, which could set up an energy exchange between the two links.

I'm checking the timing again: the decision is made from the current state and held for 0.2 s, so the switch lands somewhere inside that window, and I'm weighing whether the lead should account for that.

I'm working out why the network always picks action 2: its output weights make logit 2 sit above the others regardless of state, so the policy is effectively one-dimensional. Its first-layer velocity weights are small, so the hidden activations barely move, and the bias gap keeps logit 2 on top. A constant positive torque would just push the arm to a fixed resting angle.

Writing the weight edits for the switching unit now...

Checking the edit list: the wiring with the dominant gain sends a strong negative signal when the first joint moves positive, so action 0 fires, which is the pumping direction.

