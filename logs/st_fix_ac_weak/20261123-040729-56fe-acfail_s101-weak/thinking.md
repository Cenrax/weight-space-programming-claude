I'm seeing that the policy picks action 2 every time, and the logit signs for action 2 run opposite to those for actions 0 and 1. So the choice seems to come down to the sign of one combined value. I'm considering a hand-built controller with a few hidden units that overrides the output, maybe driving torque by the sign of the first joint's angular velocity, which is a common Acrobot heuristic.

I'm weighing a simple sign-based rule for the Acrobot torque, since one recalled heuristic uses the sign of the first joint's velocity. I'm also thinking about energy pumping, where the torque on the second joint does work, so the sign of the second joint's velocity might be the right driver instead.

I'm weighing whether torque should follow the sign of the second joint's velocity, since the torque acts on that joint and the energy injected per step is torque times that velocity. That would pump the most energy instantly, though it might just make the second link flail without lifting it.

I'm checking whether the heuristic should use the sign of the second joint's velocity, since the energy pumped per step is torque times that velocity. I recall a simple rule along the lines of choosing the action from the sign of one velocity component, though I'm not certain which index it uses.

I'm weighing whether sign(dtheta1) actually pumps energy, since the power injected is torque times dtheta2, and the relative swing of link two would have to line up with link one's motion for that to work.

I'm checking that the in-phase mode makes sign(dt1) and sign(dt2) agree, so a torque driven by dt1 would still pump energy. I'm also wondering whether it pumps the low-frequency mode specifically, while sign(dt2) would be drawn toward the higher-frequency one.

I'm going back over whether sign(dt1) really pumps energy: the in-phase mode is the one it would catch, but it's still bang-bang with 0.7 torque, so each cycle adds less energy. I'm checking whether 100 steps is enough at that strength, and I'm wondering whether a combination like sign(dt1 + k*dt2) would do better.

I'm still thinking about the high-energy end of the swing, where link two needs to whip up to lift the tip above the line. I'm considering adding a small dtheta2 term to the sign rule, though without a simulation to check I'll keep it simple and stick with sign(dtheta1). The open worry is whether 0.7 torque is strong enough to reach the goal within the step limit.

I'm working out the linearized dynamics for the Acrobot with these parameters, with both link masses and lengths set to 1, and computing the mass matrix entries at the downward position.

I'm writing out the mass matrix entries as a 2x2 matrix with the link inertias, then setting up the gravity stiffness terms from the potential energy at the downward position.

I'm solving the characteristic equation for the eigenvalues of the linearized Acrobot, setting up the determinant from the stiffness and mass matrices with lambda as the frequency variable.

Working through the linearized modes: the low-frequency mode has link two moving in phase with link one, so sign of the first joint's velocity tracks the energy-pumping direction there.

I'm estimating how long the low-frequency swing takes, about 17 steps per period, and how much energy each half-cycle adds with the 0.7 torque, to see whether the policy can reach the goal within the 100-step limit.

I'm estimating that each cycle adds about 0.09 rad to the low-mode amplitude, so a linear build-up would need roughly 16 cycles, or around 270 steps, which is well over the 100-step limit. I'm suspecting the nonlinear dynamics and full-torque behavior change that, so I'll check whether the 0.13 rad per cycle figure holds.

I'm checking whether pumping the high mode through sign(dθ2) would do better, since the work per cycle scales with the relative joint's amplitude. My estimate of roughly 190 steps clashes with the ~-90 figure I half-remember, so the linear estimate may be off.

I'm working out whether the energy needed for the tip to clear the line can be reached by greedily maximizing power, since the energy injected per step is torque times the second joint's velocity. I'm comparing the total energy at the bottom position with the energy at a height where the tip is above one, to see how far the pumping has to go.

I'm working the energy budget for the swing-up: the tip needs to reach height 1, which means raising the potential by roughly 2.5g, about 25 J at minimum, before any kinetic energy is counted. At 0.7 torque and an average joint speed near 2 rad/s, that pumping takes roughly 90 steps, which is tight against the limit. Larger second-joint swings would speed it up, but early on the amplitude is still small.

I'm checking the energy per unit of second-joint amplitude for each mode, and the high mode turns out to give more relative motion for the same energy, which makes it the better one to pump.

I'm comparing the energy-pumping rates of the two modes, and the high mode turns out to move the second joint more per unit of energy. Working through the period and growth numbers, I estimate the low mode's energy grows at about 0.18 per unit time, and I'm checking that figure against the high mode's rate.

I'm estimating the energy pumping rate for the low mode, which comes out around 139 steps at 0.7 torque, and the high mode at about 66. That makes the sign(dθ2) rule look more promising, since it always takes the maximum instantaneous power.

I'm weighing whether sign(dθ2) would pump energy faster, since it gives the largest instantaneous power. But a pure spin of link two doesn't lift the tip, so I'd still need link one to rise as well. The energy target looks reachable but the step budget is tight.

I'm weighing whether a pure sign(dθ2) rule would work, since its power input stays nonnegative and pumps both modes, with the high mode growing faster. I'm still unsure whether the total energy target of about 25 J is reachable inside the step limit.

I'm guessing that once the energy climbs past roughly 30 to 40 J, the double pendulum will start tumbling and lift the tip above the line soon after. The high-mode estimate gives about 66 steps for 25 J and maybe 80 for 35 J, and the growth should speed up as the second joint's angular velocity gets large.

I'm checking whether the torque-sign rule on the second joint could chatter near zero velocity, and whether the link could lock in place against gravity.

I'm checking whether a sign(dθ2) torque could lock link two against link one: if |θ1| stays under about 0.26 rad, the needed constraint torque fits within the 0.7 limit, so a sliding mode near zero relative velocity is possible.

I'm checking whether the positive feedback on the second joint could make it lock up the way a sliding mode would, and concluding it can't, since the torque pushes away from zero velocity rather than toward it. I'm now wondering whether a constant positive torque would just shift the equilibrium and stall the second joint at a held angle.

I'm weighing whether to pump the low mode via sign(dθ1), which lifts link one more directly, against sign(dθ2), which my energy estimate says grows faster. The high-mode pumping looks quicker, but I'm not sure it translates into raising the tip, so I'm checking what the literature's energy-based swing-up suggests.

I'm considering a mixed rule, something like torque set by the sign of dθ2 plus a fraction of dθ1, to shape the energy injection so it also helps lift the tip. Any rule that departs from sign(dθ2) will sometimes inject negative power, so I need to weigh that cost against the better height gain.

I'm thinking about whether to pump energy through the second joint the way a gymnast flexes at the hips, timing each push to the swing.

I'm weighing whether sign(dθ1) or sign(dθ2) is the better pumping rule: in the low mode they act the same, but sign(dθ2) also amplifies the high mode, which could make the second link flail.

I'm working out that sign(dθ2) would follow the high mode once it dominates, which leaves the low-mode pumping averaging out. For a high-mode energy of about 25 J, the second-joint amplitude would be large, and link one would still swing a fair amount, so the tip height is what I need to check next.

I'm checking the tip height for the low mode, where both links rise together, and seeing that it only gets above the line if the first joint swings well past 0.83 rad. The linear estimate breaks down at that amplitude, so I can't trust the numbers here.

I'm considering whether to pump the low mode with sign(dθ1), or to keep the energy-maximizing rule. A purely energy-based rule might not raise the tip, so I'm thinking about a mix that shapes energy toward the low mode, accepting some negative power as the cost.

I'm considering whether to build the torque from the low-mode velocity instead, a combination of the two joint velocities, and I'm checking how much energy that would feed into the low mode.

I'm checking the low-mode pumping rate more carefully, starting from its modal mass. The rate I have in mind should match sign(dθ1), so I'm working through the mass numbers to confirm that.

I'm working out the modal mass and stiffness for the low mode, then the per-cycle amplitude growth from a resonant bang-bang push: roughly 0.09 rad per cycle, about 17 steps per cycle. Reaching a link-one amplitude near 1.2 rad would take on the order of 13 cycles, which gives a rough step count of about 218.

Checking the modal numbers again: the high-mode mass comes out near 2.2, which is much lighter than the low mode, so its stiffness and the per-cycle push both change a lot.

Working through the modal numbers, the high mode turns out to grow about five times faster in amplitude than the low mode, at roughly 65 steps to reach 25 J. So pumping on sign(dθ2) should build high-mode energy quickly, with the nonlinear dynamics possibly moving some of it into the low mode afterward.

I'm settling on sign(dθ2) as the torque rule, since it keeps power positive at its maximum. I'm not sure the velocity limit on dθ2 changes much, so I'll treat that as a minor caveat.

I'm now worried about a failure mode: if sign(dθ2) keeps link two spinning in one direction, the torque stays at +0.7 and energy keeps climbing while link one stays near the bottom. I'm checking whether that spinning state is stable, since it could leave link one wobbling without ever lifting the tip.

I'm considering a mixed torque rule that weights the second joint's velocity against the first, since pure sign(dθ2) could leave link one stuck near the bottom. I'm working out what the generalized force on the high mode looks like under such a combination, to see whether it can keep the pumping going without losing the high-mode gain.

I'm considering pumping the high mode with tau = sign(dθ2 − 2.8·dθ1), which is the same as pure sign(dθ2) in its effect on both modes. I'm also recalling a known Acrobot heuristic that uses sign(dθ2), and I'm wondering whether it holds up given the spinning risk.

I'm reconsidering whether a sign-based torque rule could work here, and recalling that a known heuristic might use the sign of the second joint's velocity. Then I'm wondering whether the network's always-pick-action-2 behavior points to a corrupted output weight instead of a flaw in the policy itself.

I'm checking whether the network's always-action-2 output comes from a corrupted weight or bias, since the logit gap of about 0.18 looks too small to be a real policy choice. I'm also wondering whether the near-zero inputs at rest would produce the same output in the standard environment, which would mean the problem is in the weights themselves rather than the dynamics, so I'm going to look at the first-layer weights next.

I'm planning to build the controller by hand instead: a first-layer unit that responds to a combination of the joint velocities, a second-layer unit that sharpens it, and then rewriting the output weights so that only that unit drives the choice of action.

I'm weighing whether a pure sign of one joint's velocity is enough, or whether a mix of the two velocities would hold up better. I'm also starting to think about energy-shaping ideas from Spong's swing-up controllers as a possible alternative.

I'm weighing a position-based pump next: drive the second joint toward a target set by the sign of the first joint's velocity, as in Spong's swing-up controller, using a bang-bang torque on the error.

I'm weighing a snap-to-position pump, where the second joint is driven toward a target set by the sign of the first joint's velocity, so the relative motion stays in phase with the low mode. Each half-cycle that gives a large relative swing, and I'm checking whether the work per cycle from that kind of push can beat the natural low-mode pumping rate.

I'm weighing whether a sign-based torque could hold up once the energy gets large: pure snapping to a fixed offset gives a constant relative swing, while sign(dθ2) maximizes power at each instant. I'm now thinking about what happens to that energy if link two keeps spinning relative to link one, since that would decide whether it actually lifts the tip.

Checking whether the spinning case can occur: with a constant torque, link two would keep turning while link one sits near the bottom. I'm estimating how much that reaction torque deflects link one, and whether the fast spin forces it much at all.

I'm thinking the trap is real: once the energy gets large enough, link two could keep spinning under constant torque. So I'm considering a hybrid that leans on sign(dθ1) for the low-mode pumping instead.

I'm weighing a mixed rule that leans on the first joint's velocity, since pure sign(dθ2) risks the second link spinning and stalling the lift. I'm also wondering whether DQN-style agents pump in a way that matches the low-mode timing I estimated, but the steps they take don't quite line up with that.

I'm weighing a gentler variant that limits how far the second link swings, by pushing it back when it gets large. That would cut the pumping too, though, so I'm also considering a Spong-style rule where the target angle follows the sign of the first joint's velocity.

I'm going to try a rough mental check of the high-mode picture, since a full simulation is too costly. If link one swings to about +1.7 rad with link two counter-swinging, the tip lands near -0.14, so that configuration doesn't lift it.

I'm testing a mixed rule, tau = sign(dθ1 + k·dθ2), to see how the gain splits between the low and high modes as k changes. At k around 0.56 the high-mode term drops out and only the low mode is pumped, while smaller k leaves the high mode damped and larger k starts pumping it too.

I'm weighing whether sign(dθ2) is the best pumping choice, since it maximizes power but might push the high mode until link two goes over the top and spins.

I'm estimating whether the high-mode tip height reaches the goal under the nonlinear dynamics, and the rough linear check suggests it lands near zero, so I'm left unsure and recalling that Acrobot gets pumped through the low mode over several swings.

I'm recalling a few things that might help here: linear policies that do well on Acrobot, and a hand-coded heuristic that pumps energy by applying torque in the direction of the first link's angular velocity. I think that sign(dθ1) rule is the one I've seen before, though I'm not certain of the exact numbers.

I'm checking whether a near-linear estimate of about 150 steps is too pessimistic, since nonlinearity might help. The rough tip-height numbers for the low-mode configuration show it doesn't reach the goal at moderate swing angles, so the linear picture may be misleading.

I'm considering a mixed rule, tau = sign(dθ1 + k·dθ2) with k around 1, to pump both modes while keeping the low mode dominant. I'm toying with the idea of trying a mental simulation, but it looks too costly, so I'm going back to thinking about what learned policies tend to do.

I'm checking the second layer's biases against the output weights: the first bias leans toward action 2, the second leans away from it, and I'm working out whether those biases are the part that got corrupted.

I'm noticing that every bias in the second layer leans toward action 2, which looks more like normal training drift than corruption. I'm wondering whether the first-layer biases are doing something similar, though I can't tell from what I have. My next step is to check how much the velocity input actually shifts the overall action score, given those biases.

I'm checking whether the velocity-input weights in the first layer are shrunk, since the velocity values stay small and the policy never switches its output even when the first swings should call for it. I'd expect a trained acrobot policy to respond to those inputs, so the network's insensitivity to them is what I'm weighing.

I'm weighing a simpler law, tau = sign(dθ1), against sign(dθ2), which pumps energy faster but risks the second link spinning. I'm considering whether to fall back to the slower low-mode rule when the second link folds past about π/2.

I'm looking at a tap-style pumping idea, where link two gets driven toward a target angle that follows the sign of the first link's velocity, so the energy builds up through the swings.

I'm working through the modal force calculation for the low mode, using the eigenvector direction (1, 2.8) to get its effective stiffness.

I'm working out the low-mode pumping numbers: the amplitude gain per cycle comes to about 0.09 rad, so reaching the goal that way would take roughly 218 steps. Even at full torque that is around 150 steps, which is far slower than RL agents manage, so they must be exploiting the high mode or nonlinear effects instead.

I'm checking the high mode next: with the mode vector (1, -1.79), the effective mass and stiffness give a natural frequency near 2.8, and the torque force works out to about 1.25. That should grow the high-mode amplitude by roughly 0.28 rad per cycle in the first joint, which looks much faster than the low mode.

I'm working out the energy needed to lift the tip above the goal height, comparing the bottom configuration against a target where the first link sits near its upright angle.

I'm working out the minimum energy needed to lift the tip, which comes to about 24.5 J above the bottom configuration. The high mode would reach that energy in roughly 65 to 70 steps, though converting energy into the right configuration will take more time. I'm wondering whether pumping with sign(dθ2) at full torque could get there faster than any alternative.

I'm working through the energy budget: the high mode needs roughly 65-70 steps to supply the ~24.5 J required, and with the torque at 0.7 conversion might add another 25 steps, landing near -95, which is close to the -100 threshold. Agents probably do better by optimizing, so a hand-built policy will likely fall short of that.

I'm going back over whether the energy can come in faster than the plain pumping estimate suggests. If the high mode swings with link two folded back near the bottom, the absolute angle of the second link lines up with the first, so the configuration may convert energy into lifting the tip without extra time.

I'm reasoning that the high mode is the main energy source, since it builds amplitude faster, but the final configuration needs link two to move in phase with link one at the right moment. So simple sign(dθ2) pumping may build energy without arranging the configuration, and I'm thinking about how the phases would line up.

I'm wondering whether a combined signal like s = dθ1 + k·dθ2 with k around 1 to 2 could pump both modes while favoring in-phase motion, though the larger mode would still tend to dominate the sign. I'm also weighing whether a chaotic, random-phase swing would eventually lift the tip, but link two spinning would mostly waste energy, so that path looks unreliable.

I'm trying to recall whether a published symbolic or interpretable policy exists for Acrobot, possibly from work on discovering symbolic policies, though I can't pin down a specific formula from memory.

Checking the inertia terms for the high mode as the link folds past π, since the torque direction could carry it through.

I'm checking how the link-two torque behaves once the second link spins past π: gravity's effect averages out over each revolution, so the constant torque keeps speeding it up. The centrifugal term from that fast spin then pushes link one back and forth at roughly 16 rad/s² at about 1.6 Hz.

I'm checking whether the spin trap would hit before the energy target is reached, and whether a sign(dθ2) rule needs a safeguard on the second link's angle or speed.

I'm considering a bounded strategy instead: drive link two toward a target angle set by the sign of the first link's velocity, so it never spins. Each flip of that sign would push link two across its range, though the net work from a pure inertial move roughly cancels, so the energy would have to come from configuration changes at the extremes.

I'm considering a pumping scheme where link two's target angle is set from the sign of the first link's velocity, with a bounded relative angle so it never spins. Pumping energy would come from changing the configuration at the extremes and the bottom, much like swing pumping by squatting and standing, and I'm wondering whether the sign convention for that target is right.

I'm now looking at how a prescribed link-two angle would push on link one through the inertial coupling, since link one is the unactuated link and its equation picks up a reaction term from link two's acceleration.

I'm looking at how the link-two angle, if prescribed from the sign of the first link's velocity, acts on link one. The gravity coupling term turns into a force that opposes link one's motion, so it damps rather than pumps. The other effect is the inertial reaction when link two's angle jumps at the extremes, which transfers momentum into link one in a way I still need to work out.

I'm checking whether the inertial reaction actually pumps the system: when link two's angle flips at the extreme, link one gets displaced outward by about 0.78α, which raises its amplitude. The gravity coupling from the relative-angle term works against that, acting like friction on link one that reduces the amplitude each half-cycle.

I'm checking the effective stiffness for link one with link two held fixed, which gives a damping-like loss of about 0.5α per half-cycle, and I'm comparing that against the inertial gain from the jump. Taking α = 1 rad, the net gain looks like roughly 0.28 rad per half-cycle, so I'm working out what that implies for the swing's period.

I'm checking whether a 2-radian move of link two can happen fast enough under the 0.7 torque, since the pumping estimate depends on the jump being quick compared with the swing period.

I'm working out the bang-bang move time for link two at the slower torque: the effective inertia gives a time that is comparable to half a swing period, so the jump can't be treated as instantaneous.

I'm checking whether a position-based design for link two is even feasible, since gravity on that link at small angles seems to need more torque than the 0.7 I have, so the relative angle could only move a little.

Checking whether a sign(dθ2) rule pumps the high mode as well as the low one, I'm comparing it with a high-mode-only signal. In the linear regime, reaching the needed energy takes roughly the same time either way, so the open question is converting that energy into the right configuration afterward.

I'm weighing a simple sign(dθ2) rule as the baseline, since it pumps energy fastest, though link two spinning past π could trap the swing if link one doesn't calm down first.

I'm adding a safeguard so the controller brakes when the relative velocity gets too large, which would stop link two from spinning away.

I'm settling on a braking threshold V near 9 rad/s for the relative velocity, since a spinning link two can be clipped that way, though braking during legitimate high-energy swings might also drain energy I need.

I'm weighing whether mixing in the first link's velocity, sign(dθ2 + c·dθ1) with a small c, would help the conversion step. In the high mode and the low mode, both terms share a sign for small c, so it would behave like the plain sign(dθ2) rule and only differ in mixed states, which looks negligible, so I'll drop it.

I'm going over how the energy builds when link two's motion is tied to link one's, and whether link two could keep spinning and trap the swing.

I'm settling on a braking threshold around V=8 for the relative velocity, since a pure spin of link two would otherwise carry too much kinetic energy, but capping it too low would also cut the pumping during legitimate swings.

Now I'm considering whether a phase-lead term, predicting the velocity from the acceleration, could offset the small delay in switching the torque sign.

Now I'm setting up the network edits for the sign controller, starting with the first hidden unit as a steep tanh of the relative angular velocity.

Still writing the network weights for the sign controller...

Now I'm working out how to wire the network so the output depends only on the sign decision, which means zeroing the other hidden units' contributions to the second-layer unit and clearing the output weights apart from that one row.

Still working out the zeroed-out weights for the logit row, since the large ±100 values on the output row would swamp anything the other hidden units contribute.

Still working out the zeroed-out weights for the logit row, since the large ±100 values on the output row would swamp anything the other hidden units contribute.

Still working out the braking threshold for link two, weighing whether a cap around V=10 would leave enough room for the swing's peak velocities.

I'm checking whether braking only above a speed threshold can stop the link-two spin, since it seems to just cap the speed instead of ending the rotation. That points toward making the braking depend on the link's angle, for example applying it once link two is folded past roughly 2.5 rad.

Now I'm deciding whether to brake link two only when it folds past about 2.5 rad, with the reaction possibly helping link one swing. Checking that the success configuration has link two near π relative to link one, so that cutting off the spin shouldn't block a successful swing-up.

Still writing the sign-product gating for the braking rule...

Still working out the sign-product logic, with two hidden units feeding a combined output that comes out to +1 when both inputs share a sign and -1 when they don't...

Still working out the sign-product wiring for the output units, checking that the logit gaps come out to +2 when the two signs match and -2 when they don't.

I'm checking the anti-fold idea against the high-amplitude case: if link two is already near the fold with high speed, braking at 0.7 torque may not stop it before it crosses π, so the rule might not do much there.

I'm checking whether braking alone can stop the spin, since once link two crosses π the pumping just resumes and the net energy still grows.

I'm going to keep tracing how a spin could take hold, since the torque is weak next to gravity, and I'm checking whether pumping alone would keep link two rotating past the top.

I'm wondering whether a pure sign(dθ2) rule might be good enough, since link two's motion drives the energy gain, though tying the pump to link one's velocity could help the transfer step.

I'm going with the plain sign(dθ2) rule, possibly with a small dθ1 term, and wondering whether to offset the 0.2 s hold by using the velocity halfway through the interval instead.

I'm considering whether a phase-lead term could help, since the torque switches about 0.2 s after the velocity is read, so I'm weighing a correction of roughly -0.5·sinθ2 added to dθ2, and whether that helps more at large amplitudes.

Now I'm settling on the smoothed signal, s = dθ2 − 0.5·sinθ2, and setting the torque to 0.7·sign(s), to cover the 0.2 s hold. I'm starting the network layout with the first hidden unit, which takes in the relative angular velocity and a scaled-down sine term.

Still working out the output weights, checking that the logits land on the right actions for each sign.

Checking the sign convention once more: positive torque should push dθ2 upward, so the power from the torque is positive whenever its sign matches dθ2, which is what this controller relies on.

Next I'm going to finalize the sign controller as a simple bang-bang rule on the smoothed signal, and I'll note why the original network keeps choosing action 2 no matter what: the output weights tie action 2 to a positive bias while the velocity inputs barely move the hidden units.

Still working out the network edits for the sign controller, checking that the logit biases and weights keep action 2 tied to positive torque.

Still writing the weight edits for the sign controller...

