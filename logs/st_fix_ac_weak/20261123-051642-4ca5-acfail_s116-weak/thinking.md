I'm working out why the network always picks action 2: the weights on hidden unit h2 push its logit up relative to action 0, and the bias for action 2 also sits above the others. Since action 1's logit stays nearly equal to action 0's, it never wins.

I'm weighing a simple heuristic for the Acrobot controller, like applying torque based on the sign of the first joint's angular velocity, since that kind of rule is often reported to work reasonably well. Pumping energy into the system makes sense, but driving the second joint naively could just make it spin, so I need a rule that swings the whole arm instead.

I'm reasoning through the Acrobot torque problem from the physics side now. Applying torque to the second joint only changes the energy through the relative motion there, so pumping energy works only if the torque lines up with that motion. Picking the sign from the first joint's velocity is a simpler heuristic, but I can't check how it behaves without simulating it.

I'm checking whether the "sign of dθ1" heuristic holds up, since in the lower mode of the double pendulum the relative θ2 moves in phase with θ1, so pushing with that sign should pump energy. Applying torque also kicks the first joint the other way, which could make the link fold, but I still think the heuristic is widely reported to work in practice.

I'm checking whether a rule based on the sign of the second joint's velocity could work instead, since the current policy just keeps pushing positive and the second joint stays biased that way. With torque at 0.7, I'm not sure the energy pumping fast enough to finish within about 100 steps, though optimizing the rule may help. Choosing the torque to match the sign of the second joint's velocity would maximize the energy gained at each step, which is appealing, though I still need to check how far the energy has to rise to reach the target height.

I'm checking whether energy actually flows into the system as the second link spins, since the tip only rises past the target if the first joint swings up a lot. With θ1 near zero, the tip height can't reach the goal by spinning the second link alone, so the first joint has to build up a real swing.

I'm checking the sign logic again: positive torque on the second joint pushes the first link backward, yet in the low mode the relative angle moves in phase with the first joint, so the energy still flows in the right direction. Choosing the torque from the second joint's velocity would maximize power at every step, but I'm not sure it stays clear of the high mode where the links move against each other.

I'm checking which mode the sign(dθ2) rule would favor, since dθ2 is large in the high mode and that could pump the flailing motion instead of lifting the tip. By contrast, sign(dθ1) keeps the two links in phase in the low mode and opposes them in the high mode, so it seems to damp the flailing.

I'm now recalling a reported Acrobot rule that picks the action from the sign of the first joint's angular velocity, and I'm wondering whether its reported return around -80 to -90 is accurate. I'm also trying to work out the physics at large amplitude, where the swing-up needs both enough energy and the right configuration to lift the tip.

I'm working out the energy needed to lift the tip, using the link masses and lengths to set the potential-energy baseline for the swing-up.

I'm working out the energy budget: the swing-up needs about 24.5 units gained, and over 20 seconds that means an average relative joint speed near 1.75 rad/s. With the torque at 0.7, sign(dθ1) would pump less power than sign(dθ2), so the real question is how to shape the rule.

I'm considering a combined signal like sign(dθ1 + k·dθ2), but the more promising route seems to be a Spong-style swing-up: drive θ2 toward a target proportional to arctan(dθ1) with a PD term, and discretize that into bang-bang actions.

I'm settling on a feedback law shaped like a saturated PD term: a scaled velocity signal minus a restoring term on the second joint's angle and velocity, which keeps link 2 from flailing while still pumping energy in the low mode.

I'm weighing a Spong-style swing-up, where the second joint is driven toward a target that saturates with the first joint's velocity, adding a restoring term on the second joint's angle and velocity. With torque this small the tracking won't be exact, so it'll mostly act as bang-bang control, and I'm still working out the gains from a rough linearized estimate.

I'm linearizing the system around the hanging position to get the mass matrix entries: d1 comes out to 4.5 and d2 to 1.75, with the matrix built from those and the second link's inertia.

I'm setting up the eigenvalue condition for the linearized system, with the stiffness matrix scaled by gravity and the mass matrix from the earlier entries.

I'm solving the characteristic equation for the linearized Acrobot, which gives two eigenvalues, and taking the square root of the first one to get its natural frequency, about 1.88 rad/s.

I'm computing the eigenfrequencies of the linearized system, getting about 16.7 and 11 steps per period. For the low mode, the relative second-joint angle comes out to about 2.8 times the first-joint angle, which is a useful number for shaping the controller.

Now I'm computing the modal masses and force coupling for the two eigenmodes of the linearized Acrobot, checking how strongly the input reaches each one.

Now I'm checking how the torque's power splits between the two modes: dθ1 is a mix of both, so sign(dθ1) feeds the high mode with the larger coupling, roughly -1.2 per unit, which looks like it would pump the flailing motion.

I'm comparing the modal coupling for the two eigenmodes, and the result is that sign(dθ2) pumps energy into both modes, mostly the high one, so it's a poor choice. I'm now considering a rule based on the low-mode velocity projection instead, since that's the mode I want to drive.

I'm turning the modal coordinates into velocity terms: the low-mode velocity is 1.92 times dθ1 plus 1.07 times dθ2, and the high-mode velocity is 0.92 times dθ1 minus 0.33 times dθ2. I'm checking that dθ1 alone drives the low mode at about 1.92 and the high mode at about 0.92.

I'm checking which sign combination of the two modal velocities would pump the low mode while damping the high one. A rule of the form sign(a·η̇1 + b·η̇2) with both weights positive fits that goal, and sign(dθ1) is close to it, though it leans more toward the high mode than I'd like. I'm about to work out the low-mode power from the torque magnitude of 0.7.

I'm estimating how long the low-mode energy pumping would take: with torque 0.7 and the modal coupling, the energy grows roughly as the square root of the energy, which puts the swing-up near 137 steps, too slow for the 100-step limit. I'm wondering whether the stiff linear-model estimate still holds once the motion goes nonlinear at large amplitude.

I'm estimating the pace of energy pumping with the 0.7 torque: roughly 137 steps, which is too slow for the 100-step limit, though a full-torque version would land near 96. I'm wondering whether the nonlinear behavior at large amplitude changes that estimate, and whether a policy can still meet the 100-step target at this torque.

I'm checking whether the energy needed for the swing-up could be lower than 24.5, by looking at the minimum potential energy for the tip to reach height 1 and seeing how that bounds the target.

I'm checking that the energy needed for the swing-up is at least 24.5, since the tip reaching height 1 requires that much above the hanging position. If the torque is bang-bang and fully aligned, pumping only the low mode would take too long at 0.7, but feeding in some high-mode energy might speed things up, even though that energy doesn't directly lift the tip.

I'm now trying to estimate whether a sign-based heuristic like sign(dθ2) could speed up the swing-up, though it isn't clear it would help overall. I'm still unsure what typical heuristic scores look like on Acrobot, so I can't yet tell whether something near -90 is realistic at this torque.

I'm now considering a greedy sign(dθ2) rule as a relay feedback loop, where the torque flips with the sign of the relative velocity and tends to settle into an oscillation at the system's resonant frequency.

I'm weighing whether mixing the two joint velocities into the switching rule could beat sign(dθ1), since the high mode seems to dominate the relay oscillation and might speed up the energy buildup, though I can't verify that without simulating.

I'm checking the energy estimate for the 0.7 torque by using the mean absolute low-mode velocity, which gives about 0.18 per step growth in sqrt-energy and roughly 138 steps to reach the swing-up energy, with full torque bringing it near 96.

Now I'm checking whether a greedy max-power rule, with torque aligned to the high-mode velocity, could reach the swing-up energy in roughly 66 steps, about twice as fast as pumping the low mode alone, though the energy would then sit mostly in the high mode.

I'm considering a compromise: the high mode would whirl link 2 around while link 1 moves only a little, and with that much energy the tip could clear height 1 only if link 1 also swings up, so a rule that pumps both modes might still reach the target.

Now I'm wondering whether a feedback rule mixing both joint velocities, something like the sign of dθ2 plus a scaled dθ1, would do better than either term alone, and I'm thinking through how trained policies tend to behave on this task.

I'm checking the relay's effect on each mode: the torque sign is set by the combined velocity, so each mode gets negative damping scaled by its coupling squared, which makes the high mode grow about 4.4 times faster than the low one.

I'm estimating the amplitudes the high mode reaches after about 40 steps: roughly 1.8 rad on link 2 and 1.0 rad on link 1. That is already past the linear range, so the numbers are only rough. Link 1 swings widely while link 2's absolute angle stays near hanging, which makes the high-mode route look less useful for lifting the tip.

I'm checking how the high mode looks in absolute coordinates: link 1 ends up swinging more than link 2, so the tip height depends mostly on link 1's angle. Working through the numbers, the tip height comes out near 0.59 at these angles, which suggests the high-mode motion doesn't lift the tip much on its own.

I'm checking which way the tip height depends on the joint angles: for the low mode, link 2 swings far but link 1 stays modest, and the height only reaches about 0.32 at the point where link 2 is fully extended upward. To get the tip above the target, link 1 has to rise above horizontal, which requires the cosine of its angle to be at most zero.

Checking whether the high mode is the better lever: it lifts link 1 more per unit of energy than the low mode does, so a sign(dθ2) rule might get link 1 above horizontal faster, though linear estimates are shaky at these amplitudes.

I'm checking whether link 1 can get above horizontal in the high-mode case: tip height is -cos θ1 - cos(θ1+θ2), and with link 2 swinging opposite to link 1 the angle φ shrinks as θ1 grows, so I'm testing whether θ1 near 150° is enough.

I'm working through the arm-height check: with link 1 at about 136°, the tip clears height 1, but that configuration costs roughly 31.6 above hanging, more than the 24.5 minimum. Low-mode pumping fails here because it needs link 1 past 90° before link 2 can line up, and that forces a much larger angle than the high mode does.

I'm recalling whether a known simple Acrobot heuristic exists, like applying torque in the direction of the second joint's angular velocity, which I vaguely remember scoring around -90 steps, though I can't confirm that recollection.

I'm considering a combined rule, sign(dθ1 + c·dθ2), and noting that sign(dθ2) seems energetically fastest, though as link 2 picks up speed it might keep spinning without lifting link 1.

I'm considering whether a spin that keeps going in one direction would still push the tip up, since the torque would stay constant and link 1 would settle at an offset angle, though the energy might still build enough to cross the target. I'm also thinking about bounding the second joint with a PD-style switching rule toward a target angle derived from the first joint's velocity, but that's still unresolved.

I'm weighing whether Boone's 1997 minimum-time Acrobot work offers a heuristic I could reuse, since I can't recall its details well enough to trust it yet.

I'm recalling DeJong and Spong's 1994 energy-based swing-up work and how its torque rule is phrased, though I can't pin down the exact formula. I'm also thinking about whether a sign rule tied to the first joint's velocity, scaled by the cosine of the second joint's angle, would be a plausible candidate.

I'm going back over the mass matrix to check the inertia terms: d1 works out to 4.5 and d2 to 1.75, which matches what I had before.

I'm checking the coupled equations for the Acrobot: the mass matrix entries and gravity terms give the gain matrix with entries 2, 0.5 and 0.5, and I'm confirming those against the standard form before reusing them.

I'm verifying the reduced-order equation for the second joint by substituting the first-joint relation back in, which gives the coupled acceleration with the denominator M22 minus d2 squared over d1. Since the mode structure checks out, I'll test the low mode at the first eigenvalue next.

I'm checking the sign rule on dθ1 next, since dθ1 mixes both modes' velocities and could pump the low mode while damping the high one.

I'm checking the sign logic: the high mode gets pumped when the torque follows sign(dθ2), which is the same as -sign(dθ1) in that mode, so the heuristic I half-remember could be the reverse of what I first assumed.

I'm going to compare a couple of simple torque rules for the Acrobot, starting with applying torque in the direction of the second joint's velocity, which I'd expect to pump energy fastest. I'll reason through how that plays out at large amplitudes before deciding which one to use.

I'm estimating the energy growth under the sign(dθ2) rule: it climbs roughly linearly in √E, reaching the 24.5 threshold around 66 steps and about 40 by 85 steps, so there's margin within the 100-step limit. The real worry is that link 2 might start spinning continuously relative to link 1 and never lift the tip.

I'm asking whether the high mode could make link 2 spin continuously, and if so whether that spin would still lift link 1. Since link 1 would sit near the bottom with the tip near zero height, it's unclear whether the gravitational torque from a spinning link 2 would pump link 1 up or leave it low.

I'm checking whether link 2 folding over relative to link 1 could actually lift the tip, since an absolute link 2 near the bottom would leave the tip near zero height. If link 1 swings up near π while link 2 stays roughly hanging, the tip height comes out close to zero, so that configuration wouldn't terminate on its own.

I'm thinking about an energy-based swing-up approach instead of more simulation, since hand-computing many RK4 steps is too costly. I'm considering whether a policy built from the standard energy-shaping controller would be less sensitive than the broken network's weights.

I'm sketching a different route for the swing-up: the energy-based approach would be less costly than hand-simulating many RK4 steps. I'm also trying to recall how the high-mode pumping looked in the trained agents, where link 2 whips up to drive link 1.

I'm weighing whether to run a rough hand simulation of the Acrobot dynamics, which would be costly, or to reason through the large-amplitude motion directly. The open question is which torque rule (sign of dθ1, its negative, or dθ2) pumps the energy needed to lift the tip, and I'm thinking about how swinging link 1 like a pendulum might get it there efficiently.

I'm comparing how the sign(dθ1) torque would push link 2 forward relative to link 1 while reacting back on link 1, so both links swing together with link 2 moving more. At large amplitude, though, link 2 would likely pass over the top before link 1 gets far enough to clear the target height.

I'm comparing the high mode against sign(dθ1): link 1 swings while link 2 counter-rotates slightly, and at about 136° the tip already reaches roughly height 1. With max-power torque I'd reach the needed energy in about 75 steps, though the nonlinear regime will slow the swing.

I'm checking whether the high mode, with link 2 swinging opposite link 1, could reach the tip height in time, while noting that the relative angle wraps past π and the nonlinear dynamics may change that shape. I'm also considering a mixed policy that would flick link 2 up near the top of link 1's swing, though that looks more complicated. Next I want to see how sign(dθ2) behaves at large amplitude, since its torque only ever adds energy.

I'm checking whether continuous spinning of link 2 would ever transfer energy into lifting the tip, since the gravity coupling is about 4.9 against a torque of only 0.7, and the spin-induced centrifugal term vanishes at the point I'm considering.

I'm wondering whether spinning link 2 would shake link 1 hard enough to matter, or just leave it low, so I'll consider a rough simulation of the late phase to check.

I'm estimating how long the full-torque version would take, since a 0.7 torque cap would scale the energy pumping rate down and stretch the timeline.

I'm estimating that the 0.7 torque cap stretches the time to pump enough energy, roughly 75 steps becoming about 107, which makes the 100-step limit borderline even for good policies. Since energy grows about linearly in time with torque, the max-power sign(dθ2) rule looks time-optimal if the high mode actually lifts link 1.

Now I'm checking the timing in the linear regime: starting from a small initial energy, the sqrt(E) growth should reach the threshold in roughly 69 steps, though the nonlinear regime may shift that. I'm also considering the high mode's period, which is about 5-6 steps per half-cycle, and how a relay sampled at that rate would interact with it.

I'm checking whether the sign(dθ2) relay could chatter around zero crossings, and I'm working out the torque's direct effect on the second joint: about 1.23 rad/s² from 0.7 torque, since gravity coupling then dominates the dynamics.

I'm checking whether the relay can chatter near zero: if dθ2 is close to zero, the torque pushes it further in the same direction, so it should self-reinforce and the joint will start oscillating instead. I'm also wondering whether the high mode dominates the energy growth over the low mode, though the nonlinear regime may shift that balance.

I'm picturing the high mode at large amplitude, with link 1 swinging like a pendulum while link 2 stays roughly pointing down in absolute terms. Then the tip height is mostly set by link 1's angle, and I'm checking whether link 2's hanging orientation leaves the relay's sign(dθ2) torque pushing link 1 up.

I'm considering a hedged torque rule, sign(dθ2 − k·dθ1), since the difference dθ2 − dθ1 seems to isolate the high-mode velocity and pump it more cleanly than the plain sign of dθ2.

I'm weighing a hand-picked torque rule against the energy-pumping intuition from gymnastics, since the link inertias here are large and change the picture. Next I'm thinking about whether a coarse step-by-step simulation of the full nonlinear system would be worth the effort.

I'm weighing a hand simulation of the full nonlinear system with semi-implicit Euler at dt=0.2, which would capture the behavior but take dozens of steps of arithmetic. Even then, one trajectory would depend heavily on the starting state, so it might only show whether the policy gets stuck spinning.

I'm recalling a few possible references for a simple Acrobot heuristic, including one that keys torque off the sign of the second joint's angular velocity, though I'm not confident of the details. Another recollection is that LLM-as-policy work suggests applying torque in the direction of the first joint's angular velocity reaches roughly -100, which would be a useful baseline to compare against.

I'm thinking about whether the energy pumping might be timed better in the nonlinear regime, and whether the spin risk grows once link 2 has enough energy to carry over the top of its relative swing.

I'm checking whether the spinning link 2 throws a rotating force onto link 1's tip, roughly 12.5 N at ω=5 rad/s against gravity's 9.8 N, and whether that forcing frequency is close to link 1's natural frequency.

I'm now weighing a different rule, τ = sign(dθ1), where the torque follows link 1's own velocity, which looks like a kid pumping a swing in sync. That would push energy into link 2 more, which is the low mode. I'm also recalling Spong's swing-up approach, which drives link 2 to track a desired angle proportional to arctan of dθ1, so link 2 bends in step with link 1's motion.

I'm considering Spong's version, where the torque effectively follows link 1's velocity, and I'm wondering how a moving mass on the second link could pump energy into the swing.

I'm considering whether a bounded torque target, using Kp times alpha times sign(dθ1) minus θ2, would keep link 2 from flailing, since the linear analysis suggested link 2 would swing a lot under the low-mode pumping.

I'm checking whether a bang-bang torque on link 2 that holds it near ±α still pumps any meaningful energy, since the switches only happen when the first link's velocity flips sign. The estimate comes out tiny, roughly 0.85 W, so this bounded approach probably won't pump enough energy by itself.

I'm working out the energy budget: the work done is bounded by 0.7 times the total variation of θ2, so to gain about 24.5 J in 20 s I'd need θ2 to move across roughly 35 rad, which means large swings of the second joint.

I'm noting that the sign(dθ2) relay is the right choice for pumping energy, since work is bounded by 0.7 times the total variation of θ2. Sustaining that requires large swings of the second joint, so the policy that aligns torque with dθ2 should get the most energy into the system.

I'm settling on sign(dθ2) as the main torque rule, since the energy gain is bounded by how far the second joint swings, and I'm still weighing whether to deviate near the end. Spin could pump energy fast, so I'm keeping an eye on whether the tip ends up lifting.

I'm wondering whether sign(dθ2) is really the best torque rule, since I vaguely recall a baseline that uses it and scores around -90 to -100 at full torque, which would be poor at 0.7. Then I'm asking whether a greedy relay can do better at all, given that its instantaneous power choice also shapes how large |dθ2| gets later.

I'm weighing whether to add a small dθ1 term to the sign(dθ2) relay, since the high mode looks like the better pump early on, but I can't tell which term helps link 1 lift later without simulating it.

I'm checking the sign logic: with dθ2 ≈ -1.79·dθ1 in the high mode, the torque comes out as -sign(dθ1). The reaction on link 1 then points along its own velocity, so it pumps link 1's swing, and link 2's absolute motion lines up with the torque too, so both links gain energy.

I'm seeing that sign(dθ2) is roughly -sign(dθ1) in the high mode, so the torque pushes the two links apart like a scissor motion, which directly drives link 1's swing. By contrast, sign(dθ1) would brake link 1 while energizing link 2, which is the wrong direction for lifting the tip. I'm considering a blended rule with a constant offset, but I haven't settled on its form yet.

I'm settling on u = dθ2 - 0.5·dθ1, since the high mode keeps dθ2 opposite dθ1 and the low mode keeps it in phase, so the blend should still reinforce pushing link 1 along its own velocity. The joint torque does work on both links, and the total gain is still set by how much θ2 moves.

I'm settling on a blend where the torque leans toward pushing link 1 along its own velocity, with the sign of dθ2 minus half of dθ1, since the deviation from pure greedy power should be small when the second joint is moving slowly.

I'm settling on c = 0.5 for the blend, and I'm questioning whether pure -sign(dθ1) would be better, since it always pushes link 1 along its own motion even though the power it draws from link 2 can go negative in low-mode phases.

I'm weighing a blend with c = 1, u = dθ2 − dθ1, which in modal terms comes out to 0.366·η̇1 − 1.866·η̇2. That weighting still pumps both modes in the right direction, with the high mode getting more emphasis.

I'm settling on c = 0.5 as the blend weight, since dθ1 damps the low mode and a moderate value keeps the high mode emphasized. Next I need to express the network's logits so that action 2 wins when the blended torque is positive.

I'm settling the output layer so action 1 never wins: its logit sits at a large negative value, while action 2 and action 0 get opposite-signed contributions from the blended torque unit.

Setting the network weights now: the output bias for action 1 goes to -10 so it never wins, and the remaining output weights are zeroed out. Each hidden-layer weight that feeds the blended torque signal needs its own edit, which is a lot of entries but straightforward.

Setting the first hidden unit's input weights so that it reads the blended signal from the joint velocities, with a larger scale on the link 1 term. Since every activation is odd and the biases are zero, the sign of the output is all that matters, so the exact scale doesn't change the choice.

I'm setting the output weights so the bias for action 1 sits at -10 and every other output weight is zero, except for a single link from the blended torque unit to action 2 and to action 0 with opposite sign. That way action 1 never wins, and the chosen action follows the sign of the blended signal.

I'm checking the trace: the current policy always applies positive torque, and the second joint sits mostly positive, so the system settles into a static equilibrium with almost no energy pumped in. Looking at the output weights, logit 2 is favored by the bias and by the hidden units' contributions, so the chosen action stays the same regardless of the state, which explains the lack of swing.

Writing weight edits for the network now...

