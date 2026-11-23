I'm settling on a known heuristic controller to hard-code into the network, since the current one always outputs action 2. I'm weighing a few candidate rules for Acrobot, like sign-based energy pumping on the joint velocities, and I'm still trying to recall which simple one actually works.

I'm testing whether torque following the first link's angular velocity, or the second joint's sign, can pump enough energy to lift the tip above the goal height. I'm not sure the second-joint version will raise the first link enough, so I'm leaning toward the simple first-link sign rule.

I'm checking whether torque on the second joint, tied to its angular velocity, could raise the tip, since that's the energy-pumping option I'm weighing against the first-link rule. The first-link sign rule looks like it would spin the second link mostly in place, and I'm doubtful it carries enough energy up to the goal height.

I'm estimating how much energy the tip needs to reach the goal height, using the link masses, lengths, and gravity to compare the bottom position's potential energy against the target.

I'm working out the energy needed to reach tip height 1, which comes to roughly 24.5 J above the bottom, and estimating whether pumping torque at the given angular speeds could supply that in tens of steps. Still unsure whether energy pumped into the second joint actually turns into height, so I'm weighing that before trusting the sign rule.

I'm considering whether torque proportional to the sign of the second joint's velocity would pump the in-phase mode, which is the one that lifts the first link and the tip.

I'm recalling Spong's swing-up approach, where the second joint is driven to bend toward the direction of the first link's velocity, which roughly comes down to torque following the sign of that velocity.

I'm reconsidering the sign rule on the first link's velocity, since Spong's approach has the second joint bend toward that velocity. I'm checking whether a relative motion that is in phase between the two links would make the energy rise.

I'm checking whether the in-phase mode of the double pendulum makes the two absolute angles move together, so the relative angle tracks the first link's velocity and torque on the sign of that velocity would feed energy in. I'm also weighing whether a positive torque speeds up the second joint while kicking back against the first link, which could slow the swing I'm trying to pump.

I'm weighing whether sign(dθ2) is safe, since it would keep pumping energy but might just spin the second link up while the first stays down. Tip height would top out around 0 if link1 hangs, so I'm leaning toward sign(dθ1) for now.

I'm recalling a claim that a simple sign rule on the first link's angular velocity, or on the second joint, solves Acrobot in around 70 to 100 steps, and I'm planning to check it against the linearized dynamics, with the parameters m1 = m2 = 1, l1 = 1, lc = 0.5, and I = 1.

I'm writing out the linearized double-pendulum terms for the elbow torque, with the mass matrix entries and the gravity coupling in terms of the two joint angles.

I'm writing out the linearized equation for the second joint's acceleration, with the torque term and the coupling to the first joint's angle.

I'm writing out the linearized equations for both joint accelerations, with the torque term and the coupling between the two angles, and I'm reducing them to a stiffness matrix for the small-angle motion.

I'm solving for the eigenvalues and eigenvectors of the linearized system, finding a low-frequency mode where the second joint moves in phase with the first, and a high-frequency mode where they move in opposition.

I'm noting that sign(dθ1) would pump energy into the low mode while draining the high mode, and I'm now checking whether the low-frequency motion actually lifts the tip.

I'm weighing whether a sign rule on the first link's velocity can keep the swing going without spinning the second link uselessly, and I'm considering whether a combined term would help. I'm still checking the nonlinear behavior near the top before trusting it.

I'm checking how far the tip gets if the first link reaches about 2 radians with the second joint bent the same way, since that would clear the goal height.

I'm checking the energy balance more carefully, estimating how much power the torque delivers from the low-frequency mode amplitude, and I'm still working through the kinetic energy terms to see whether the pumping is fast enough.

I'm estimating the pumping rate from the low-mode energy, and it comes out slow, around 0.03 rad/s of amplitude growth, so reaching a large swing could take hundreds of steps. I'm now wondering whether the bang-bang torque's direct drive on the second joint changes that estimate.

I'm checking the energy estimate against the faster option: if the torque can push the second joint harder than the linear model suggests, the pumping could be quicker than about 138 steps.

I'm checking whether sign(dθ2) is the better choice, since it would pump the high mode too, which has a faster energy-gain ratio than the low mode.

I'm comparing the high mode against the low one: by my rough estimate, pumping energy into the high mode is about twice as fast, but that energy mostly goes into the second link flailing rather than lifting the tip. I'd only expect the tip to clear the goal height at fairly large angles, around A≈2 or more, unless the nonlinear coupling moves energy between the modes.

I'm weighing whether τ = sign(dθ2) is the better energy-optimal choice, since it maximizes instantaneous power, and I'm checking how fast the swing would build if link two spins up at several radians per second.

I'm estimating the minimum potential energy for a given tip height, which comes down to choosing the link angles that sit as high as possible while still reaching height 1.

I'm weighing whether sign(dθ1) is fast enough, since my rough energy estimate gives only about 0.03 rad/s of amplitude growth in the low mode. I'm considering a combined or bang-bang torque to see whether the direct drive on the second joint speeds things up.

I'm reasoning that Spong's approach makes the second joint swing large, about 1 rad, in phase with the first link's velocity, so the elbow motion leads by 90 degrees and the torque tracks that relation. I can't simulate this precisely by hand, so I'm considering whether a coarse estimate of the trajectory is enough to judge it.

I'm trying to recall published interpretable policies for Acrobot, such as the symbolic ones from deep symbolic policy work, and whether any of them reduces to a simple sign rule on the joint velocity.

I'm writing out the modal force for each mode: the torque only enters through the second joint, so the low mode gets a generalized force of 2.79 times the torque and the high mode gets −1.79 times it.

I'm working out the modal forcing: the torque drives the high mode about seven times harder in amplitude than the low mode, so the low mode needs careful handling. I'm now estimating the low-mode growth under a sign-of-velocity torque, treating it as a constant-magnitude force in the direction of motion.

I'm estimating the low-mode growth from a constant-magnitude forcing, which gives about 0.0275 rad/s, so 100 steps would only reach roughly 0.55 rad in the linear regime. The nonlinear coupling makes θ2 about 1.5 rad there, and the tip still sits well below the goal height.

I'm redoing the energy estimate for the low mode with torque 1 instead of 0.7, which should scale the energy roughly by one over the torque squared, so the 100-step total would be around 26 J.

I'm estimating how fast the energy would build if the torque follows the second joint's velocity, which should reach the required level in roughly 65 steps if the motion stays mostly in the high mode.

I'm weighing how the energy pumping speeds up near the target, and whether the chaotic motion at higher energy would reach the goal height quickly. I'm also recalling how trained Acrobot agents tend to behave, with a few small swings first and then a large whip, and how the lower torque would slow the energy buildup.

I'm considering a variant where the torque is the sign of the second joint's velocity, scaled by an energy error term, with a PD correction on the second joint to keep it bounded.

I'm settling on a controller that combines velocity feedback on the second joint with a restoring term on its angle, so the energy pumps in while the second link stays bounded and doesn't spin around.

I'm checking whether a simple sign rule on the first link's velocity, combined with a restoring term on the second joint's angle, could bound the second link while still pumping energy in. Under bang-bang torque, though, the second joint's motion isn't confined to the low mode, so the linear estimate may not hold.

I'm working out the high-mode response to the square-wave torque at the low-mode frequency, which should be driven below resonance with a gain of about 0.163, and I'm checking the sign of that response.

I'm checking the high-mode contribution to θ2, which adds a component in phase with the torque, but its velocity ends up 90 degrees out of phase, so it averages to zero power and the linear estimate still holds.

I'm checking whether pumping the high mode works better, since it responds about seven times more strongly to the torque. At that rate the amplitude should reach roughly 1.27 rad in ten seconds, and the tip height at that point still comes out near zero.

I'm checking the tip height at the end of the high-mode pumping, which comes out around −0.84, so link two's absolute angle stays small and the tip stays low. I'm noting that the energy would reach about 24.5 J only after a long swing, and that once link two spins past π, the tip can rise only if link one sits above horizontal.

I'm realizing the tip can only reach the goal if link one swings past horizontal, since the height condition needs minus cos of the first angle to be positive. So the low-mode swing of link one has to get large enough to carry it above ninety degrees.

I'm realizing the energy has to go into link one's swing, since the tip only rises above the goal if link one gets past horizontal. I'm guessing trained agents pump faster than my linear estimate suggests, perhaps through nonlinear effects where the second joint's motion changes the effective inertia, like a rider pumping a swing.

I'm recalling the energy-shaping approach from Tedrake's underactuated robotics material, where the torque is scaled by the energy error times the second joint's velocity, combined with a feedback term on the second joint's angle.

I'm recalling that Tedrake's energy-shaping controller for the acrobot uses the first joint's velocity scaled by the energy error, and drives the second joint toward a commanded angle with a PD-like loop. So the torque would bend the second link in the direction the first link is moving, which is the pumping idea I've been circling.

I'm weighing whether a bang-bang torque of sign(dθ1) is enough, or whether subtracting a term in θ2 would better match the energy-shaping approach. In the low mode θ2 tracks θ1, so that θ2 term sits 90 degrees out of phase with the velocity and would weaken the pumping.

I'm noting that a sign(dθ1) rule is the best pumping phase in the linear regime, so getting faster than that would mean using nonlinear effects or the high mode. I'm doubtful my linear estimate of the trained agents' timing is meaningful, since the approximation breaks down at these angles. I'll go with a known energy-shaping style controller rather than trying to derive the optimum here.

I'm checking whether the network's output weights favor action 2 in a consistent way, and whether a small bias change or a scaling problem in an earlier layer might explain why the policy always picks it.

I'm going to stop trying to track down the sabotage in the network weights, since the hidden layers saturate on near-constant inputs and that would take too long to trace. I'll instead write a controller from scratch, with the torque set by the sign of a linear function of the observations, and I'm picking that function now.

I'm going to zero out the whole output layer and then set just one hidden unit's row so that action 2 wins when it's positive and action 0 when it's negative, with action 1 kept from ever being picked.

I'm settling on writing the weights directly, so the hidden unit's output dominates the logits: a large positive weight on action 2 and a matching negative weight on action 0, with action 1 pushed down so it never wins. The tricky part is when the unit's output is negative, since the two outer logits would then tie, so I'm working out how to break that tie.

I'm thinking about zeroing out the whole output layer instead of editing 64 rows, and whether a single saturated unit with very large output weights could dominate the logits for action 2 or action 0 while keeping action 1 out of the running.

I'm weighing whether to zero out the second hidden layer's column for the chosen unit, since that would mean editing 64 entries, and whether that cleanup is worth it.

Setting up the edits for the two chosen units: hidden unit 0 in the first layer will compute the switching function, and hidden unit 0 in the second layer will carry it forward. I'm now writing the first-layer weights for the linear function f, beginning with the coefficients on the observation entries.

I'm writing the weights for the first hidden layer, setting the coefficients on the observation entries and the bias for unit 0. Then I'm wiring that unit through the second layer and setting the output weights so the sign of its activation picks between action 2 and action 0.

I'm weighing a few simple bang-bang options for the torque, such as following the sign of the second joint's velocity, or a combination with the first joint's angle, and I'm wondering whether recalling a known one-line rule for Acrobot would be more reliable than deriving one here.

I'm weighing a sign(dθ1 + α·dθ2) rule, wondering whether mixing in the second joint's velocity would pump the high mode as well as the low one.

I'm comparing the gymnast's tap-swing timing to Spong's idea of bending the hip in the direction of motion, which suggests a bang-bang torque of sign(dθ1) as a rough analog of a PD target on θ2.

I'm checking the energy flow directly: torque pushing against the direction of θ2's motion would add energy, and with the torque set to follow dθ1, θ2 gets pushed the same way the first link is moving. I'm starting a rough linearized estimate of how fast this policy would build up energy.

I'm estimating how fast the energy grows under each mode: about 27 seconds at the low-mode rate and 13 seconds at the high-mode rate, given the 0.7 torque. Trained agents with full torque should land between those two, so they probably mix both modes, pumping energy in the faster high mode before transferring it.

I'm considering whether sign(dθ2) alone would be too aggressive, since it might drive the second link past the vertical and into a spin, which would shake the first link instead of lifting it.

I'm weighing whether a plain sign(dθ1) rule would pump enough energy within the time limit, since my rough estimate puts it around 120 to 150 steps at the 0.7 torque, which is too slow. I'm also considering whether the low-mode shape it produces, with both links swinging the same way and the tip rising high, is the right target, and whether a mix of the two pumping modes might do better.

I'm thinking through whether a policy that applies torque in the direction of the second joint's velocity would pump energy, and whether the high-energy motion shape would then transfer into the low mode that lifts the tip.

I'm considering a restoring term in the switching rule, and whether a coarse mental simulation would be worth the effort. I'm working out the static equilibrium for a constant torque of 0.7 from the linearized dynamics.

I'm checking the linearized equilibrium for a constant torque of 0.7 and finding the trace consistent with the model, with the first angle averaging slightly negative and the second around 0.2. Next I'm moving toward a rough analysis of how the sign(dθ1) policy would grow energy as the amplitude increases.

Working out an energy-gain estimate for the sign(dθ1) policy: per half cycle, the torque does work of roughly 0.7 times the peak-to-peak swing of the second joint, so the gain scales with how big that swing is.

I'm working out the energy gain per half-cycle: with the torque following the second joint's swing, each half-cycle adds roughly 1.4 times that swing's amplitude. Averaging over the twelve half-cycles in 100 steps, the needed energy only works out if the second-joint amplitude grows much larger than its starting value, so I'm checking the linear scaling of that amplitude with energy.

I'm working out how fast the energy grows per half-cycle: roughly 2 × 0.7 × the second joint's swing amplitude, so pumping is fastest when that swing is large and the half-cycles come quickly. The high mode gives a bigger swing for the same energy, but the swing can only grow so far before the link folds over.

I'm noting that energy gain per half-cycle is roughly twice the torque times the second joint's swing amplitude, so pumping is fastest when that swing is large. Actively driving the second joint with torque alone is weak, so large swings would have to come from resonance, and I'm wondering whether a realistic trained policy could rely on that.

I'm comparing the expected step count at the 0.7 torque with the rough figures I recall for well-tuned agents, and that suggests a reasonable policy might land around -100 here. I'm also wondering whether optimal control could get noticeably faster, since published DQN results on Acrobot-v1 reach somewhere near -60.

I'm considering an energy-pumping rule where the torque follows the sign of the second joint's velocity, which would push energy in early on. I'm also noting that trained agents tend to swing the second link hard relative to the first, with a final large swing that lifts the tip.

I'm checking the high mode next: its energy gain scales faster, so it should dominate the pumping. Estimating the energy at which the second joint's swing reaches the folding point, I get about 27 J, which means link one could swing well past horizontal, though the linear estimate breaks down there.

Checking the low-mode shape next: link one swings out with the second link following, and I'm seeing whether the tip can rise above the bar in that configuration.

I'm checking the low-mode shape by plugging in a few amplitudes for the first link, and the tip height comes out slightly positive at moderate swings. I'm thinking about whether a pumping rule that maximizes the second joint's amplitude would get the tip above the bar faster.

I'm checking whether a bang-bang torque switched on the sign of the first link's velocity can work in general, since each mode's power depends on the torque lining up with that mode's motion. Then I'm considering a servo that pushes the second joint toward a target swing of plus or minus a fixed amount each half-cycle, though the torque limit may stop it from overcoming gravity.

I'm working out how quickly the energy grows with the low mode: about 0.36 times the square root of the energy per unit time, if the second joint's swing is driven at its resonant frequency.

I'm checking the energy rates for both modes: the low mode would take about 27 seconds to reach the needed energy, while the high mode gets there in about 13 seconds, so the high mode dominates the pumping. I suspect a trained policy starts in the high mode and only later shifts into the low mode, since at large amplitudes the two modes mix and the frequencies change.

I'm now considering a sign(dθ2) policy, where the torque pushes in step with link two's velocity. Once the second joint's swing passes about two radians, link two might fold over and keep spinning while dragging link one along, and I'd need the tip to rise above the bar at the same moment.

Even if the torque-limited bounds look tight on paper, I'm going to test the candidate policy with a crude numerical simulation, since the reasoning alone can't settle whether link one gets high enough. I'd use a coarse time step and accept some error, because qualitative behavior is what I need here.

I'm weighing whether a known Acrobot heuristic is worth hard-coding, and I'm recalling a symbolic-policy paper that might have reported one, though I'm not sure it covered Acrobot at all.

I'm recalling whether a simple Acrobot heuristic like action based on the sign of the second joint's velocity has been posted anywhere, possibly in a gist, though I'm not certain of the details or the score it reached.

I'm considering a combined rule, torque following a weighted sum of the two joint velocities, to see whether it can pump both modes at once while favoring the low one.

I'm checking the combined rule sign(dθ1 + c·dθ2) by how it treats each mode: a small c pumps only the low mode, and a large c pumps both. Since the high mode needs c above about 0.56, I'm considering a numerical simulation of sign(dθ2) and sign(dθ1) to settle which one swings the tip higher.

I'm reasoning that sign(dθ1) would need roughly 25 seconds or more to build up enough energy, even allowing for nonlinear effects, so it's unlikely to work well. That leaves the high mode as the faster route to pumping energy in.

I'm reasoning that sign(dθ2) pumps energy at full power, but I'm wondering whether that alone would get link one high enough, so I'm considering a variant that steers some of that energy toward the first link. I'm also recalling how trained agents behave, with the second link swinging fast while the first link gradually builds up its swing before the tip flips up.

I'm recalling whether interpretability work on Acrobot found the policy leaning mostly on the second joint's angular velocity, though I'm not sure which feature dominates. Thinking about it from an energy standpoint, sign(dθ2) gives the fastest pumping, and since the energy target is the hard constraint, an energy-greedy rule seems like the natural choice.

I'm estimating sign(dθ2)'s energy growth with the high mode dominating: about 32 J by 15 seconds and 57 J by 20 seconds, which should be enough to push link one past horizontal at times. Then I'm wondering whether link two, once it wraps, would just keep spinning at its maximum speed of 9π rad/s.

I'm checking whether link two, once it wraps under the sign(dθ2) rule, would just keep spinning and drag link one along, or whether the gravity on the second joint relative to the first could stop that before the amplitude grows.

I'm checking whether link two would keep spinning once it wraps past π, since the high mode ties θ2 to θ1 and the spin would leave link one with little energy gain. If that happens the policy is just feeding energy into a flywheel at the elbow, so I'd need something to stop the spin and push energy back toward link one.

I'm considering a θ2 restoring term in the torque, so the push reverses once the second joint swings far enough, which would resemble a PD-plus-energy scheme. I'm also thinking about adding dθ1 to bias the policy toward the low mode, though that looks slow, and I'm not sure whether trained agents would still get there in time.

Working out the acrobot's equations of motion next, so I can check the energy-pumping estimates against an actual simulation.

Writing out the Acrobot dynamics now: the inertia term for the first joint and the Coriolis and gravity terms for the second.

I'm writing out the Acrobot equations of motion piece by piece, covering the joint accelerations, and I'm thinking about whether a coarse step-by-step simulation is worth the effort or if I should find a smarter way to estimate energy.

I'm weighing a fixed-energy-pumping rule, and sign(dθ1 + c·dθ2) with c around 1 looks promising: for both joint modes the sign works out to the same direction as sign(dθ2), so both get pumped at full rate in the linear regime, just as sign(dθ2) would.

I'm looking at how sign(dθ2) behaves in the nonlinear regime, where the high mode dominates and link two swings roughly opposite to link one, with the frequency shifting as the amplitude grows.

I'm trying to recall whether a simple sign(θ̇2) rule has been reported for Acrobot, and roughly how many steps it would take to reach the goal, though I'm not confident in either number.

I'm thinking about trying a rough simulation of the sign(dθ2) policy with a coarse Euler-Cromer step to see how it behaves, though I'm weighing whether a quicker semi-analytic estimate would do instead.

I'm going to estimate how the sign(dθ2) policy pumps energy by running a coarse semi-implicit Euler simulation, roughly 100 steps at dt = 0.2, since the step size stays stable and the qualitative behavior should still come through.

I'm considering a simulation of the policy τ = 0.7·sign(dθ2) from a small starting perturbation, to see how energy accumulates.

I'm working through the linear regime for sign(dθ2): the high mode should grow fastest, and the low mode only gets pumped when its phase lines up with the dominant term, so I'll check that with a modal estimate before running anything nonlinear.

I'm estimating the energy growth from the linear regime: with the high mode growing at about 0.127 per second, energy scales roughly with the square of time, so reaching the target takes around 13 seconds, about 65 steps. That leaves roughly 35 steps to shape the motion into the goal region.

I'm weighing whether a simple sign(dθ1 + c·dθ2) rule would be better, but it pumps only the slow low mode, which is too gradual. A combination might work: push the high mode early to build energy, then switch toward the low mode, though moving energy between modes isn't straightforward.

I'm looking at what the high mode can reach on its own: at around 25 J the double pendulum is chaotic and energy shuttles between the links, and the goal needs link one above horizontal, which only barely fits that energy. Around 35 to 40 J should leave enough to clear it, and I'd guess sign(dθ2) gets there in a few seconds of chaotic motion.

I'm checking the energy estimate: at 57 J the system is well above the 24.5 J needed, so link one could swing high enough to reach the goal. I'm also worried that link two might spin freely and soak up the energy without lifting link one, which would need a correction.

I'm checking whether link one would get forced into oscillation at the spin frequency, and I'm guessing that averages out to little gain, so the goal would be missed. I'm also asking how likely link two is to wrap past the separatrix as the high-mode swing grows.

I'm checking whether the restoring term could keep link two from wrapping past π, since the torque would reverse before the joint reaches its extreme. That might brake the swing near the ends, but I can't yet tell whether it costs too much energy.

I'm weighing whether a restoring term on θ2 would curb the wrap, but the braking looks too weak at high joint speed. A policy using sign(dθ1 + c·dθ2) with c near 1 might work better, since in the high mode dθ2 is roughly −1.79·dθ1, so the sign would follow that relation.

I'm considering whether adding a bias toward the low mode, something like sign(dθ2 + c·dθ1) with c between 1 and 2, would help, since the low mode alone is too slow to reach the goal in 100 steps.

I'm checking whether the original network's weights hold a simple fix: a single sabotaged bias or row might explain why it always picks action 2. I'm computing the logit gap between action 2 and action 0 from the hidden activations to see if that gap ever favors the other actions.

I'm comparing the weights in the final layer to see whether a single sabotaged entry could explain why the policy always picks action 2, and I'm considering whether the hidden-layer weights might have been scaled instead.

I'm weighing whether the network is simply broken, perhaps with a tampered bias or weight row, but checking that by hand would mean pushing a full hidden layer through by hand, which is too heavy. I'll skip that and design my own policy instead.

I'm weighing a simple literature-based heuristic now, recalling a remembered Acrobot rule that pumps energy by matching the second joint's angular velocity, but I'm not confident of its exact form or performance. I'm also considering Spong's partial feedback linearization approach as a more principled alternative, though it's heavier to implement.

Low-mode oscillations turn out to drive θ2 with a larger amplitude per unit of energy than the high mode does, so I'm checking whether that's actually the faster route to energy gain.

I'm weighing a blended rule, sign(dθ1 + dθ2), but I'm wondering whether the spin problem, where link two wraps past the extremes, would make that signal unreliable.

I'm checking whether a spin-stopping term could work: a torque that depends on dθ2 in a nonlinear way, so it reverses when the second link is spinning very fast. Adding sin(θ2) doesn't help because it stays bounded while the spin grows, so I'm looking at a cubic or tanh-shaped dependence on dθ2 instead.

I'm considering a soft cap on link two's speed: pump while its angular velocity is below a threshold of about 5–6 rad/s, and brake once it rises above that, so the spin can't soak up all the energy. That would still let link one gain energy, since the cap only touches fast relative motion. I can't test it, though, so I'm wary of the extra complexity. I'm also wondering whether low-mode pumping might turn out faster in the nonlinear regime than my linear estimate suggests.

I'm estimating how fast the low mode would gain energy, using a per-half-cycle increase tied to the amplitude of the second joint, starting from a small initial energy.

I'm working out the energy needed for the high mode: the amplitude grows by about 0.42 per half-cycle, so I'd reach the required energy in roughly 62 steps. That makes high-mode pumping the faster route, but once the swing is that large I'll be in a nonlinear regime where the goal depends on how the motion actually develops.

I'm reasoning that sign(dθ2) pumping is a common energy heuristic and might reach the goal within 100 steps, though I'm not sure. I'm also considering whether extra final-phase logic for the tip height is worth the complexity.

I'm checking whether sign(dθ2) pumping could chatter near zero velocity, and I'm concluding it shouldn't, since gravity reverses the motion at each extreme so the torque flips cleanly with it. Whether θ2 would pass π before link one rises high enough is the part I still need to examine.

I'm checking whether link two, spinning relative to link one, actually passes through θ2 = π in a way that matters, since that would put it pointing straight up and the tip height would sit near zero.

I'm weighing whether pumping on sign(dθ2) alone would make link two spin like a propeller and stall the energy gain, so I'm considering a blend with dθ1 or a cap on link two's speed instead.

I'm going to sanity-check the sign(dθ2) heuristic by simulating it in the nonlinear regime, starting from a high-mode state around t≈6 s, to see whether link two starts spinning before the goal is reached.

I'm setting up a simulation of the sign-based torque in the nonlinear regime, starting from those initial angles and velocities, and writing out the equations of motion for each joint.

Now I'm working through the next integration step, updating the angular velocities and positions with the computed accelerations.

Now I'm running the first acceleration terms for the second joint by hand, working through the coupling and gravity contributions at this step.

Now I'm stepping through the sign-based torque simulation one tick at a time, carrying the accelerations forward for the second link at this point in the swing.

Still working through the acceleration terms for the second joint...

Still working through the acceleration terms for the second joint...

Still working through the acceleration terms for the second joint...

Still working through the acceleration terms for the second joint...

Still working through the acceleration terms for the second joint...

Still working through the acceleration terms for the second joint...

Still working through the acceleration terms for the second joint...

Still working through the acceleration terms for the second joint...

Still working through the next step of the simulation's acceleration terms...

Still working through the simulation steps by hand...

Still working through the acceleration terms for the second joint...

Still working through the simulation steps by hand...

Still working through the acceleration terms for the second joint...

Still working through the step-by-step numbers for the second joint...

I'm running the same simulation arithmetic for the second link: it gives a2 ≈ 8.68 and a1 ≈ −4.22, so the angular velocities update to about −1.93 and 2.94, with the joint angles moving to roughly 0.38 and −0.99.

Still working through the acceleration terms for the second joint...

Still working through the simulation's acceleration and angle updates...

Still working through the acceleration terms for the second joint...

Still working through the energy ratio and the half-cycle numbers...

Now I'm working out the kinetic energy after this half-cycle, which comes to about 7 J using the updated angular velocities.

Still working through the tip-height check, now at about −1.35 for this swing.

Checking whether the high-mode pumping could fold link two past π, which would leave the tip low and push the system into a chaotic regime rather than toward the goal.

I'm checking whether a blended torque, using both angular velocities, would pump energy more reliably than sign(dθ2) alone, and I'm looking at where the two signs disagree in the simulation.

I'm checking whether pumping on sign(dθ2) alone would reach the goal in a chaotic high-energy regime, and I'm estimating how the energy spreads across the links once the motion goes nonlinear.

Still working through how energy spreads into link two's fast spinning in this chaotic regime...

Now I'm weighing how much energy link one needs to reach horizontal while link two also points up, which means I'm still checking whether chaos would get there within a few seconds.

I'm considering a two-phase rule: keep pumping on sign(dθ2) while link one is low, then switch to sign(dθ1) once link one rises high.

Now I'm considering whether to pump on dθ2 plus a scaled dθ1 term, and I'm thinking about whether that blend keeps link two from folding the tip down.

I'm weighing whether to keep the pure sign(dθ2) pump or blend in dθ1, and I'm leaning toward pumping as hard as possible since the time budget is the main constraint, possibly with a cap on link two's speed.

I'm estimating how long it would take to pump energy up to about 25 J, assuming each half-cycle adds roughly 2.3 J at the growing swing amplitude, which comes to around 13 seconds total, or about 65 steps. That would leave around 35 steps for the chaotic motion to bring the tip to the goal.

Still checking whether the centrifugal torque from the fast-spinning second link would jerk the first link around and help it get over.

Now I'm working out how to cap the second joint's speed: braking the pump when its angular velocity gets too high, since at higher energy the peaks could reach around 9.

Still checking whether the high-mode swing really heads into a full spin under sign(dθ2), or whether the joint turns back before reaching π.

I'm checking whether link two can only spin relative to link one without its absolute angle passing over the top, since a relative fold at θ2 = ±π doesn't require that.

I'm wondering whether the absolute-angle view helps here: the goal is link two pointing near vertical with link one above horizontal. I'm leaning toward picking a simple known heuristic rather than deriving a new one, and I'm recalling a short rule someone shared for Acrobot that keys off the sign of one angular velocity.

I'm now checking whether sign(dθ1) pumps energy better than sign(dθ2) by simulating it numerically from a moderate low-mode state, since the linear estimate may miss how link two's angle grows at larger amplitudes.

Now I'm checking how far the second link swings under a constant positive torque from rest, starting with the first joint's velocity at 1.0 and the second at 2.79, and estimating the energy that starts with.

Still working through the first step of the simulation by hand, computing the angular accelerations and the updated velocities and angles.

Still running the first step by hand, now on the second link's numbers.

Still running the second link's acceleration numbers by hand, the ones for this step.

Still running the step-by-step numbers by hand, now on link two's acceleration and the updated angles.

Still running the step-by-step numbers by hand, now on link one's velocity and the next angle updates.

Still running the numbers by hand on link two's acceleration, now with the updated angles.

Still running the numbers by hand on link two's acceleration and the updated angles, now at the fifth step of the swing.

Still running the step-by-step numbers by hand, now working out link one's acceleration and the new velocities for this step.

Still running the step-by-step numbers by hand, now on link two's acceleration for this step.

Still running the numbers by hand on link one's acceleration and the updated angles, now at step seven of the swing.

Still running the numbers by hand on link two's acceleration and link one's velocity, now at step seven of the swing.

Still running the step-by-step numbers by hand, now on link one's acceleration and the per-step energy at step eight.

Still running the numbers by hand on link one's acceleration and the angles after this step.

I'm checking the tip height at this point, which looks close to zero with about 12 J of energy. Next I'm working through step nine with the torque flipped to −0.7, computing the angle sums, the coupling terms, and the updated accelerations.

Now I'm running the next integration step by hand with the torque flipped to −0.7, and I'm getting a tip height that stays close to zero.

Still working through the phase-two arithmetic by hand, now on link two's acceleration with the tip height still near zero.

Running the numbers on link one's acceleration and the angles after this step, I'm checking whether the second joint keeps heading toward a wrap, since link one is falling back while link two keeps moving forward.

Still running the step-by-step numbers by hand, now on link two's acceleration and the updated angles.

Still running the numbers by hand on link two's acceleration, now with the phase-one terms for this step.

Checking the step-by-step numbers, I've got link two near π with link one at about 0.3, so the tip is nearly at the goal height. Still, I'm worried that sign(dθ1) pushes link two into a relative flip even at this energy level.

I'm still sorting out whether the wrap is actually a problem, since sign(dθ1) doesn't keep pumping the second link's spin. The chaotic motion is showing up earlier than my linear estimate predicted, so energy alone isn't telling the full story. I can't pin down the optimal policy by hand, so I'll settle on something reasonable and maybe check it against the simulation.

I'm weighing whether a policy like f = dθ1 + c·dθ2 could work better than sign(dθ1) alone. In my sign(dθ1) simulation, link two gained about 1.3 J while torque was positive, then lost energy once the torque flipped, since its angle kept climbing against the torque.

I'm considering whether sign(dθ2) would avoid the energy loss that sign(dθ1) runs into in the nonlinear regime, and whether a blend like dθ2 plus a fraction of dθ1 might work better. I'm also wondering if a link-two spin trap would keep absorbing energy once it starts.

I'm checking whether a sign(dθ2) policy avoids the energy loss, but then worrying that link two could get stuck spinning, with the constant reaction torque leaving link one unable to rise.

I'm worried that sign(dθ2) would trap link two in a spin once it passes π, since it keeps adding energy to that spin and leaves link one unable to rise. That's a real risk at the energy levels I'm seeing, so I'm checking whether sign(dθ1) avoids that trap.

Still weighing f = dθ1 + c·dθ2 with c around 0.25 to 0.4: a small dθ2 term should keep the second link from dominating once it spins, while still letting the first link drive the pumping.

I'm leaning toward f = dθ1 + c·dθ2 with a small c, since the Spong-style PD term would damp the second joint's motion rather than pump energy into it.

I'm weighing whether pumping both modes at once, roughly c ≈ 1, would get the energy up faster. A low-mode-only policy looks too slow, about 17 seconds to reach E≈12, and the high-mode-including version reaches that level in around 9 seconds.

I'm considering a saturated version of the second-joint term, f = dθ1 + C·tanh(dθ2/s), so that a fast spin can't dominate the policy.

I'm considering a spin-breaking variant that pumps energy when the second joint's speed is below some threshold and brakes it above that, and I'm trying to estimate what that threshold should be at the energy levels I'm expecting.

I'm weighing a braking rule for link two's speed: capping |dθ2| near 5 to 6 rad/s would push the energy into the low mode, where the same energy comes with a smaller second-joint speed. That would also keep the spin trap from forming, though braking near the bottom, where the peak speed occurs, is a concern I still need to check.

I'm weighing whether to pick a simple combined rule like dθ1 + c·dθ2 and accept it, or try to infer what the original network computes. Braking the second joint above a speed cap could steer energy into the low mode, but how energy actually transfers between modes is still unclear to me.

I'm looking at whether the first-layer weights for the velocity inputs are strong enough to change the action, since the network seems to ignore them and always picks action 2.

I'm estimating how long sign(dθ1) pumping would take to reach the needed energy, which comes out to roughly 22 seconds, too slow. Pumping both modes would be faster overall, but I'm not sure how much energy would end up in the high mode.

I'm considering a spin-breaking policy: pump with sign(dθ2) while |dθ2| stays under a threshold V, and reverse the push once it goes above. I'm not yet sure whether that would settle into a limit cycle around V.

I'm thinking about a spin-breaking rule based on the angle instead: when link two is folded back, so cos(θ2) is negative, the policy would flip its sign, braking the spin before it can trap the link.

I'm considering a cosθ2-based rule: when link two is past π/2 and moving outward, braking would cut its spin, and the neutral case for a fully spinning link two would average to no net energy change.

I'm considering a spin-cancelling policy of the form f = dθ2·(cosθ2 + β) with β around 0.3, which would pump only while link two is folded less than about 1.9 rad and brake beyond that, though I still need to check whether the net effect over a full spin is actually braking.

I'm checking whether a braking term with β = −0.3 would net-brake a spinning second link, since its pump arc is shorter than its brake arc. The catch is that a product like dθ2·(cosθ2 − 0.3) needs an interaction between two inputs, which I'm not sure a small network can represent easily.

I'm working out how a tanh-based XOR can turn the product of two sign terms into a single output, using two layer-two units that each fire when both inputs agree on one sign.

I'm working out how a tanh-based XOR could combine the angle gate with the velocity sign, since the cos(θ₂) − 0.3 term is linear in the inputs. I'm also weighing whether to drive the pumping from dθ₂ plus a share of dθ₁, while worrying that the energy might end up in the high mode instead of the low one.

I'm working out the energy budget: reaching the goal needs roughly 25 J or more, and since that's the main constraint, low-mode pumping alone at around 22 J or more is likely too slow.

I'm checking how much pumping a gated version of the second joint's velocity can supply, and whether it stays under a threshold that avoids spin; with a narrow gate the per-half-cycle energy gain looks too small, so I'm weighing a wider gate against the risk of spinning.

I'm checking whether a gate at cosθ2 > −0.2 still leaves a net pump during a spin, since the pump arc comes out a bit longer than the brake arc. I'd rather tilt the gate so spinning nets braking, even if that narrows the pumping window.

I'm considering a speed-cap variant where torque follows sign(dθ2) while |dθ2| stays below V and flips once it goes above, so the braking region depends only on the joint's speed.

I'm checking that the piecewise sign function works out: with three step terms, it gives +1 below −V, −1 between −V and 0, +1 between 0 and V, and −1 above V. I'm still deciding what V should be while the high-mode pumping is running, before the energy reaches about 25 J.

I'm checking whether a speed cap at around V = 8 rad/s could limit the high-mode energy, and I'm also weighing whether it would brake a spinning link two enough to stop the spin trap.

I'm estimating when the spin trap would form, using a rough timeline: the second-joint swings grow from about 1.65 to 2.8 rad, and the wrap past π probably happens around t≈10 s at roughly 12–15 J. At that point link one sits near +1.2 rad and link two's absolute angle is about −1.9 rad.

I'm weighing a speed-based rule against the angle-based one, and I'm considering whether a sign(dθ2 + c·dθ1) combination could work better than either alone. I'm also recalling Spong's swing-up idea of tying the second joint's reference to the first link's velocity, though I'm not sure how well that carries over to this simple network.

I'm weighing a pumping rule based on the speed of the second joint, since the average needs to be around 2 rad/s to reach the energy target in time. I'm also recalling a blog-style tracking controller that uses a sign rule, though I'm not sure it carries over directly.

Low-mode motion can't supply enough average joint speed early, so I'm settling on sign(dθ2) pumping as the main drive. I still need to work out how the end-game shape gets handled, since pure energy pumping leaves that to chaos.

I'm going to use sign(dθ2) as the core pumping rule and add a fraction of dθ1, with c around 0.5, so the low mode gets some weight too.

Checking the ratio of low-mode to high-mode weight in the combined velocity term: with c = 1 the low mode dominates the sign switch, so the high-mode pumping still happens only when the low-mode velocity is small.

I'm weighing whether a pure sign(dθ2) pumping rule would end up spinning link two, since a sustained forward spin would keep the torque pointing the same way.

I'm weighing a speed cap or angle gate to stop the sign(dθ2) pumping from locking into a spin, since a constant forward torque would keep link two rotating. I'm guessing a spin trap would likely form before the roughly 25 J needed, since the folding of link two happens well below that energy level.

I'm considering a gate on cos(θ2) so that pumping only happens when the second link is bent less than about π/2, and I'm checking that the goal configurations mostly fall inside that range.

I'm working out the energy gain for a gated pump: in the high mode with amplitude around 2 rad, pumping only inside about ±π/2 and braking outside comes out to roughly 1.6 J per half-cycle, which is still a net gain.

I'm considering a refinement where braking only applies when the second link is moving outward past a threshold angle, so pumping still happens when it moves back inward. That would avoid the wasted braking I see in the plain gate, though in a full spin the braking arc still covers part of the rotation.

I'm checking whether pumping the low mode alone can supply enough energy in time, or whether a speed cap on the second joint lets the high mode saturate while the low mode keeps getting pumped.

I'm testing whether combining the second joint's velocity with a large weight on the first link's velocity keeps the low mode in charge of the switching, which would still pump the high mode while the low mode is small.

I'm working through the weights again, with c = 1 the low-mode term dominates the switching, so the high mode only gets pumped when its velocity is several times larger. I'm converting that into an energy ratio, which comes out to roughly 2 before the high mode takes over the sign.

I'm comparing the different weights on the low-mode velocity: with c = 1 the two modes get pumped in a rough balance, while c = 1.5 lets the high mode dominate only once its energy is about twenty times the low mode's.

I'm going with f = dθ1 + dθ2, so the torque follows the sign of link two's absolute angular velocity. That keeps both modes getting pumped, though I'm still uneasy that it could lock into a spin.

I'm considering adding a speed cap on the second joint at around V ≈ 7–8, so that the torque flips to brake whenever the second joint moves faster than that, while otherwise following the sign of the combined velocity. I'm sketching how a small network could implement that switching with a few saturating units.

I'm working out the switching layer now: a sign unit on the combined velocity, plus two saturating terms that flip the torque to braking whenever the second joint's speed passes the cap in either direction. I'm still deciding what value to pick for the cap V.

I'm estimating the speed the second joint would reach at a given energy, and I'm weighing whether a cap of about 6 would brake the high-mode peaks too early and limit the energy I can pump.

I'm still worried about a spin trap, so I'm weighing whether a sign(dθ1) rule would avoid it, since in my earlier simulation link two passed π at moderate energy.

The spin worry runs deeper than the cap itself: a braking threshold set near the spin's typical speed just creates a stable spinning orbit, so I need the brake to kick in at a speed the spin can't sit at. Next I'm looking at whether detecting a spin directly, by checking whether w2 keeps one sign over a stretch of time, would separate a real spin from ordinary swinging.

I'm considering a gate that brakes only when θ2 is far from the bottom, but a threshold on |θ2| alone would leave the pumping arc too large in a spin, so I'm looking at combining the angle with the direction of motion instead.

I'm considering a pumping rule that depends only on the second joint's angle and the sign of its velocity, and I'm checking whether that would net-pump a spin over a full rotation. I'm thinking the simplest version is to pump with sign(dθ2) whenever cos(θ2) is positive.

I'm considering keeping the pump on sign(dθ2) while link two is not folded, and switching to sign(dθ1) once cos(θ2) goes negative. That hybrid might keep a spin roughly neutral, since the torque would follow link one's swing whenever link two is folded back.

I'm weighing a fold switch: use sign(dθ1 + dθ2) when link two is mostly extended, and fall back to sign(dθ1) once cos(θ2) drops below about −0.3. In the folded half of a spin, that should stop the torque from building a consistent pump.

I'm deciding to keep the full sum f = dθ1 + dθ2 while link two is unfolded, and to brake with −dθ2 in the folded half, so the spin stays roughly neutral, though that would cap how much amplitude I can reach.

I'm checking whether a threshold of cos θ2 > 0 keeps the spin neutral, since the braking arc and pumping arc would then be equal at about π each.

I'm considering flipping the folded-region rule: instead of braking whenever link two moves inward, I could push it back toward straight, so outward motion gets braked and inward motion gets pumped. I'm checking how that would treat a spin as link two passes through the folded half of its rotation.

I'm settling the folded-region rule: torque follows −dθ2 there, and the full sum dθ1 + dθ2 everywhere else. That should leave a spin roughly neutral, since the pumping and braking arcs would be about equal.

I'm checking the candidate policy τ = 0.7·sign(dθ1 + dθ2)·sign(cos θ2) against the earlier sign(dθ1) simulation step, where θ2 ≈ 1.85 and the torque should brake, and it does.

I'm checking the blend of the two velocities again: with both weights equal to one, the torque pumps both modes, and the growth should be roughly linear in time from small starting amplitudes.

I'm checking the pure high mode: there the two velocities share a sign, so the torque pumps at the full rate. Near the extremes the switch from the sum's sign lags by a step each half cycle, which costs about ten percent of the pumping, and I'm judging that acceptable.

Setting up the network layers now: the first unit pumps on the summed joint velocities, and a second unit gates on the sign of cos θ2.

I'm writing out the two hidden-layer units' weights and biases so that their tanh outputs combine into a sign-matching output, and I'm checking each case by hand.

I'm checking the sign of the combined output for mixed values of the two units, and the case where both inputs are moderate, to confirm the gate behaves as intended.

I'm writing out the output-layer weights so the logits come out as z for action 2 and −z for action 0, with a fixed negative logit for action 1, and I'm checking the sign convention for the torque.

Still writing out the remaining output-layer weights, which means zeroing out the rows and columns that should not affect the two action logits.

Still writing out the weights for the first hidden layer's two units and the second layer's remaining entries...

Still filling in the weights for the two first-layer units, setting each of their six input connections and biases so they respond to the joint velocities and the sign of cos θ2.

I'm checking the output weights now: the action-2 logit is consistently highest, and the bias also favors action 2, so the policy ignores velocity sign. Over all 500 steps it picks action 2, and the joints just settle near hanging. A constant torque does no net work over the oscillations, so there's no energy pumping, which explains the flat trace.

I'm setting the first-layer weights for the two gate units so one responds to the summed joint velocities and the other to cos θ2, and I'm checking the scale factors on those inputs.

Setting the remaining first-layer weights and biases for the two gate units, then fixing the second-layer weights so only those two units feed the output.

Writing out the remaining output-layer weights and biases, so the two action logits come out as z and −z with a fixed negative logit for action 1.

