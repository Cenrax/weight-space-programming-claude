I'm trying to find a policy that solves Acrobot with less torque in about 100 steps. The network keeps choosing action 2, which looks like a collapsed output, so I'm considering replacing it with a classic energy-based heuristic controller.

I'm weighing a simple energy-pumping heuristic for Acrobot, where the torque follows the sign of the second joint's angular velocity, since that is the power input to the system. That might just make the lower link spin without lifting the arm high enough, so I'm checking whether it can still reach the height threshold quickly.

I'm checking whether a heuristic that drives torque from the first joint's angular velocity could swing Acrobot up within about 100 steps at the weaker torque. Pushing link 2 relative to link 1 would also push link 1 back, so I'm unsure whether that helps or hurts the height gain.

I'm working out whether energy pumping with the torque tied to the sign of the first joint's velocity would actually add energy, since the work done depends on how the second joint moves relative to the first. Natural swings often have the two joints moving in opposite directions, which would seem to drain energy, but the closed loop changes that, so I need to think about the feedback rather than the open-loop motion.

I'm working through the Acrobot dynamics now, checking a common heuristic against the inertia terms and working out the coefficients for the system's mass matrix at the current joint angle.

Now I'm working through the closed-form acceleration for the second joint, combining the inertia terms with the gravity contributions phi1 and phi2.

Now I'm working out the linearized form of the second joint's acceleration, where the coefficients come out to roughly 1.756 for the action and about 4.8 and -5.3 for the two angles. I'm starting to substitute that into the first joint's equation as well.

Now I'm working out the eigenvalues of the linearized system matrix, and the discriminant is coming out to a positive value, so the modes are real.

I'm working out the slow mode of the linearized system, where the eigenvalue of about -3.55 gives an eigenvector with the second joint moving roughly 2.8 times as far as the first, in phase with it. That means link 2's absolute angle swings even more than link 1's. I'm about to look at the fast mode next.

I'm checking the fast mode's eigenvector, where the second joint moves opposite to the first, which gives roughly -1.79 times the first joint's motion. Then I'm weighing whether to pump energy with the torque tied to the sign of the second joint's velocity, which feeds the most power, or the sign of the first joint's velocity, which pushes the slow mode and damps the fast one. Raising link 1 calls for exciting the slow mode, so the first-joint-velocity rule looks more reasonable.

I'm weighing whether a sign-of-velocity torque would pump enough energy at the weaker torque to reach the height threshold in about 100 steps. I'm also considering whether a combined rule on both joint velocities would do better, though pumping the fast mode might make the motion erratic. I'm estimating the total energy needed to lift the tip, starting from the potential energy expression.

I'm estimating the potential energy at a few candidate tip positions, checking how much height above the bottom the arm needs to reach the threshold of 1.

I'm working out the potential energy at the target height: with the tip at height 1, the energy depends on how the height splits between the two links, and it looks like the minimum comes when the first link is horizontal.

I'm estimating that the minimum energy to lift the tip is about 24.5 J above the bottom, and with torque 0.7 the pumping per step is only around 0.14 to 0.4 J, so reaching the goal in 100 steps looks tight. I'm also wondering whether the growth from pumping might be roughly linear in time, as with resonant forcing, rather than simply multiplicative.

I'm noting that the time to reach the goal scales with 1/torque, so the weaker torque probably pushes the finish past 100 steps. Pumping with sign(dθ2) is the greedy way to maximize power each step, and I'm asking whether minimizing energy to the goal is even the right objective.

I'm checking whether pumping energy with the sign of the second joint's velocity would mostly spin link 2 without lifting the tip. With link 1 near vertical, the tip height stays at or below zero, so I need link 1 to swing past horizontal before the height threshold can be met. I'm now wondering what the trajectory actually looks like under sign(dθ2) torque.

I'm modeling the bang-bang feedback on θ2's velocity as linear dynamics in modal coordinates, and I'm computing the transformation matrix V and its inverse to see how the torque couples into each mode.

I'm computing how the torque projects onto the two modes, and the result is that it couples mostly into the fast mode, with a much smaller push on the slow one. Sign-of-θ1-velocity torque then pumps the slow mode while damping the fast mode, which is the behavior I'm after.

I'm checking whether the slow-mode pumping from sign(dθ1) is really more efficient in real energy terms, since the modal coordinates don't map directly onto the actual energy.

I'm settling on sign(dθ1) as the torque rule, since it pumps the slow mode while the fast mode dies out, so both joints move together in phase. I'm now checking how the motion changes at larger amplitude, where link 2 swings far out in the same direction as link 1.

I'm checking whether the sign of the first joint's velocity is the right torque rule, since the slow mode carries the real energy gain and the second joint's velocity follows it. I'm also recalling that a simple rule on the first link's angular velocity has been reported to solve Acrobot in about 100 steps, and I'm double-checking the sign convention to confirm that action 2 corresponds to positive power.

I'm wondering whether a phase-advanced or blended rule could beat pure sign(dθ2) or sign(dθ1), since the fast mode doesn't raise the tip much and mixing the two signals might steer energy into the slow mode more effectively.

I'm weighing whether a mix of both joint velocities could steer energy better than either sign rule alone. I'm also recalling that the simplest Acrobot heuristics key off the first joint's velocity, so I'm checking how that compares to the alternatives.

I'm working through the nonlinear regime by rough estimate, since a full simulation is too costly. Large swings of link 1 past about 70 degrees, with link 2 roughly in line, would lift the tip enough, and getting link 1 to around 90 degrees with link 2 straight up would need about 24.5 J.

Now I'm estimating the average power from the slow mode, which comes out to roughly 2.3 times the first-link amplitude, and I'm starting to set up the potential energy expression to relate that amplitude to the energy stored.

I'm redoing the potential energy, since my earlier coefficient was wrong: the bottom-position value should be -19.6, which matches the corrected form. Written out, the energy is -14.7cosθ1 - 4.9cos(θ1+θ2), and the minimum to reach the height threshold still comes to 24.5 J, so the earlier estimate holds. I'm now starting on the Hessian of that potential, which I'll use to linearize around the bottom.

I'm working out the slow-mode amplitude growth from the energy balance, and the result is a rate of about 0.0275 rad/s, which would mean roughly 0.0055 rad per step. That is far too slow to reach the target in 100 steps, so I suspect I've made an error somewhere in the power or energy estimate.

Working through the linear energy model, I get about 138 steps at torque 0.7 and roughly 97 at torque 1, so pure slow-mode pumping looks too slow at the weaker torque. Still, the linear estimate might overstate the time needed, so I want to check it against how sign(dθ1) policies usually perform.

I'm estimating the fast mode's contribution next: its energy is about 8.88 Q², and the average power works out to roughly 2.25 Q, so the mode's amplitude grows at about 2 per unit time.

Comparing the two pumping rules, I'm finding that the fast mode adds energy about twice as quickly as the slow mode at equal energy, so sign(dθ2) might be the better torque choice, since it drives both modes at once.

I'm weighing whether the fast mode's energy, which isn't lifting the tip directly, could still feed into a large swing once the motion gets nonlinear, so sign(dθ2) torque might work through mode mixing. I'm also wondering if a blended rule like sign(dθ1 + c·dθ2) could reach the goal faster than either alone, though I haven't settled on that yet.

I'm weighing the energy-maximizing rule a = sign(dθ2), though link 2 could end up spinning continuously in one direction. I'm checking how high the tip gets in that case, which depends on θ1 passing 90° while the spinning link shakes the first link along.

Still checking whether a full-blown swing-up can be approximated mentally, and I'm leaning against it since tracing 100 integration steps by hand isn't practical. I'm turning back to a theoretical angle, noting that the slow mode is the lifting mode but its coupling to the torque input is weak, so pumping it is sluggish until the nonlinear dynamics shift that coupling.

I'm recalling Spong's pumping approach for the acrobot, where link 2 is driven to track a target angle proportional to the arctangent of link 1's velocity, so it bends in phase with that velocity. I'm wondering whether a bang-bang torque built from that tracking error and the second joint's velocity could pump energy faster than the plain sign rules I was weighing.

Now I'm checking the sign rule against Spong's pumping idea: if torque follows sign(dθ1), the fast mode's below-resonance response should make θ2 track that sign, approximating the same phase-shifted pumping and explaining why the simple rule could work. I'm then turning to the power balance, where the energy rate is a·dθ2.

I'm checking whether sign(dθ1) could match the observed results by recalling a rule-based Acrobot policy that reportedly averages around -90 to -100, though I can't place that source with confidence.

I'm considering whether a policy built on the sign of the first joint's velocity, or the sign of the second joint's velocity, could pump energy fast enough, though I can't recall reliable code or performance numbers for either. I'm also weighing whether a mixed rule might pump both modes together, since the fast mode seems to gain energy about twice as quickly.

I'm checking whether sign(dθ2) torque would make link 2 whirl, since a constant torque sign would keep accelerating its rotation and pour energy into it. I'm then asking whether that whirling could shake link 1 at a useful frequency, though the rotating pull from link 2 on the joint doesn't obviously line up with any resonance.

Still weighing a blended rule like sign(dθ1 + β·dθ2), though I'm not sure it beats the simpler options. I also vaguely recall that learned Acrobot policies look like they depend mostly on dθ2, but I can't confirm that. I'm considering a rough step-by-step check of the linear phase to see how quickly each mode grows, while leaving the nonlinear swing to be judged afterward.

I'm splitting the controller into a pure slow-mode pump, where torque follows the sign of dθ1 + 0.557·dθ2, and a pure fast-mode pump, which would use the opposite sign mixture.

I'm checking the modal input on the fast mode, which works out to a sign of dθ2 minus 2.79·dθ1. Combining the two modes, the total energy rate comes down to sign(dθ2), while sign(dθ1) pushes the slow mode and mildly damps the fast one.

I'm weighing whether a fully energy-greedy rule could beat the slow-mode-only pump, since the RL results suggest faster pumping is possible. With the total-energy rule, the energy rate depends on the second joint's angular velocity, so I'm comparing how quickly that gets the system above the roughly 24.5 J needed to reach the goal.

I'm estimating how fast the combined mixed rule would grow the energy, comparing it against the slow-only rate of about 138 steps and the fast-only rate of about 66 steps, and I'm working out the timing needed to reach the threshold energy.

Now I'm checking whether the fast mode's energy can actually be turned into lifting the tip. With link 2 folding back against link 1 at large amplitude, the tip sinks rather than rises, so pumping the fast mode alone doesn't reach the goal.

I'm now testing whether a mixed rule like sign(dθ1 + k·dθ2) can split its effect between the slow and fast modes, by rewriting it in modal coordinates where the slow-mode coefficient is positive and the fast-mode coefficient needs to be negative to pump the fast mode.

I'm weighing whether a mixed rule with a coefficient around k=1 could still lean mostly on the slow mode while adding some fast-mode pumping. I don't have a reliable recollection of what learned Acrobot policies actually do, so I'm considering a coarse simulation of the nonlinear swing to check this.

I'm working through the static equilibrium for a constant torque of 0.7, substituting one equation into the other to solve for the second joint's angle. I'm checking how the linear terms combine to shift the equilibrium.

I'm checking the static equilibrium numbers, which give θ2 ≈ 0.19 and θ1 ≈ -0.05, and they match the observed trace, so the linear model looks reasonable. I'm considering a combined rule like sign(dθ1 + 0.5·dθ2) as a robust choice, and I want to judge it by whether it can produce the final lift, since that's the hard part.

I'm working out what the fast mode's lift would look like at that energy: about 95° of swing in link 1, with link 2 folded back so it points down-left. Checking the tip height there, it still sits below the goal, so pumping the fast mode alone won't get the lift.

I'm checking the tip height for a slow-mode swing: with link 1 near 45° and link 2 pointing almost straight up, the tip only reaches about 0.24, which is still well short of the goal. To get above the goal line I'd need more energy, for example a larger swing of link 1 around 1.2 rad.

I'm now weighing whether the slow mode's linear estimate holds once the swing gets large, since the geometry doesn't match the linear picture at 24.5 J. I'm also trying to recall how standard Acrobot solutions are usually framed, but I'm not confident in any specific reference.

I'm recalling a short heuristic policy for Acrobot that pushes torque in the direction of the first joint's angular velocity, and I think it reportedly scores around -85, though I'm not certain of that number. I'm also wondering whether a sign(dθ1) rule would pump energy differently from sign(dθ2) in the near-linear regime, and I'm leaning toward checking that rather than assuming.

I'm considering pumping only the slow mode with a sign(dθ1 + 0.56·dθ2) rule, which would mostly ignore the fast mode rather than actively damping it. Since keeping the fast-mode motion clean also seems useful, I'm leaning toward this mixed rule over a pure sign(dθ2) controller.

Now I'm re-checking the slow-mode power, since it decides whether the pump can reach the goal. Torque does work through the relative angle, so the energy rate is just torque times the second joint's angular velocity. I'm also wondering whether the nonlinear geometry, where the second link's effective inertia shrinks as it folds, changes the pumping rate at larger amplitudes.

Now I'm working out the average power from the sign torque, which gives a slow-mode amplitude growth rate of about 0.0055 rad per step.

Now I'm checking the slow-mode estimate with torque 1, which gives about 26 J after 100 steps and suggests a sign(dθ1) policy would just reach the threshold, while torque 0.7 would need closer to 140 steps.

I'm estimating that energy-greedy pumping could reach the threshold in about 66 steps, since the fast mode gains energy faster than the slow one. RL agents at torque 1 seem to beat the slow-mode limit, which suggests they exploit fast-mode energy injection, so I'm guessing a policy near sign(dθ2) with an end-game adjustment might do well even at torque 0.7, though the expected return is still uncertain.

I'm considering a pure energy-greedy rule, sign(dθ2), which pumps energy at the maximum rate, since it lets both modes gain energy on average. The open question is whether, once the energy passes roughly 25 to 30 J, the tip can reach the goal within the remaining steps.

I'm checking whether link 2 could get stuck whirling around without ever lifting the tip, since constant torque keeps pushing its speed up. A rough estimate puts the relevant angular speed around 6 rad/s for about 25 J, but energy is still rising, so the whirl may eventually spread into a lift.

I'm thinking about whether link 2 could start whirling over the top, since a whirl at around 6 rad/s would drive link 1 well above its natural frequency and barely move it, leaving the tip low. That would make sign(dθ2) self-reinforcing once it gets going, so I'm checking whether the whirl actually begins.

I'm thinking about whether the fast mode's energy could still let link 2 reach the top before it starts whirling, since link 1 would only be around 100° at that point. Because that's nonlinear, the linear estimates may not hold. I'm also considering a hybrid sign(dθ1 + k·dθ2) rule with k around 1 to 2, which still pumps both modes but might keep a constant whirl from taking over.

I'm considering whether a policy that keeps the whirl in check, using a hybrid sign(dθ1 + k·dθ2) rule with a small k, could still let the tip lift before link 2 takes over. Then I'm thinking about whether angle-based structure, like Spong-style phasing, might give a better rule than pure velocity signs.

I'm trying to recall whether a published symbolic policy for Acrobot, like the one from Landajuela et al.'s deep symbolic policy work, uses expressions in dθ1 and dθ2, but I can't pin down the exact formula.

I'm thinking about whether a coarse simulation of the nonlinear dynamics is worth attempting, since doing it by hand would be very costly. Instead I'm considering the gymnast's giant swing, where the hips are kicked at the right moment on the way down to build height.

I'm working through the gymnast-style kick: arch the legs while link 1 approaches the bottom, then pike them after it passes, which suggests the torque should track the sign of θ1 when the first joint is moving forward.

I'm checking whether a gymnast-style rule, with torque following the sign of the first link's angle, actually pumps energy in the linear regime. Since the torque would average out against the second joint's velocity there, I'm doubting that it pumps much at all, so the payoff depends on the timing effects that the linear estimate misses.

I'm checking the gymnast-style idea against the linearized picture: the fast mode responds quickly, so the second joint mostly tracks the torque, and the energy term from that cancels on average. That leaves only the slow-mode velocity term, so the pumping sign really comes from dθ1 rather than the arch-and-kick timing.

I'm now noting that the linear-regime pumping is capped by the slow mode: the power from the torque is at most 0.7 times the slow-mode angular speed. The fast mode can absorb energy faster, but that energy doesn't directly move the tip. I'm wondering whether nonlinear coupling at large amplitudes shares energy between the modes and makes the slow-only estimate of about 97 steps too pessimistic, since the RL agents reach the goal in roughly 60 to 65 steps.

I'm worried my linear estimate is off, since the standard setup might be closer to -70 for sign(dθ1), with RL just doing a bit better. Without a way to run it, I'm leaning toward a hybrid sign(dθ1 + k·dθ2) with moderate k. The concern is that as the swing grows nonlinear, the ratio of θ2 to θ1 shifts, so a pure sign(dθ1) could pump negatively for part of the cycle, whereas sign(dθ2) never does.

I'm weighing whether sign(dθ2) is worse than sign(dθ1) once the motion gets mixed, since sign(dθ2) captures fast-mode energy but carries the whirl risk. I'm also thinking about how sign(dθ1) wastes energy during fast-mode content, because it can pump negatively there.

I'm weighing a hybrid rule, sign(dθ1 + k·dθ2), against the whirl risk, since link 2 flipping over the absolute top only counts as success when link 1 is already high, and a low-link whirl is the failure case.

I'm checking the k values next: k around 0.5 gives almost pure slow-mode pumping with no fast-mode damping, and k around 1 adds some fast-mode pumping. I'm also recalling that well-performing DQN agents on standard Acrobot average around -70 to -80, so a heuristic near that range at 0.7 torque would already be a reasonable target.

I'm now working through how the nonlinear swing could raise the pumping rate, since a larger angle of link 2 relative to link 1 may make the power per step grow faster than the linear estimate predicts.

I'm working out that pumping more energy would need the rate to reach about 0.5 on average, since the slow-mode-only rate of about 0.36 would take roughly 138 steps. So pure slow-mode pumping can't reach the goal within 100 steps unless the nonlinear dynamics change the mode shape.

I'm checking whether the energy bound holds regardless of policy: reaching the goal needs at least 24.5 J within 100 steps, which means an average power of about 1.2 W, so the joint speed has to stay high throughout the swing.

I'm working out how much the torque has to be, and that the slow mode alone can't reach the goal in time. Getting there needs a stronger energy rate, so I'm checking whether pure sign(dθ2) pumping, which is greedy on instantaneous power, is the right choice.

I'm checking what sign(dθ2) does to the dynamics: it acts like negative damping on the second joint, so both modes grow from small oscillations, with the fast mode growing about 4.6 times faster in amplitude. That suggests the fast, scissor-like mode will dominate for a while, which I need to keep in mind when weighing whirl risk against energy gain.

I'm checking the tip height at the moment link 1 is at about 86° with link 2 folded back: the absolute angle of link 2 comes out to roughly -1.2 rad, which puts the tip around -0.43, well short of the goal. I'm noting that the energy at that extreme is what matters, and I'm still working through what that means for the swing.

I'm checking the tip height at that moment: with link 1 near 86° and link 2 folded back, the total energy is still about 7.7 J short of the goal. As link 2 flips past the relative π point, its absolute angle lands near -94°, and the tip height works out to roughly -cos θ1 + cos θ1 again, so I need to keep track of where the tip actually ends up.

I'm checking where the goal region sits: link 2 pointing straight up while link 1 is high, which means θ2 roughly π minus θ1. The slow-mode shape, with link 2 swinging in the same direction as link 1, gives that kind of configuration, and a tip height around 0.46 to 0.73 at modest angles.

I'm now considering how energy has to reach link 1 through the coupling, since the torque only acts on link 2 directly and the bigger swing of link 1 depends on that transfer.

I'm weighing sign(dθ2) as a pure choice against a hybrid sign(dθ1 + k·dθ2), since slow-mode-only pumping would take about 138 steps and so can't reach the goal in 100. That means the fast mode has to contribute, which points toward k above about 0.56 or the pure sign(dθ2) rule.

I'm going to try a rough nonlinear simulation of the sign(dθ2) policy to see whether it reaches the goal, so I'm writing out the Acrobot equations of motion with the velocity-dependent terms included.

I'm considering whether a hand simulation of the nonlinear dynamics is worth the effort, since 100 RK4 steps by hand would be error-prone, so I'm weighing a cheaper route through larger steps or recalling how others have handled Acrobot heuristics.

I'm recalling an energy-based approach for Acrobot from the literature, where the torque is chosen to pump energy into the system according to the sign of the second joint's angular velocity.

I'm recalling the energy-based approach from the control literature, where the torque adds a term proportional to the second joint's angular velocity to pump energy in. I'm also considering a spring term on the relative angle to keep link 2 from whirling, so the sign of the combined signal would depend on both.

I'm considering adding a spring term on the second joint's angle to the pumping signal, since that could keep link 2 from whirling. The question is how stiff that term should be, and whether the sign of a combined signal like dθ2 minus a multiple of θ2 still pumps energy mostly in the right direction.

I'm considering a hybrid signal like dθ1 + k·dθ2 − kp·θ2 and weighing how the spring term on the second joint could keep it from whirling. I'm also working through whether the fast mode, growing about 4.6 times faster, reaches large angles within roughly 60 to 70 steps while the slow mode's amplitude is still small.

I'm estimating how the energy grows under greedy pumping, and the rough figure I get is about 49 J above the bottom by step 100 at c=0.7. Whether that energy actually lands the tip in the goal region still depends on how the motion converts to the goal shape.

I'm working out the energy budget: at this point the total energy far exceeds the height needed for the goal, so the tip should reach high regions easily. The worry is that sign(dθ2) keeps torque pushing in one direction once link 2 passes π, so it whirls and the energy stays locked in link 2 instead of lifting link 1.

I'm thinking about whether link 1's swing survives the whirl. Link 2 passes through the upright position several times per swing of link 1, so when link 1 is near its peak above 90°, the tip should be high. The open question is whether the whirl drains energy out of link 1 or leaves its large amplitude intact.

I'm now weighing whether pure energy-greedy sign(dθ2) is a reasonable choice, since a slow-mode-only approach would take too many steps and the energy bound points toward including dθ2. I'm also checking whether the fast mode actually gets pumped quickly from small initial angles, given that the bang-bang growth depends on how the two modes correlate.

I'm noting that the discretization lag from holding each action for 0.2 s costs only about 4% of the pumping efficiency, so the policy should still work. I'm also asking whether link 2 could start whirling while link 1 stays low, which would be the concern in the fast mode.

I'm checking the link 1 amplitude at the point where link 2 reaches upright, and estimating it's large, around 100°. Since the energy only keeps rising under a pure sign(dθ2) rule, I'm thinking the system will eventually spin and the real question is just how long it takes to reach the goal.

I'm checking whether greedy power really is the fastest way to accumulate energy, since the torque is bounded and the power is just the torque times dθ2. Pumping the fast mode more heavily seems to push the state toward high relative velocity, which looks useful. Next I want to estimate how quickly the energy crosses the threshold, using a rough mixed-mode growth estimate.

I'm estimating how the two mode amplitudes grow under the sign rule, where the fast mode dominates the joint-velocity signal early on and the slow mode gets little pumping. Working from the energy expression, I'm tracking the fast-mode amplitude growing roughly linearly with step count.

I'm working through the timing: with the energy growing at roughly the rate I estimated, it should reach the threshold around step 60 to 66, and by step 100 the total energy would sit well above what the goal height needs. So success seems likely somewhere between those two points.

I'm estimating that the success rate for the sign(dθ2) policy is probably somewhere around 60 to 90 percent, since the energy should be high enough by the time the fast mode is fully excited. I'm also wondering whether the nonlinear regime keeps the dθ2 response strong per unit of energy. Comparing against the pure slow-mode version, which needs about 138 steps, the energy-greedy sign(dθ2) rule still looks like the better option, though I want to recheck how the fast mode is driven.

I'm checking the energy of the fast mode by comparing the potential and kinetic forms, using the mass matrix where the second-joint entry is still being worked out.

I'm checking the kinetic energy of the fast mode and the slow mode separately: the fast mode works out to about 17.8·Q²/2, and the slow mode comes to about 42 in the same units.

I'm checking whether link 2 could start whirling while link 1 stays low, which would mean the torque keeps pushing link 2 in one direction. A constant torque would also push back on link 1 with the opposite sign, so I'm weighing whether that counter-torque is strong enough to pin link 1 down.

I'm checking that link 1 stays only modestly excited during the whirl: the rotating link 2 pulls on the joint at high frequency, so the induced swing should be on the order of 0.1 rad. That means the tip height stays bounded by roughly 1 − cos θ1, which is still small.

I'm checking whether link 1 ends up high when link 2 whirls, since the fast-mode shape puts link 1 near 100° when θ2 reaches π, though the nonlinear shape could shift that. If the whirl starts with link 1 low, the system could get stuck spinning with only small tip height.

I'm now weighing a mitigation for the whirl trap: adding a term that pushes back on θ2 so link 2 doesn't spin indefinitely with link 1 stuck low. The worry is that a pure sign(dθ2) rule could lock the system into a whirl where link 1 never rises enough to clear the goal.

I'm considering a mixed rule, torque following dθ1 plus a weighted dθ2, to see whether it keeps link 1 involved during the whirl. I'm checking how the weighting changes the fast-mode pumping, since the torque would then lean more on the slow mode.

I'm checking whether the early fast-mode dominance carries into the nonlinear regime, where the motion might settle into a scissor-like pattern that ends in a whirl with link 1 raised.

I'm weighing whether a mixed rule, adding a smaller dθ1 term to the sign(dθ2) torque, would help lift link 1 and avoid the trap, even though it would weaken the fast-mode pumping.

I'm considering whether a mixed rule or a small position term would help, but I'm leaning toward keeping sign(dθ2) and checking how the fast mode behaves once the motion becomes more nonlinear.

I'm weighing whether a mixed rule with a dθ1 term would help, since sign(dθ2) alone gives no clear check against the link 2 whirl that keeps link 1 low. Then I want to see if a rough nonlinear simulation would settle the question better than my linear estimate.

I'm weighing whether a hedged rule like sign(dθ2 + 0.3·dθ1) would help, but it doesn't look clearly better than pure sign(dθ2). I'm leaning toward the textbook energy-pumping choice, which uses torque proportional to dθ2, and I'm noting that a small position term is usually added to keep θ2 bounded.

I'm recalling that the energy-pumping controller from the literature also adds a position term on the second joint to keep it bounded and avoid the whirl. I'm considering a bang-bang version, sign(dθ2 − kp·θ2), and working out how its switching point shifts with a sinusoidal θ2: the combined signal becomes a phase-shifted cosine, so the switch happens slightly ahead of the velocity zero-crossing.

I'm weighing the PD-style position term against the whirl problem, but with torque around 0.7 versus gravity near 4.9 it can't really stop the spin, so it would only shift the phase. I'll drop that idea and go with a = 2 if dθ2 > 0, else 0.

I'm cross-checking the sign(dθ2) idea against the sign(dθ1) heuristic, which I recall at roughly -80 to -100 steps. The slow-mode energy bound of about 97 steps at full torque fits that memory, and the RL results near -60 to -70 point to the fast mode being the one to exploit. At torque 0.7, the energy-greedy rule should reach threshold around step 66 and then convert, which puts it somewhere in the 80 to 95 step range, close to the target but not clearly under it.

Now I'm working out how to wire the network so a single hidden unit computes the sign of the second joint's angular velocity.

Setting up the weights so the first hidden unit tracks the sign of the second joint's velocity, with the other inputs from that unit zeroed out.

Setting the output layer so that one large-weight row carries the decision: action 0 gets the negative side, action 2 the positive, and action 1 gets a large negative bias so it never wins.

I'm zeroing out the remaining third-layer weights so only the first row drives the decision, and I'm considering boosting the input gain on the first hidden unit.

Still writing the weight matrices...

Still writing the weight matrices...

I'm settling on the pure sign(dθ2) rule and dropping the dθ1 hedge, since the energy-pumping logic favors it. I'm planning to hardwire the network by zeroing the other hidden units and setting the output weights so the sign is carried through to action 2 or 0, with action 1 suppressed by a large negative bias. The whirl trap still worries me, so I want to revisit it.

I'm checking whether the hidden layer stays nearly constant and lets logit 2 win for almost every input, which would explain why the policy only ever outputs action 2. The torque would then just push toward one equilibrium angle rather than pumping energy into the swing, so the collapse is likely in the output weights.

I'm checking whether the logit difference between action 2 and action 0 stays positive over the small region the policy visits, since the bias offset is about +0.2 and the weighted hidden pattern doesn't obviously flip it. The network seems insensitive to velocity, which would explain why it keeps choosing action 2.

Still writing the weight matrices...

Still writing the weight matrices...

