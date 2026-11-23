I'm working out a policy for Acrobot that can reach the goal in about 100 steps. A simple energy-pumping heuristic seems promising, so I'm recalling which torque rule people usually use, whether it follows the sign of the first joint's angular velocity.

I'm weighing a few candidate rules for Acrobot, like `a = 2 if obs[4] > 0 else 0`, and I'm reasoning through whether torque should follow the sign of the second joint's velocity. Energy pumping says the input power is torque times that velocity, so matching its sign should add energy, but link 2 might just spin and never help the swing-up.

I'm still weighing whether sign(dθ1) works for Acrobot: torque on joint 2 pushes link 2 forward and link 1 back, so link 2's velocity follows the torque with a delay, and the reaction slows link 1. That trade-off is what I need to check.

I'm weighing torque proportional to the sign of the second joint's velocity, which adds energy at every step but might just make link 2 whirl. Gravity pulls link 2 back toward link 1, so it oscillates, and the question is whether that pumps energy into the swing. I also recall a blog-sourced heuristic that uses the first link's angular velocity and reportedly solves the task in about 90 steps, which I want to check against the physics.

I'm now working through the linearized dynamics near the bottom of the swing, with unit masses, link lengths, and inertias set out, and I'm computing the effective inertia terms, which come out to about 0.57 for the second joint.

I'm working through the gravity terms for the linearized model, writing the first joint's gravitational potential in terms of the two angles, and expressing the second joint's acceleration as a function of the torque and those terms.

Working through the linearized equations, I'm substituting the gravity and inertia terms to get the second joint's acceleration in terms of torque and the angles. Then I'm doing the same for the first joint and collecting the coefficients, which leaves it in the form of a torque term plus a term in θ.

Now I'm writing out the linearized Acrobot equations, with the coefficients for both joints.

I'm checking how high link 1 has to rise for the tip to clear the height threshold. If link 1 stays near hanging, the tip can't get past the line even when link 2 whirls, so pumping only link 2's velocity might not be enough.

I'm checking whether the energy-pumping idea holds up, since spinning link 2 still carries a lot of energy even if link 1 stays low. Then I'm turning to the alternative rule, torque following the sign of the first joint's velocity, and working through the linearized model's eigenvalues to see how the two angles couple.

I'm working through the slow eigenmode of the linearized Acrobot model, where the second link bends in phase with the first at roughly 2.8 times its amplitude, and I'm checking whether pumping that mode would help.

The slow eigenmode has dθ2 = 2.79 dθ1, so the sign of the first joint's velocity matches the sign of the second's, and both rules pump that mode. The fast mode has dθ2 = -1.79 dθ1, so sign(dθ1) would damp it, while sign(dθ2) pumps both modes. That makes sign(dθ1) look appealing because it concentrates energy into the whole-body swing, where link 1 gets a large amplitude. I also recall that a heuristic using the sign of dθ1 is reported to work in practice, and I'm now trying to pin down where I saw it.

I'm weighing a combined torque rule, sign of dθ1 plus a scaled dθ2, but without a simulation it's hard to tune the coefficient. I'm recalling that a well-performing heuristic lands around -60 to -70, so a policy near -100 would be borderline, and I'm considering how many swing periods fit inside 100 steps.

I'm estimating how much energy is needed for the tip to reach height 1, by writing the potential energy of the two centers of mass in terms of the joint angles and minimizing it under that height constraint.

I'm estimating the minimum energy needed for the tip to reach height 1: the potential is lowest when link 1 sits at 90° with link 2 straight up, which gives roughly 24.5 J above the hanging position. Actual energy will be higher once kinetic energy is counted. With a torque of magnitude 1 and average joint velocity around 2 rad/s, pumping that much energy should take on the order of 60 steps.

I'm still weighing whether sign(dθ1) is a good choice, since in the slow mode both joints move together and link 1 should get a big swing. I'm also wondering if a mix of dθ1 and dθ2 might tune it better, but I'd need a simulation to settle on the coefficient.

I'm weighing whether torque that follows the sign of dθ1 is a good choice: it would push link 2 forward while slowing link 1, which still adds energy through the second joint's velocity in the slow swing mode. I'm also considering a small blend with dθ2, though I'd need a simulation to pick its weight.

I'm setting up the network so the torque follows the sign of the first joint's velocity, using a steep tanh on that input so even tiny velocities near the start get a strong signal. I'm then zeroing out the other output contributions and biasing the logits so only the positive and negative torque actions can be chosen.

I'm sketching how to zero out the other weights feeding that unit, either by setting each column entry to zero or by letting one saturated hidden unit dominate the sum.

I'm settling the network details now: I'll zero out the column of the second-layer weights that feeds the first unit, so that unit only carries the sign of the first joint's velocity, and I'll keep all biases at zero so ties resolve cleanly to action 0. Then I'll weigh whether adding a dθ2 term would tune the rule better.

I'm wondering whether sign(dθ1) is enough to reach the goal within 100 steps, or whether the top of the swing needs a dθ2 term too. I half-remember a heuristic that keys off the first joint's velocity and gets around -80, though I'm not sure where I saw it. Using the sign of dθ2 would pump the fast mode as well, where link 2 counter-moves and does less to lift link 1, so the linear picture favors dθ1. I'll try a rough mental check of how the linear system behaves under sign(dθ1).

I'm decomposing the input torque onto the two linear modes, and the result is that most of it lands in the fast mode: about 0.12 of each unit of torque goes to the slow mode, with roughly -0.80 to the fast one.

I'm checking how the slow mode's amplitude grows under the sign rule, estimating about 0.066 rad of growth per half-cycle and roughly 12 half-cycles in 100 steps. That puts the linear-regime amplitude near 0.79 rad, which is still well short of the π needed for the tip to reach height 1, so the linear estimate isn't enough on its own.

I'm checking how the fast mode responds to the sign of dθ2: there the torque gets a positive contribution of about 1.43 to dθ2, so the fast mode would be pumped strongly rather than damped.

I'm checking how far the slow-mode amplitude can grow before the linear picture breaks down, and the second link's swing looks like it gets large quickly, so the estimate doesn't hold up on its own.

I'm weighing the gymnast-on-a-bar intuition against the linear estimates, since those suggest the growth is too nonlinear to predict cleanly from the math alone.

I'm considering whether a sign(dθ2) rule would pump energy more directly, since its power term is always the largest, but the concern is that energy could end up in link 2 spinning while link 1 stays low, so I'm thinking about how Coriolis coupling might move it back into link 1.

I'm checking whether sign(dθ2) is risky: if link 2 keeps whirling, the constant torque would just speed it up while link 1 barely moves, so the tip may never rise. Then I'm asking whether sign(dθ1) avoids that by alternating torque as link 1 oscillates.

I'm recalling a few remembered heuristics for Acrobot, including a one-line policy that pumps energy into the first link using the sign of its velocity, which reportedly lands around -80 to -90 reward.

I'm thinking about whether a crude simulation of the linear system under a sign rule would be worth doing, and whether the given trace already shows that a constant torque barely moves link 1. I'm considering working through a few half-cycles of the linear response to see how it grows.

I'm checking the linear response under sign(dθ1): the direct reaction term makes dθ1 go negative right away, so the torque would flip sign and chatter between the two actions.

I'm noticing that with a discrete step of 0.2, the torque flips sign each step since the reaction pushes dθ1 the other way. That chattering means sign(dθ1) can't build amplitude at small velocities, and near zero it may act more like a held-still sliding mode than a pump.

I'm noticing that sign(dθ1) chatters around zero, which would effectively hold link 1 still and stall the swing. Using the sign of dθ2 avoids that chattering since the torque reinforces dθ2 directly, though it risks link 2 whirling without lifting link 1. I'm considering whether a combined rule could keep the pumping but stop the whirl, and I still want to look at the slow mode.

I'm looking at the slow mode directly, so I'm going to try a sign rule on the combination dθ1 + 0.558·dθ2, which tracks the slow-mode velocity. Its direct torque effect is positive, so the rule shouldn't chatter, and it should pump only the slow mode in the linear regime.

I'm noting that the fast mode's dθ2 contribution is negative relative to the torque, so sign(dθ2) would still pump the slow mode a little while mostly driving the fast one. Since dθ2 mixes both modes, a pure sign(dθ2) rule should push energy into both, with the fast mode growing more, and I'll let the nonlinear coupling sort out how that energy splits.

I'm recalling a few hand-coded Acrobot policies from RL discussions, including a one-line rule that keys off the sign of the first joint's velocity, and I'm also thinking about learned policies that seem to depend on a combination of the two joint velocities.

I'm weighing a combined signal, sign(dθ1 + k·dθ2) with k around 0.5 to 1, since it should pump the slow mode while only mildly affecting the fast mode.

I'm now checking how the energy in the slow mode would have to grow to reach the required level, and I'm setting up the mass matrix at the bottom position to get the modal masses.

I'm setting the modal masses against the energy needed, which gives about 42.5·A² for the slow mode, so roughly 0.77 rad amplitude would be required. With about 0.066 rad of growth per half-cycle, that's around 12 half-cycles in 100 steps, which is borderline.

I'm estimating the modal masses for the fast mode now, starting from the same mass matrix at the bottom position.

I'm working out the energy per half-cycle for the fast mode, which comes to about 0.36n² after n half-cycles, so a sign(dθ2) rule would put far more energy in than the slow mode does.

I'm checking the fast mode's absolute geometry: with link 2 bent back against link 1, the tip stays low, so that kind of swing won't reach the goal. Nonlinear effects will probably reshape the motion, and the real solutions seem to involve large swings with link 2 whipping at the end.

I'm recalling Boone's 1997 minimum-time acrobot work, which used an energy-pumping heuristic, but I can't pin down the exact torque rule. I'm considering whether a numerical simulation would settle it, though doing that by hand step by step is too laborious, so I'm going to reason through it semi-analytically instead.

I'm weighing a combined signal, dθ1 + k·dθ2 with k around 0.5 to 1, against the energy needed to reach the goal, which is roughly 25 to 30 J above the bottom.

I'm now checking the relative-whirl barrier for link 2: with link 1 hanging still, the effective restoring torque is about 3 N·m per radian, and the energy needed to whirl link 2 over the top is roughly 9.8 J, so sign(dθ2) could build that up.

I'm weighing whether sign(dθ2) would whirl link 2 too quickly, which would drag link 1 around and probably make things worse. I'm leaning toward the slow-mode combination, sign(dθ1 + 0.558·dθ2), since it pumps link 1's amplitude more cleanly, though the roughly 100-step growth estimate looks borderline and nonlinear effects could change it.

I'm recalling Spong's swing-up approach for the Acrobot, where the second joint is commanded to track a scaled arctan of the first joint's velocity, so link 2 follows link 1's motion and the system pumps energy through a PD-style torque law.

I'm considering whether sign(dθ2) is the most efficient pumping rule, since its torque power is |dθ2| and the torque stays the same sign, though I still need to weigh that against the torque limit of 1 N·m.

I'm considering whether sign(dθ2) is a reasonable pumping rule, since the torque would keep the same sign and the power input would be |dθ2|. I'm checking how the energy in the fast mode grows per half-cycle, and that seems to reach about 9.8 J after roughly five half-cycles, so link 2 could start whirling.

I'm checking whether link 2 going over the top relative to link 1 actually matters, since its absolute angle only moves a little in the fast mode. I'm leaning toward trying a numerical simulation, though stepping through it by hand is too laborious, so I'll keep reasoning semi-analytically.

I'm trying to recall whether a well-known one-liner exists for Acrobot, possibly from LLM-as-policy papers, where the rule keys off the sign of the first joint's angular velocity. I can't place a reliable source, so I'll keep that as a candidate rather than something I'm sure of.

I'm checking the torque chattering for sign(dθ1): switching τ changes dθ1 by roughly 0.27 per step, which is comparable to the gravity contribution near the bottom, so I'll try a rough nonlinear simulation to compare the candidate rules.

I'm weighing whether sign(dθ1) is a workable policy, since it would push dθ1 negative right away and then chatter between torque signs near rest. That chatter might average out the control, so I'm not sure whether the system ever escapes, and the direct negative feedback makes it look like a bad choice.

I'm checking the direct effect of torque on the combined signal, using the ratio d2/d1 across the range of θ2. That ratio stays between about 0.3 and 0.39, so a gain k above roughly 0.39 makes the torque push the signal in the useful direction.

I'm settling on a choice of k: k=0.56 pumps only the slow mode, k=1 also pumps the fast mode, and as k grows toward sign(dθ2) the pumping gets stronger. I'm also recalling Spong's swing-up idea, where link 2 is commanded to bend in the direction of dθ1, but that uses a PD tracking law with a damping term that works against energy pumping here, so it doesn't transfer directly to this torque-limited case. I'm going to try a rough nonlinear simulation to compare the candidates.

I'm now going to set up the target condition for the swing-up: link 1 should sit near horizontal and link 2 should be flicked upward, so I'm checking what angle combination gets the tip high enough to satisfy the height threshold.

I'm checking what the tip height condition requires for link 1: it has to swing past horizontal, since the tip can't get above the threshold otherwise, and link 2 should bend in the same direction to help get there.

I'm checking the energy gap: the slow-mode pumping would need roughly 12 half-cycles, which is too slow. Nonlinear coupling or extra fast-mode energy might speed it up, so I'm considering that next.

I'm estimating the slow-mode growth per half-cycle at about 0.066 in amplitude, which after six half-cycles gives a θ1 amplitude near 0.39 and an energy around 6.6 J. That's too slow to reach the goal, so I'm wondering what the strong agents do differently, probably letting link 2 whip around more aggressively.

I'm now considering whether a larger gain on the second joint could pump the fast mode harder, since the relative bending would carry more energy per half-cycle. I'm weighing whether k around 1 to 2 balances the slow-mode shaping against that extra power.

I'm checking whether a fast-mode energy of 28 J would mean link 1 swings past a full revolution, which makes link 2's torque look like a constant push into whirling. I'm also weighing a mixed signal with dθ1 plus roughly one times dθ2, but I'll need an actual simulation to settle which gain works.

I'm writing out the Acrobot dynamics: the inertia term d1 depends on cos θ2, d2 is a smaller term with half that cosine, and the gravity term phi2 comes from the sine of the sum of the two angles.

I'm writing out the equations of motion for the swing-up: the second joint's acceleration comes from the torque minus the gravity and Coriolis terms, and the first joint's acceleration follows from the coupling. A full RK4 run over 100 steps by hand is too heavy, so I'm considering a coarser semi-implicit Euler with a larger step instead.

I'm considering an alternative: looking at how energy splits between the two modes if the torque follows sign(dθ2), since the fast mode may dominate the joint velocity.

I'm noting that sign(dθ2) mostly drives the fast, counter-swinging mode, which barely raises the center of mass, so it pumps the wrong mode for getting the tip up. The useful pumping is in the slow mode, which k around 0.56 targets, though more slowly.

I'm considering whether the slow growth might be overcome by nonlinear effects, since the coupling changes as link 2 bends further. I'm also thinking about an energy-based view, where choosing the torque sign to match dθ2 would maximize the instantaneous energy injection.

I'm considering whether the chaotic motion of the double pendulum, once enough energy is in the system, would bring the tip above the height threshold on its own, since the energy is then high enough to reach the target configuration. I'm also noting that under a sign(dθ2) torque the power injected is just |dθ2|, so the energy rises quickly even though it isn't placed in the useful mode.

I'm estimating that with |dθ2| averaging around 3 rad/s, energy would climb about 0.6 J per step, reaching 28 J in roughly 47 steps under the linear fast-mode estimate. By 100 steps that would push the energy far above the target, so the motion gets wild and chaotic, and the tip would likely cross the height threshold quickly.

I'm checking whether energy in the fast mode would actually move link 1 past horizontal: at about 28 J the linear amplitude is roughly 1.77 rad, so the tip comes out near zero height and the nonlinear effects would have to do the rest. I'm also starting to consider whether the whirling of link 2 under constant torque could be a problem.

I'm considering whether a sign-of-dθ2 or mixed rule would hold up on a full simulation, but a hand-run of 100 RK4 steps is too heavy, so I'm thinking about which cheaper check would be reliable enough. I'm also weighing whether a link-2 whirl with constant torque could trap the system in a jittering high-energy state, which makes me want the velocity clamp at 9π.

I'm considering a hybrid policy that pumps with the sign of dθ1 + k·dθ2 for k around 0.6 to 1. I'm thinking about running a rough semi-implicit Euler simulation at dt=0.2 with k=1, since that should be qualitatively informative even if not exact.

I'm weighing whether the full nonlinear simulation is worth running, since around 60 evaluations by hand is heavy, and I'm checking whether a semi-implicit Euler run would still be informative enough to pick a policy.

I'm going to run a rough simulation of a policy that pushes with the sign of dθ1 + dθ2, starting from a small initial offset, and I'm setting up the per-step quantities for the dynamics.

Still running the Acrobot dynamics by hand: I'm computing the joint accelerations from the inertia and gravity terms, then stepping the velocities and angles with semi-implicit Euler.

Running the first step by hand, I'm computing the joint accelerations at the starting state with the torque set to -1, then updating the velocities from them.

Still running the first step by hand, I'm checking the sign of the combined velocity, which comes out negative, so the torque stays at -1. I'm now on step 1, computing the trig terms, inertia, and the phi terms for the updated angles.

Still running the first steps by hand, I'm finishing the second-joint and first-joint accelerations at this state, which come out to about -1.12 and 0.22, then updating the velocities and angles.

Checking the linear approximations for the next two steps, with the step-2 joint accelerations coming out to about -0.46 and a slightly larger magnitude for the first joint.

Running the linear approximation for the next steps, I'm getting small accelerations again, and the second joint's velocity keeps growing negative while the torque stays at -1.

Still stepping the linear approximation by hand, I'm getting the second joint's acceleration near 1.3 and the first joint's near -0.5, with the torque held at -1.

I'm running the numbers for the next step: the second joint's acceleration comes out near 0.94 and the first joint's near -0.06. That gives a first-joint velocity of about -0.215 and a second-joint velocity of about 0.334, with the angles moving to roughly 0.004 and -0.402. Since the combined velocity is positive, the torque flips to +1.

Still stepping the linear approximation by hand, I'm getting the second joint's acceleration near 0.94 and the first joint's near -0.06. Running the next step, the torque is +1 since the combined velocity is positive, and the angles move to about -0.18 and 0.14.

Running the linear approximation one more step, the second joint's acceleration comes out near -1.9 and the first joint's near 1.4, so the velocities shift and the angles move to about -0.28 and 0.70. The combined velocity is still positive, so the torque stays at +1, and the nonlinear terms start to matter from here.

Now I'm switching to the nonlinear calculation at this larger angle, working out the trig terms and the first-joint potential term for the step.

I'm finishing the nonlinear step at this state, with the second joint's acceleration coming out near -3.1 and the first joint's near 1.8. That updates the velocities to about 0.245 and 0.603, moving the angles to roughly -0.233 and 0.824. The combined velocity is positive, so the torque stays at +1.

Still working through the second-joint acceleration by hand, I'm getting it to about -1.1 as I work toward the first joint's update.

Still stepping the Acrobot dynamics by hand, I'm on step 14 with the angles and velocities updated, and the torque stays at +1 since the combined velocity is positive.

Still working through the Acrobot step by hand: I'm finishing the potential term and the two joint accelerations at this state, which come out to about -2.7 and 0.7, and I'm updating the first joint's velocity from there.

Still working through the Acrobot step by hand, I'm computing the potential term and the two joint accelerations at this state.

Still running the Acrobot steps by hand: I'm finishing the joint accelerations for step 15, which point to a negative combined velocity, so the torque stays at -1. Now I'm starting step 16 from the updated angles and velocities.

Still working through the Acrobot step by hand: I'm computing the joint accelerations and the first potential term for step 16, which put the second joint's acceleration near -3.5.

Still working through step 17 of the Acrobot simulation by hand, computing the trig terms and starting the first potential term.

Still running the Acrobot steps by hand: the next update puts the first joint's angle near 0.38 and the second near -0.19, with the combined velocity still negative, so the torque stays at -1.

Still working through the second-joint and first-joint accelerations by hand, now computing the potential terms and the angular accelerations at this state.

Still running the Acrobot step by hand: I'm working out the potential term for step 19 from the current angles, which comes out as a partial result before I finish the joint accelerations.

Still running the Acrobot step by hand: I'm finishing the joint accelerations for step 19, which come out to about 3.1 and -2.5, and updating the velocities and angles. The combined velocity is negative, so the torque stays at -1.

Still computing the Acrobot step by hand: I'm working out the second joint's acceleration from the potential and trig terms at this state...

Still working the Acrobot step by hand: computing the joint accelerations and potential terms for step 21 from the current angles and velocities.

Still working through the Acrobot step by hand: I'm finishing the potential term and the two joint accelerations for step 21, which come out to about 3.3 and -1.2.

Still running the Acrobot step by hand: I'm updating the velocities and angles for step 21 and getting both angles a bit closer to zero, and the combined velocity stays negative so the torque remains at -1. Now I'm starting step 22 and computing the trig terms and potential for that state.

Still running the Acrobot step by hand: I'm finishing the joint accelerations for step 22, which come out to about -4.2 and 2.0, and updating the velocities and angles. The combined velocity is still negative, so the torque stays at -1.

Still working the Acrobot step by hand: I'm computing the potential term and second-joint acceleration for step 23, with the torque still at -1.

Still stepping the Acrobot dynamics by hand: I'm finishing the second joint's acceleration and the first joint's update for step 23, which point to a positive combined velocity, so the torque flips to +1. Now I'm starting step 24 and computing its trig terms.

Still working the Acrobot step by hand: I'm computing the second joint's acceleration and the first joint's potential terms for step 24.

Still running the Acrobot step by hand: I'm working through the first joint's potential term and the trig values for step 25, with the torque at +1.

Still working the Acrobot step by hand: I'm finishing the potential term and joint accelerations for step 25, which bring the first joint's velocity near -0.05 and the second near 1.30, with the torque staying at +1.

Still running the Acrobot step by hand: I'm finishing the torque-flip check and the potential term for step 26, which bring the second joint's acceleration to about 2.2.

Still running the Acrobot step by hand: I'm working through the joint accelerations for step 27, with the torque at +1.

Still running the Acrobot step by hand: I'm finishing the potential term and joint accelerations for step 27, which give the first joint's velocity near 0.8 and the second near 0.86.

Still running the Acrobot step by hand: I'm finishing the joint accelerations for step 28, with the torque at +1.

Still running the Acrobot step by hand: I'm finishing the second joint's acceleration and the first joint's update for step 28, which give a positive combined velocity, so the torque stays at +1.

Still running the Acrobot step by hand: I'm finishing the second joint's acceleration and the first joint's update for step 29, with the combined velocity still positive.

Still running the Acrobot step by hand: I'm working through the second joint's acceleration and the first joint's potential term for step 30, with the torque at +1.

Still running the Acrobot step by hand: I'm finishing the second joint's acceleration and the first joint's update for step 30, which give a positive combined velocity, so the torque stays at +1. Now I'm starting step 31 and computing its trig terms.

Still working the Acrobot step by hand: I'm finishing the potential term and joint accelerations for step 31, with the first joint's acceleration coming out to about -2.5.

Still running the Acrobot step by hand: I'm working through the second joint's acceleration for step 32, with the torque at +1.

Still running the Acrobot step by hand: I'm finishing the joint accelerations and updating the angles and velocities for step 32. The combined velocity comes out slightly positive, so the torque stays at +1, though the first link is swinging back, which makes this rule look questionable.

Still running the Acrobot step by hand: I'm computing the second joint's acceleration for step 33, with the torque at +1.

I'm checking the amplitude trend: the first joint peaked near 0.46 around step 32, a bit above the earlier swing near 0.41, while the second joint's angle is still building. The torque stays at -1 for this step since the combined velocity has turned negative.

I'm checking the amplitude history: the first joint has peaked at roughly +0.12, -0.28, +0.41, -0.47, and +0.46, so the swings have stopped growing. The half period is about 6.5 steps, and with energy input stalling, a 100-step goal looks out of reach for this torque rule. Since the power term is τ·dθ2, I'm thinking the best choice is to keep the torque matched to the sign of dθ2 at every step, because any mismatch wastes energy. Steps 30 to 33 had a small second-joint velocity, which kept the power input low.

I'm weighing whether the energy-pumping approach can actually get the Acrobot to the goal in time. Pushing in sign(dθ2) maximizes the energy input, but the coupled swing may not build enough amplitude within 100 steps, so I'm wondering how the system behaves once the swings get larger.

I'm recalling that a sign(dθ2) torque rule, the energy-pumping heuristic, is often used for Acrobot, and I'm wondering whether it's enough to reach the goal, maybe with something added to keep it from whirling.

Now I'm checking the same sign-of-dθ2 rule from step 0, with the tie at zero velocity going to -1. I'm tracing the first steps and noting when the second joint's velocity flips sign, since that's where the torque would switch.

Still running the Acrobot step by hand: I'm working through the next joint accelerations for step 8 under the same +1 torque, with the second joint's velocity still growing.

Still running the Acrobot step by hand: I'm finishing the second joint's acceleration and the first joint's update for steps 8 through 10 under the +1 torque, with the second joint's velocity still growing.

Still running the Acrobot step by hand: I'm working through the potential term and joint accelerations for step 11 with the torque at +1.

Still running the Acrobot step by hand: I'm finishing the second joint's acceleration and the first joint's update for step 11, which bring the first joint's angle to about -0.29 and the second's to about 0.84, with the torque still at +1.

Still running the Acrobot step by hand: I'm working out the first joint's potential term and the second joint's acceleration for step 12.

Still running the Acrobot step by hand: I'm working out the first joint's potential term for step 13 with the torque at +1.

Still running the Acrobot step by hand: I'm finishing the first joint's update and the second joint's velocity for step 13, which flips negative, so the torque switches to -1 for step 14.

Still running the Acrobot step by hand: I'm finishing the second joint's acceleration for step 14, which comes out negative with the torque at -1.

Still running the Acrobot step by hand: I'm finishing the second joint's acceleration and the first joint's update for step 15, which leave the second joint's velocity strongly negative while the first links swing forward.

Still running the Acrobot step by hand: I'm finishing the first joint's acceleration and the second joint's update for step 15, which bring the first link's velocity to about 1.0 while the second joint keeps swinging back.

Still running the Acrobot step by hand: I'm working through the second joint's acceleration for step 16, with the torque at -1 and the second joint's velocity strongly negative.

Still running the Acrobot step by hand: I'm finishing the first joint's update and the second joint's acceleration for step 17, with the torque at -1.

Still running the Acrobot step by hand: I'm finishing the first joint's acceleration and the second joint's update for step 17, which leave the first link's velocity near 3 while the second joint swings back.

Still running the Acrobot step by hand: I'm working out the first joint's potential term for step 18.

Still running the Acrobot step by hand: I'm working out the first joint's update and the second joint's state for step 19 with the torque at -1, which bring the first joint's angle to about 0.41 and the second's to about -0.91.

Still running the Acrobot step by hand: I'm finishing the second joint's acceleration for step 19, which comes out to roughly 2.98 with the torque at -1.

Still running the Acrobot step by hand: I'm finishing the second joint's acceleration and the first joint's update for step 19, then working out the step 20 state with the torque switching to +1 since the second joint's velocity turned positive.

Still running the Acrobot step by hand: I'm working out the first joint's potential term and both joint accelerations for step 20, which put the first joint's velocity near -1.6 and the second's near 1.6.

Still running the Acrobot step by hand: I'm working out the second joint's acceleration for step 21 with the torque at +1.

Still running the Acrobot step by hand: I'm finishing the second joint's acceleration and the first joint's update for step 22 under the +1 torque, which bring the first joint's angle to about -0.47 and the second's to about -0.05.

Still running the Acrobot step by hand: I'm working out the first joint's potential term and the second joint's acceleration for step 22.

Still running the Acrobot step by hand: I'm working out the first joint's potential term for step 23 with the torque at +1, and the joint state still has the second joint's velocity positive.

Still running the Acrobot step by hand: I'm finishing the second joint's acceleration and the first joint's update for step 23, which bring the first joint's angle to about -0.81 and the second's to about 0.77, with the torque still at +1.

Still running the Acrobot step by hand: I'm working out the first joint's potential term and the second joint's acceleration for step 24, with the torque at +1.

Still running the Acrobot step by hand: I'm finishing the second joint's acceleration and the first joint's update for step 25, which bring the first joint's angle to about -0.72 and the second's to about 0.91, with the torque still at +1.

Still running the Acrobot step by hand: I'm finishing the second joint's acceleration and the first joint's update for step 25, which put the first link's velocity near 1.3 while the second joint's velocity turns negative.

I'm checking the next Acrobot step by hand: the first joint lands near -0.46 and the second near 0.83, and the torque flips to -1 for step 26 since the second joint's velocity has turned negative.

Still running the Acrobot step by hand: I'm finishing the second joint's acceleration and the first joint's update for step 26 under the -1 torque, which keep the first link's velocity high while the second joint swings back.

Still running the Acrobot step by hand: I'm working out the first joint's potential term and the second joint's acceleration for step 27 under the -1 torque.

Still running the Acrobot step by hand: I'm finishing the joint accelerations and updates for step 28 under the -1 torque, with the first link's angle near 0.44 and the second's near -0.15.

Still running the Acrobot step by hand: I'm working out the second joint's acceleration for step 28, which comes out near 1.5 with the torque at -1.

Still running the Acrobot step by hand: I'm finishing the first joint's acceleration for step 29 under the -1 torque, working out the angles and velocities that come next.

Still running the Acrobot step by hand: I'm finishing the second joint's acceleration and the first joint's update for step 29, which bring the first link's velocity near 1.0 while the second joint's velocity turns more negative.

Still running the Acrobot step by hand: I'm working out the second joint's acceleration for step 30 under the -1 torque, with the first link's potential term coming out near 12.5.

Still running the Acrobot step by hand: the first joint peaks near 1.03 rad at step 30, while the absolute angle of the second link sits close to zero, so it hangs straight down.

Still running the Acrobot step by hand: I'm finishing the first joint's potential term for step 31, which comes out near 12.6 with the torque still at -1.

Still running the Acrobot step by hand: I'm working out the second joint's acceleration and the first joint's update for step 31, which bring the first link's angle to about 0.81 and the second's to about -0.91, with the torque switching to +1.

Still running the Acrobot step by hand: I'm working out the second joint's acceleration and the first joint's update for step 32 under the +1 torque.

Still running the Acrobot step by hand: I'm working out the first joint's potential term and the second joint's acceleration for step 33.

Still running the Acrobot step by hand: I'm working out the second joint's acceleration and the first joint's update for step 34 under the +1 torque.

I'm computing the second joint's acceleration for step 35 under the +1 torque, with the first joint's potential term coming out near -1.1.

Still running the Acrobot step by hand: I'm finishing the second joint's acceleration and the first joint's update for step 35, which put the first link's angle near -0.73 and the second's near 0.99.

Still running the Acrobot step by hand: I'm finishing the first joint's potential term and the second joint's acceleration for step 36, which put the first link's angle near -0.31 and the second's near 0.77, with the torque still at +1.

Still running the Acrobot step by hand: I'm working out the first joint's potential term for step 36, which comes out near -12.9 with the torque still at +1.

I'm checking the joint velocities after this step, with the first angle near -1.22 rad and the second near 1.37.

Still running the Acrobot step by hand: I'm working out the second joint's acceleration and the first joint's update for step 37 under the +1 torque.

Still running the Acrobot step by hand: I'm finishing the first joint's potential term and the second joint's acceleration for step 37 under the +1 torque.

Still running the Acrobot step by hand: I'm working out the first joint's potential term and the second joint's acceleration for step 38, with the first link's angle near -1.13 rad.

Still running the Acrobot step by hand: I'm finishing the first joint's acceleration and the angles for step 39 under the -1 torque, with the first link's velocity climbing while the second joint's velocity turns negative.

Still running the Acrobot step by hand: I'm finishing the first joint's potential term and the second joint's acceleration for step 39, which come out near -10.2 and -8.4.

Still running the Acrobot step by hand: I'm finishing the second joint's acceleration and the first joint's update for step 40 under the -1 torque, with the first link's velocity near 2.9 while the second joint's velocity grows more negative.

Still running the Acrobot step by hand: I'm finishing the second joint's acceleration and the first joint's update for step 41, with the first link's velocity near 3.2 while the second joint's velocity keeps growing more negative.

Still running the Acrobot step by hand: I'm finishing the first joint's acceleration for step 41 at the -1 torque, with the first link's potential term coming out near -0.64.

Still running the Acrobot step by hand: I'm finishing the second joint's acceleration and the first joint's update for step 41, which bring the first link's angle to about 0.95 and the second's to about -1.66.

Still running the Acrobot step by hand: I'm working out the first joint's potential term and the second joint's acceleration for step 42, which come out near 5.6 and 8.9.

Still running the Acrobot step by hand: I'm finishing the first joint's potential term for step 43, with the first link's angle near 1.26 rad and the second's near -1.82.

Still running the Acrobot step by hand: I'm finishing the first joint's potential term and the second joint's acceleration for step 43, then updating both angular velocities and starting the first joint's angle.

Now I'm checking the link angles and the tip height at step 44, with the first link near 77° and the second still pointing slightly downward. Next I'm working out the first joint's potential term for that step under the +1 torque.

Still running the Acrobot step by hand: I'm finishing the second joint's acceleration and the first joint's update for step 44 under the +1 torque, which put the first link's angle near 1.14 rad and the second's near -1.19.

Still running the Acrobot step by hand: I'm working out the first joint's potential term and the second joint's acceleration for step 45 under the +1 torque.

Still running the Acrobot step by hand: I'm finishing the second joint's acceleration and the first joint's update for step 45, then starting step 46 with the first link's angle near 0.65 rad.

Still running the Acrobot step by hand: I'm finishing the first joint's acceleration for step 46, with the first link's potential term near 10.2 and the second joint's acceleration near 7.4.

Still running the Acrobot step by hand: I'm finishing the first joint's potential term for step 47, with the first link's angle near zero and the second's near 0.84 rad.

Still running the Acrobot step by hand: I'm finishing the first joint's update for step 48, which brings the first link's angle to about -0.66 rad and the second's to about 1.70.

Still running the Acrobot step by hand: I'm finishing the first joint's potential term for step 48 and starting the second joint's acceleration, which comes out near -8.3.

Still running the Acrobot step by hand: I'm finishing the first joint's update for step 48 and starting step 49 at the +1 torque, with the first link's angle near -1.13 rad and the second's near 2.17.

Still running the Acrobot step by hand: I'm working out the first joint's acceleration and the second joint's potential term for step 49, with the first link's angle near -1.13 rad.

Still running the Acrobot step by hand: I'm finishing the second joint's acceleration and the first joint's update for step 50, with the first link's angle near -1.41 rad.

Still running the Acrobot step by hand: I'm finishing the first joint's potential term and the second joint's acceleration for step 50, then starting the first joint's update.

Still running the Acrobot numbers: I'm working out the first link's angle at the peak, about -1.45 rad, and the tip height near -0.89, then estimating the energy at about 14 J above the bottom and noting the progress so far.

I'm estimating the energy gained per step and projecting it forward to see whether the goal height is reachable within about 100 steps. The pace looks borderline, and I'm not sure the Euler integration error lets me trust the numbers precisely.

I'm settling on sign(dθ2) as the energy-pumping rule, since it's greedy on energy gain and likely close to the best simple policy. I'm also noting that the end-game configuration still matters, so the policy may need a flick of the second link near the top.

I'm considering whether to stick with sign(dθ2) alone or add a dθ1 term to coordinate the two joints. The usual energy-based form gives sign(dθ2) whenever the energy is still below the target, which it is here. I also recall that this rule is sometimes reported to fail once link 2 starts whirling over the top, since the torque then stays fixed in sign. My link 2 has only reached about 2.3 rad relative so far, so that hasn't happened yet.

I'm considering whether a small dθ1 term added to the sign rule would help coordinate the two links. Once the energy is high enough, link1 should swing past horizontal, and then a whirling link2 could carry the tip above the threshold.

Still weighing whether a small dθ1 term could help, since the fast mode seems to dominate the pumping and subtracting some of dθ1 might shift that balance.

I'm settling on sign(dθ2) as the pumping rule since it gives the largest energy gain at each step. I'm also considering whether a Spong-style term in θ2 could coordinate the links better, but that seems slower here, and flipping the sign would drain energy, so I'm keeping the simple rule.

I'm writing the network setup so that one hidden unit responds to the second joint's angular velocity, and the output layer maps that signal to the +1 torque when it's positive and the -1 torque when it's negative.

Still writing the network weights: I'm zeroing out the other rows and columns so that only the one hidden unit drives the action, with the sign of the second joint's velocity choosing between the two torques.

I'm finishing the network weights by setting the first hidden unit's input scale high so it dominates, and zeroing the other units so the sign of the second joint's velocity alone picks the torque. Then I'm checking whether sign(dθ2) can plausibly reach the goal within about 100 steps, since my energy estimate is borderline and the integration error is unclear. I'm also wondering if a better policy could raise the average power by keeping |dθ2| large.

I'm going with sign(dθ2) since it's greedy for energy gain, and I'm checking whether a different policy could beat it on average power. Then I'm noting that the network's current output is always action 2, which suggests the weights for the final layer are off.

I'm checking whether the constant +1 torque just shifts the equilibrium without pumping energy, since the integral of the angular velocity stays bounded. As long as the hidden activation stays small enough, the policy keeps choosing action 2, so the network still isn't doing the energy-pumping I want.

Next I'm setting the network weights to match the sign rule: the hidden unit that reads the second joint's velocity gets a large scale, the other rows and columns go to zero, and the output biases favour the +1 torque only when that unit is positive.

