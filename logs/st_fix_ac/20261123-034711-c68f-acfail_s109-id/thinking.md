I'm looking at the weights of the network, which keep outputting action 2 no matter the input, and noticing that the third layer's columns are nearly mirror images of each other. That suggests the output collapses to one direction. Instead of editing weights blindly, I'm considering a hand-written heuristic that pumps energy by applying torque in the direction of the first joint's angular velocity.

Weighing the sign-of-dθ₂ idea against the dθ₁ variant I half-remember. Energy pumping says the torque should push along dθ₂, since that's the power the actuator puts into the system, so I'm checking whether a greedy sign(dθ₂) rule could build up enough swing to reach the target height within the step limit.

I'm weighing whether a greedy sign(dθ₂) torque would keep pumping energy into the system, since the second joint's relative motion would grow until gravity flips its direction. That might raise total energy, but it isn't clear the energy would go into lifting the tip rather than into relative swinging. I'm also recalling that a simple policy keyed to the first link's angular velocity is a known heuristic, though I'm not sure of its exact form.

I'm working through the torque reaction on the first link, noting that applying torque at the second joint pushes link 1 the opposite way, so the net effect on the absolute angle of link 2 is what matters for pumping energy.

I'm testing whether the known energy-pumping idea holds: since the work done on the system is torque times the second joint's relative velocity, torque set by the sign of that velocity should add energy fastest, though it's unclear whether that energy would actually lift the tip.

I'm working out the energy needed to reach a tip height of 1, using a configuration with the first joint at 2π/3 and the second at zero, and comparing that potential energy against the bottom position.

I'm estimating the energy needed to reach the target height, landing around 25 J, and checking whether the average power from the second joint's motion over the step limit could supply that.

I'm still weighing whether greedy sign(dθ₂) pumping keeps adding energy until the tip clears the target, which seems likely since the energy keeps rising. I'm less sure about the remembered heuristic on dθ₁ and whether it would reach the height in about 100 steps.

I'm considering whether a sign(dθ1) rule could work too, since the energy flowing in is the torque times dθ2, so its sign would have to line up with the second joint's motion.

I'm settling on a sign(dθ2) torque rule for now, and wondering whether adding a small dθ1 term would help. I'm also going to check the early phase, since starting near rest might stall the pumping before it builds up.

I'm working through the second joint's inertia at the bottom position, getting about 1.76 acceleration per unit of torque against gravity's pull, and expecting the oscillation to grow. I'm now wondering whether a pure sign(dθ2) rule might leave the first link nearly still.

I'm estimating how fast the energy grows if I keep pumping with the sign of dθ2, with average |dθ2| setting the rate, and checking whether that rate gets the tip high enough within roughly 100 steps.

I'm setting up the linearized model of the system near the bottom position, writing out the mass matrix and the gravity stiffness matrix, so I can estimate the natural frequency of the second joint's mode.

I'm solving the characteristic equation for the linearized system's natural frequencies, expanding the determinant of the stiffness matrix minus λ times the mass matrix with g = 9.8.

I'm checking the natural frequencies of the linearized system, which come out around 1.88 and 2.82 rad/s, and I'm now looking at how the energy grows when I pump it with the sign of dθ2.

Working out how fast the energy grows if I keep pumping, I'm modeling the dominant mode with velocity amplitude V and finding that the pumping rate scales with V, so V should grow roughly linearly. To pin down the constant, I'm computing the mode's eigenvector from the stiffness and mass matrices, which gives the second joint's motion as about 2.78 times the first's.

I'm working out the modal energy relation: the mode's energy scales with the square of the second joint's velocity amplitude, and the power input from the torque is the average of that velocity, so the amplitude grows at roughly 0.2 rad/s². I'm checking how quickly that growth would lift the tip to the target height.

I'm checking the energy required for the second mode, using its eigenvector and kinetic-energy coefficient to estimate how fast the amplitude has to grow to reach roughly 25 J.

I'm comparing the two modes: if the torque's modal force is the same for both, the mode with the larger dθ2 per unit energy should get the faster growth, though I'm not sure which mode the bang-bang feedback will actually excite.

I'm checking whether pure energy pumping actually lifts the tip, since adding energy alone doesn't guarantee the right configuration.

I'm settling on a sign(dθ2) rule, and I'm considering a hidden unit with a large gain on dθ2 so the torque flips sharply with the joint's velocity. I'm also wondering whether a small dθ1 term could help, though I can't verify that, so I'll go with sign(dθ2), breaking ties at exactly zero if they ever occur.

I'm planning to zero out the other contributions so the action depends only on the sign of the second joint's velocity, which means clearing most of the third layer's weights. Rather than edit each column of the second layer one by one, I'm considering a different way to isolate the first hidden unit's signal.

I'm weighing whether to isolate the first hidden unit by zeroing its column of the second layer, since a large weight on just that one input would only dominate when the joint velocity is large, leaving the sign near zero unreliable.

I'm planning to isolate the first hidden unit by zeroing every other hidden unit in the first layer, so only its signal passes through. Then I'd set the second layer so that only one unit carries the signal, and clear the output biases so the final logits depend on that single unit.

Setting the remaining biases and the first layer's other rows to zero, so the only live path runs through the single hidden unit tied to the second joint's velocity.

I'm checking whether a pure sign(dθ2) rule could get stuck with link 2 spinning while link 1 stays low, since the tip only rises once θ1 passes 90°.

I'm checking whether the mode-2 bending motion keeps the tip low, since at plausible amplitudes the link angles I'd expect leave the tip below the target height, so I'll need more energy in a configuration that actually lifts it.

The mode-2 motion keeps the tip low, so a pure sign(dθ2) rule may not lift it. I'm considering the energy-based swing-up from Spong's acrobot work instead, which drives θ2 toward a target proportional to the arctangent of dθ1, since that should pump the first link's swing.

I'm comparing the sign of dθ1 against dθ2: in the in-phase mode both have the same sign, so the rule pumps that mode, but in the bending mode they oppose, so it would pump the opposite way.

I'm leaning toward a different heuristic: pump with the sign of dθ1 instead of dθ2, since in the first mode both joints move together, so that pumps the tip-raising swing while damping the bending mode. The catch is that this mode pumps more slowly, and I'm checking whether the energy needed for a good configuration, around 24.5 J at the target pose, is reachable in roughly 97 steps.

I'm working out the minimum energy needed to lift the tip to the target height, which comes to about 24.5 J. Then I'm weighing a mixed sign rule on dθ1 and dθ2, though I'm not sure it's worth the extra complexity.

I'm recalling a simple policy from the Acrobot literature that keys the torque off the sign of the first joint's velocity, and I'm wondering whether that rule is enough to pump the energy in the right mode.

I'm weighing whether a sign(dθ1) rule pumps the first mode, since there the two joints move together and the power from torque tracks the second joint's velocity. A linear estimate suggests about 97 steps to reach 25 J, but at those amplitudes the motion is strongly nonlinear, so I'm not sure that estimate holds.

I'm thinking about a mixed approach, since pumping the second mode adds energy quickly even though it doesn't raise the tip much. I'm weighing whether a rough step-by-step simulation would show which mode sign(dθ2) actually excites, though running it out to 100 steps by hand is impractical.

I'm weighing a mix of the two signs, since a rule built on dθ1 + k·dθ2 would pump the tip-raising mode for any k above about -0.36, but whether it also pumps the bending mode depends on k relative to 0.558. I'm still asking whether pumping the bending mode at all helps get the tip up.

I'm weighing whether a sign(dθ1)-style rule pumps the tip-raising mode while damping the bending mode, though pumping that mode may be slower to reach the needed energy.

I'm testing whether the first mode's swing can be pumped by treating the system as a single pendulum, with link 2 roughly aligned to link 1. In that mode link 2 moves about 2.8 times as far as link 1, so the sign of the first joint's velocity tracks the power going into the system.

I'm working out the energy needed in the first mode: with V2 around 4 rad/s, the angles come out to roughly 0.77 rad and 2.1 rad, and the tip height there only reaches about 0.24, so the linear estimate clearly breaks down.

I'm weighing whether to simulate the acrobot step by step to compare policies, since a rough mental model suggests a simple sign rule might reach the target near 100 steps, which is borderline against the 500-step cap's typical trained performance around 60–80.

I'm considering whether a hand-simulation of a hundred RK4 steps is feasible, and deciding it isn't, so I'll lean on energy reasoning and nonlinear intuition instead. I want the tip high, which means swinging link 1 up to roughly 90° or more while link 2 extends upward. Spong's swing-up idea has link 2 bend in the direction of link 1's angular velocity, which resembles a gymnast's kip.

I'm settling on sign(dθ1) as the pumping rule, since it adds energy in the in-phase mode that raises the tip, and I'm thinking about whether a pure sign(dθ2) rule would push energy into the wrong mode instead.

I'm noting that a relay rule on the second joint's velocity would mostly drive the bending mode, since that mode dominates the sign, so the tip would stay low early on, though nonlinear effects might change that later.

I'm checking whether the in-phase mode is really the lower-frequency one under these mass and stiffness values. If it is, sign(dθ1) pumps that mode and damps the bending one, which is the behavior I want.

I'm working through the eigenvector for the lower mode: with λ ≈ 3.546, the first row gives v2 ≈ 2.78·v1, and the second row checks out against that ratio. I'm also wondering whether the mass matrix's off-diagonal term is meant to be positive, as it is in the standard form.

I'm estimating how fast a sign(dθ1) rule would pump energy into the tip-raising mode, and the linear estimate gives roughly 97 steps to reach 25 J. I'm wondering whether the nonlinearity at large amplitude makes that estimate optimistic or pessimistic, since the average speed drops a little at the extremes.

I'm checking whether a mixed rule, torque from sign(dθ1 + k·dθ2), might pump the needed energy faster, since the second joint's motion would add power while the first-mode pumping keeps the tip-raising swing going.

I'm checking whether a pure relay on the first joint's velocity actually keeps the bending mode from taking over, given the mixed sign rule might lock onto the wrong mode. I'm also starting to consider whether random small initial velocities would let the in-phase mode build up from the start.

I'm wondering whether the nonlinear behavior at large amplitude changes the energy picture, and I'm thinking of the link-2 swing as a pendulum hanging off link 1, driven by the torque. The exact size of that swing is hard to pin down by reasoning alone, so I'm treating it as an open question.

I'm checking whether the weights themselves are the problem, starting with the third layer's columns, which look nearly identical apart from one. I'm wondering if the bias or a scaled-down input row, like the one for the second joint's velocity, is the corruption, and that if I could pin it down, the trained behavior might come back.

I'm checking whether the output is so stable because the hidden features barely change across a trace, since the difference between the logit for action 2 and action 0 depends on them. If the inputs vary little, that would explain why the network picks action 2 every time.

I'm checking whether the corruption is in the velocity rows of the first layer, since those weights are small and would keep the hidden features nearly fixed near the bottom. Without being certain, I'd rather design my own controller than rely on recovering the trained weights. I'm also considering what a typical policy does in Acrobot, since the -100 threshold is tight for simple heuristics.

I'm going to run a rough step-by-step simulation of the sign(dθ1) policy to see how quickly it builds up swing, using the standard Acrobot equations with unit masses and lengths.

Writing the dynamics equations...

I'm weighing a hand-coded rule that might give a rough Acrobot score, and I'm recalling a policy that chooses the torque from the sign of the first joint's velocity, though I'm not sure of the exact numbers I remember from it.

I'm going to try a rough semi-implicit Euler simulation with a coarse step to see how quickly the sign(dθ1) rule builds up swing, even though I expect the error to be notable.

I'm going to estimate how quickly the sign(dθ1) rule builds up swing by stepping the dynamics forward coarsely, even though the arithmetic is heavy and I'll accept the error that comes with it.

I'm working out the linear form of the system, with the mass matrix and its inverse, so I can check how fast the relay rule grows the swing.

I'm writing out the linearized equations of motion with the mass-inverse applied to the generalized forces, and working through the first joint's acceleration term by term.

I'm working through the linearized equations: the torque enters ddθ1 with a negative sign, so applying it in the direction of dθ1 would brake the first joint's motion at first. That makes me want to check the mode analysis before trusting the relay rule.

I'm checking the modal picture: with τ = sign(dθ1), the first mode gets pumped and the second gets damped, since dθ1 is a mix of both modes and the direct braking on dθ1 is offset through the θ2 coupling. Now I'm turning to how the two modes combine in dθ1 itself.

Now I'm checking how the mode-2 damping and the mode-1 growth rate translate into energy over time, estimating the swing after about 20 steps.

Now I'm comparing the pace of the two energy-pumping options: the first-mode rule takes far too long to reach 25 J, while the second-mode rule gets there in about 46 steps, though it builds the wrong motion. Since the pace of the swing is bounded by how fast the second joint moves, I'm considering whether a sign(dθ2) rule, which pumps power greedily at every step, would be the better choice before the nonlinear coupling takes over.

Now I'm thinking about what happens if link 2 just keeps spinning over the top: the energy would keep rising, though its speed would be capped by a clip that throws away the excess.

I'm considering how a link-2 spin would load link 1: the centrifugal force grows with ω², so at high speed it would shake link 1 hard, though its frequency is probably too high for link 1 to follow closely. The tip height only exceeds the swing-up threshold if link 1 is pushed past horizontal, which needs cos θ1 below zero.

Checking whether a sign(dθ2) rule would get the energy up faster than the mode-1 pumping, and whether the 25 J target is reachable with a swing shaped like the first mode.

Pure energy-pumping with a mode-1 rule is too slow by itself, and the average power needed means the swing has to draw on the second joint's bending as well. I'm now wondering whether choosing the torque by the sign of the second joint's velocity is the better way to get the power I need.

I'm weighing whether the energy needed for a swing-up is better reached by tracking the second joint's velocity, since that pumps power fastest, though the nonlinear coupling may change how it plays out.

I'm wondering whether link 1 would stay quiet if link 2 kept spinning, since the torque on link 1 would then be a constant reaction in one direction.

I'm weighing a controller that sets the second joint's target angle from the sign of the first joint's velocity, using a PD law on top of that, since it bends link 2 in the same direction link 1 is moving and could build the swing more steadily than pure greedy pumping.

I'm checking that the torque of 1 is too weak to hold link 2 at an angle, since gravity's stiffness there is about 4.9, so link 2 just oscillates and needs resonance pumping. Then I'm comparing typical Acrobot DQN episode lengths of 70 to 100 steps with what simple heuristics might score, which suggests a rule that is reasonably good is the realistic target.

I'm still weighing whether a sign(dθ1) rule could get the swing built up in time, given that its linear estimate looks too slow, and I'm wondering whether the nonlinear coupling might change that.

I'm weighing a linear switching rule that combines the second joint's velocity with a fraction of the first joint's velocity, to see whether it shapes the swing better than either pure relay.

I'm weighing the two pumping options again: a mode-1 rule is slower to reach the energy target, while a mode-2 rule fills energy about twice as fast but shapes the swing badly. Because the relay effectively locks onto whichever mode its switching term weights more, the linear picture suggests it will pick one mode rather than mix them.

Thinking about whether a sign(dθ2) rule could pump energy into link 1 indirectly: with link 2 spinning, its torque reaction on link 1 stays constant, so the energy may end up mostly in link 2 instead. That makes me want to check how trained agents behave, since I recall their second link flailing while the first gradually swings up.

I'm weighing whether a full numerical simulation is worth the effort, since stepping the nonlinear equations by hand for many steps is costly, and I'm thinking about coarser timesteps to keep it manageable.

I'm checking a linear estimate for the sign(dθ2) relay: the energy grows roughly as 0.29·t², and with the sampling lag of about 0.28 rad the cosine factor stays near 0.96, so the approximation holds. By around 8 seconds the second joint's amplitude would reach about 2.6 rad, so the linear model is no longer reliable from there on.

I'm checking the mode-2 shape: link 1 moves about 0.558 times as far as link 2, so at a link-2 amplitude of 2.6 rad, link 1 swings to roughly -1.45 rad. The tip ends up low, around -0.53, so this bending motion doesn't lift it high enough.

Now I'm thinking about whether a sign(dθ2) relay would pump energy fast enough to reach the target, and I'm weighing how a chaotic double pendulum at 25 to 40 J would eventually lift the tip, even if it takes a while. I'm also considering whether to add a shaping step after the energy is up, though designing that by hand without testing feels risky. My aim is to identify which configuration usually succeeds, which looks like link 1 swinging past horizontal with link 2 extended or whipped up.

I'm going to set up the nonlinear equations for the double pendulum and compute the key terms, the trig values and the inertia-like coefficients, so I can step the simulation forward.

I'm going to work through the double pendulum equations step by step with a simple time-stepping scheme, starting with the sign(dθ2) policy and checking how far the energy gets in about 60 steps.

I'm going to simulate the sign(dθ2) policy directly, since my linear estimates break down once the swing gets large. Let me set up the double pendulum equations and step them forward.

I'm setting the starting state with small angles and velocities, and noting that the torque follows the sign of the second link's velocity. Then I'm planning to use the linear equations until the swing reaches about 0.8 rad, since the mode-2 pumping should grow at a steady rate before nonlinearity takes over.

I'm checking the modal mass and the relay's energy gain, which gives dV/dt ≈ 0.914, so the second-mode velocity should reach about 2.3 rad/s by roughly 2.5 seconds.

Checking the mode-2 energy estimate, the nonlinear effects start to matter once link 2's swing grows past about 1.5 rad, so the linear numbers only hold for the early phase. Comparing the two relay options, sign(dθ2) gets to about 25 J near t≈9 s, while sign(dθ1) would take until about 19 s, so I'm leaning toward the faster pumping rule.

The simulation estimate says the sign(dθ2) relay reaches roughly 30 J far sooner than sign(dθ1), which would take about 97 steps. Once the energy passes about 30 J, I think the tip should rise above height 1 within a few dozen more steps, and the energy keeps climbing, so link 1 is likely to swing over.

I'm checking the energy gain from the sign(dθ2) relay against the case where link 2 spins and link 1 stays put, since that's the failure mode I need to rule out. With link 2 spinning, the torque acts in one direction with a constant reaction on link 1, so the energy has to keep building through link 2's revolutions.

I'm considering what happens if link 2 keeps spinning: the resonance with link 1's natural frequency could move energy into link 1, though at high spin rates the forcing gets fast. Link 1 would end up with moderate amplitude, and I need its cosine to go negative for a successful swing. Before link 2 ever fully spins, though, the mode-2 motion already drives link 1 by about 0.558 times link 2's amplitude, which could carry link 1 past horizontal.

I'm checking the fold-back configuration where link 1 goes past horizontal, which would put the tip near pivot height. Mode 2 seems to fold the arm in a way the linear estimates don't capture, but I still think the sign(dθ2) relay could work, and I'm recalling an energy-based approach from the literature as a possible alternative.

I'm recalling that energy-shaping controllers for the acrobot use a torque proportional to the gap between the target energy and the current energy, times the second joint's velocity. Once that gap is positive, the saturated version reduces to the same sign(dθ2) relay I'm already considering, which pumps energy toward the level needed for the swing-up. The catch is that those methods only guarantee reaching the energy level, not the exact upright configuration, which is fine here since I only need the tip above height 1.

I'm weighing a switching function that blends the two velocities, s = dθ2 + k·dθ1 with k around 0.5 to 1, to see whether that avoids the hanging-spin failure. It would shift which mode the relay locks onto, but the pumping rate should stay about the same while the relay follows mode 2.

I'm weighing whether a bigger step size would speed up the nonlinear simulation, and I'm considering using a relay that combines the two velocities, though that mostly changes the shape of the swing rather than the pumping rate. I'm planning to run a rough simulation from a state where the second mode has grown to about 1 rad, using a step of 0.2, to see how the motion behaves once nonlinearity takes over.

Now I'm estimating the starting state for a nonlinear run, with the second joint at about 1 rad and the first at roughly -0.56 rad, and computing the potential energy there to get about 2.7 J.

I'm plugging in the starting state, with θ2 at 1 rad and the torque set to -1, and working out the intermediate trig values and the inertia terms for the first time step.

Working through the next couple of integration steps by hand, computing the angular accelerations and updated velocities from the current state.

Working through the first integration step for the nonlinear run, I'm evaluating the coefficients and the torque-dependent term for the second link.

Now I'm working through the second-joint acceleration with the numbers plugged in, getting a negative value for it, and computing the first-joint acceleration from the same coupled terms.

Working through the next integration step by hand, I'm calculating the second joint's acceleration and the first joint's acceleration from the updated velocities, then moving both angles forward.

Now I'm working through the second-joint acceleration with the numbers, getting about -2.9, and starting the first-joint acceleration from the same coupled terms.

I'm working through the third integration step by hand, computing the trig terms for the new joint angles and setting up the denominator for the second joint's acceleration.

Working through the next update for the third joint's acceleration, I'm computing the coupling term from the current velocities and getting about 3.9.

Now I'm running the next integration step by hand, getting the trig terms and the coupling coefficients for the new joint angles.

Now I'm finishing the acceleration and velocity updates for this integration step, getting the second joint's acceleration near 6.3 and the first joint's near -3.7.

Running the next integration step by hand, I'm working out the trig terms and the coupling coefficients for the new joint angles.

Running the integration by hand, I'm finishing the step-5 velocity and angle updates and starting step 6 with θ1 around 0.68.

Still working through the integration by hand, now computing the second joint's acceleration from the updated velocities and the coupling term.

Working through the step-7 setup by hand: with θ1 near 0.505 and θ2 near -1.262, the torque is about to flip to +1 because the second joint's velocity has turned positive.

Now I'm computing the switching-phase terms for the next integration step, with the torque flipped to +1 and the second joint's acceleration taking shape from the updated velocities.

Running the next integration step by hand, I'm working out the trig terms for the new joint angles and the coupling coefficients.

Now I'm finishing the step-8 acceleration terms, getting the second joint's acceleration near 6.8 and starting the first joint's from the same coupled values.

Now I'm stepping through the next integration point with θ1 near -0.26 and θ2 near 0.05, with the torque held at +1 and the coupling terms coming out to about -1.0 for the second joint.

Now I'm working through the next update for the angular accelerations and velocities, getting the first joint's acceleration near 1.0 and the second's near zero.

Still working through the step-10 numbers by hand, with the second joint's acceleration setup underway.

Running the numbers for step 11 by hand, I'm finishing the second-joint acceleration and the first-joint acceleration from the coupled terms, then updating the velocities and angles.

Now I'm working out the acceleration for the second joint, with the coupling and torque terms coming together in the numerator.

Running the next integration step by hand, I'm working out the trig terms and the coupling coefficients for the new joint angles.

Working through the coupled accelerations for this step by hand, getting the first joint's acceleration near 4.8.

Now I'm checking the energy at this state, with the first angle near -0.67 rad and the second near 1.59 rad, and starting the kinetic energy sum from the mass terms.

Checking the energy at this state: the kinetic and potential terms come to about 6.5 J, up from the 2.7 J start, so the pumping is adding energy over these twelve steps.

Checking the next step of the pendulum integration by hand: the second joint has swung past zero, so the torque flips to -1, and I'm computing the trig terms and the coupling coefficients at the new angles.

Running the next step by hand, I'm finishing the first-joint acceleration and the second-joint velocity, and moving both angles forward.

Working through the step-14 acceleration by hand, I'm computing the trig terms and coupling coefficients at the new angles and getting the first joint's acceleration started.

Running the step-15 setup by hand, I'm getting the trig terms for the new joint angles, with the second joint's cosine near 0.88.

Working through the step-15 acceleration by hand, with the coupling terms and the second joint's denominator coming out to about 0.6.

Running the step-16 setup by hand, I'm getting the trig terms and the coupling coefficients at the new joint angles, with the second joint near -0.41 rad and the denominator taking shape.

Finishing the first-joint velocity update for this step by hand.

Still working through the step-17 numbers by hand, with the coupling terms and the second joint's denominator taking shape.

Now I'm finishing the step-17 acceleration terms by hand, getting the first joint's acceleration near -6.0 and the second's near 7.6, then updating the velocities and angles. The tip height check comes next.

Checking the tip height came out low, so the arm is folded. Now I'm running step 18 by hand, computing the trig terms and coupling coefficients at the new angles and starting the phi1 sum.

Running the step-19 numbers by hand, I'm getting the acceleration terms and the updated angles from the same coupled values.

Working out the second joint's acceleration for step 19 by hand: the denominator is about 0.82, and the torque terms are starting to come together.

Now I'm checking the kinetic energy for the next state, with the first joint's velocity near -1.8 and the second's near 0.78.

Checking the energy now: about 8.7 J at step 19, so the pumping is slower than hoped at roughly 1.6 W. Reaching the 25 J target will likely take another 65 to 80 steps.

Checking whether the energy estimate holds up, since semi-implicit Euler at dt=0.2 with accelerations near 7 is crude. Comparing that against known RL baselines, a well-tuned heuristic like sign(dθ2) might land somewhere around -90 to -110, which is weaker than trained agents. The pumping rate is limited by how large the second joint's swings get, and those only grow as energy builds.

Weighing whether a greedy sign(dθ2) policy can match the trained agents' ~60-75 steps, I'm guessing it lands closer to 70-100 since greedy pumping maximizes instantaneous power without planning for the end. I'm also wondering whether shaping the policy to hold energy just under the threshold would help, though the tip-height check runs every step and could end the episode early once energy grows large.

I'm weighing whether sign(dθ2) is good enough, and considering adding a dθ1 term to encourage more swing in the first link, though a linear k below about 1.79 doesn't change the motion much. Since the joints often move in opposite directions, I'm thinking about a more principled controller and looking at Spong-style partial feedback linearization as the next candidate.

I'm weighing whether the sign(dθ1) policy might beat the sign(dθ2) one in the nonlinear regime, since I recall a hand-coded acrobot policy reporting around -80, though I'm not sure of that figure. Before trusting it, I want to check the linear analysis of mode 1 more carefully.

I'm checking whether the energy pumping really is a linear mode-1 effect, and comparing the sign(dθ2) policy's measured energy gain against what the linear model predicts, which comes out slower than expected.

I'm checking whether sign(dθ1) could do better than sign(dθ2) in the nonlinear regime, and it looks slower too, since the linear estimate for it is far worse. Greedy pumping seems close to the best possible for raising energy, and I'm now wondering how the energy growth will accelerate as the swings get larger.

Estimating the energy growth rate as roughly proportional to the square root of the energy, I'm projecting that 25 J is reached around step 70.

Weighing a few more points on the energy pumping: the starting phase depends on the random initial state, and it should take roughly 15 steps to build up to about 2.7 J before the real pumping begins. I'm also checking whether Euler integration bias matters here, and I don't think it systematically adds or removes energy, so the sign(dθ2) rule stays as the working choice.

I'm considering whether a link 2 spin would inject energy rapidly, since a constant torque sign with the joint turning continuously could add a lot of kinetic energy in just a few seconds before the velocity clip caps it.

I'm considering whether link 2 could simply spin faster and faster while link 1 jitters, which would be a failure mode for those episodes. Spin-up would have to cross link 1's resonance, likely near 2.5 rad/s, and then the response would fall off. In my simulation, w2 only reached about -4.5 while θ2 passed through zero and got to roughly -1, so that runaway hasn't shown up yet.

Considering whether link 2 could spin continuously, which would keep the torque sign fixed and inject energy fast, I'm wondering if a cap on |w2| or an energy-based switch could prevent that runaway. I'm not sure a simple threshold is enough, so the spin case is still unresolved.

I'm now weighing whether a sign(w2) policy is enough, since a spin-up of link 2 could cross link 1's resonance and leave it jittering, though the trace so far shows w2 peaking around 4.5 with no full rotation. Using s = w2 + k·w1 doesn't change anything, because in both the mode-2 and spin regimes the sign still follows w2, so I'm leaning toward plain sign(w2) and accepting the flailing that trained agents seem to produce anyway.

Now I'm recalling a hand-crafted policy from the Gymnasium Acrobot setup, one that pumps energy by applying torque in the direction of the second joint's velocity, and I think it reportedly averages around 90 steps. I'm double-checking the sign convention: positive torque accelerates the second joint positively, so energy grows at a rate equal to torque times angular velocity.

I'm considering whether a phase-lead term could help the sign switch happen earlier, since the 0.2 s hold creates lag when w2 crosses zero, and I'm estimating the correction from the mode-2 relation between the joint angle and its acceleration.

Writing the network weights now, with the first layer's single active unit driven by the second joint's velocity.

I'm settling on the network weights: the first-layer unit tracks the second joint's velocity, and the output layer maps its sign to action 2 for positive and action 0 otherwise. I'm checking that small velocities still give the right sign after the tanh scaling, which they do.

Now I'm diagnosing why the network keeps choosing the same action: the velocity weights are tiny, so the hidden activations barely change near the hanging state, and the output bias tips every input toward action 2. Then I'm writing out the weight matrices row by row, starting with zeros for the first layer.

Writing out the remaining zero-valued rows of the weight matrices and bias vectors now.

