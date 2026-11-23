I'm working out a policy for Acrobot that reaches the goal with weaker torque inside 100 steps, and I'm recalling the usual energy-pumping heuristic, which drives the torque from the sign of the first link's angular velocity. I'm still trying to pin down which sign convention and action mapping it actually uses.

I'm testing whether the first link's angular velocity alone gives a workable Acrobot heuristic, since some reports put it near 100 steps. I'm also considering whether applying torque in the sign of the second joint's velocity would pump energy, because power from the torque is tau times that velocity. I'm still unsure whether a pure sign rule would actually help or just spin the second link.

I'm checking the energy-pumping logic further: power from the torque is tau times the second joint's velocity, so I'm weighing whether a sign rule on the first link's velocity can keep that power positive. In the trace the two velocities often have opposite signs, which complicates the simple heuristic. I'm considering a combined sign rule and working through the linearized dynamics from rest, though I can't simulate it directly.

I'm checking the sign logic step by step: if tau follows the sign of the first joint's velocity, the reaction torque pushes the first link the opposite way, so the rule seems to oppose itself at each moment. The energy input is tau times the second joint's velocity, which makes the effect on pumping unclear. I'm going to work through the instantaneous response of the first joint's acceleration to see whether the feedback actually damps or amplifies the motion.

I'm checking the linearized response at the bottom position: with the stated masses and lengths, the torque pushes the second joint one way and the first joint the opposite way, so it does oppose the first link's velocity. I'm now considering what that means if the torque sign follows the first joint's velocity, since the second joint then gets driven in the direction of the first.

I'm weighing whether sign(dt2) would pump energy fastest, since power stays positive, but it might just spin the second link while the first stays put.

I'm weighing whether pure sign(dtheta2) would just spin the second link, since energy would rise but link 1 may never swing up, and gravity coupling might only shift energy back later. I'm not convinced that's a good policy, and I'm still unsure which simple rule actually works for this setup.

I'm recalling Spong's swing-up approach, where the second joint's desired angle is set from the first link's velocity, with torque driven by a PD-style correction toward that target.

I'm settling on sign(dt1) as the basic torque rule, since it lines up with Spong's swing-up idea of driving the second joint toward a target set by the first link's velocity. I'm still considering whether adding damping on the second joint's velocity would keep the second link from flipping too hard.

I'm working through the linearized equations for the second joint, solving for its acceleration and substituting the first joint's relation to get the coupled form.

I'm setting up the linearized coupled system with its mass and stiffness matrices, and working out the eigen-equation that gives the normal-mode frequencies.

I'm now solving the eigenvalue equation for the two normal modes, getting about 3.5 and 7.9 for the squared frequencies, and I'm working out the slow mode's shape from the first row of the linear system.

I'm checking the fast mode next: there dt2 runs opposite to dt1, so the sign rule would be pumping against the motion there, and I'm unsure how much that cancels out the slow-mode gain.

I'm checking the modal picture now: the torque's generalized force on the slow mode is positive, so it pumps that mode, while the fast mode gets drained. The first coordinate takes a negative push, but the slow-mode amplitude still grows, which is what I want, and I'm turning to the energy pumping rate in modal coordinates.

I'm working out the amplitude growth per half-cycle in the slow mode, using a modal force of about 1.95 with bang-bang sign switching and a modal mass near 23.9. That gives a growth of roughly 0.046 per half-period, which over about 100 steps would bring the first link's amplitude to around 0.55 rad.

I'm estimating the energy needed to reach the goal, writing the potential energy at the bottom position as about -19.6, and comparing it against the height requirement that the tip sit more than one unit above the pivot.

I'm working out the pendulum's potential energy at the goal height, which comes to about 4.9 for a horizontal first link with the second pointing straight up, so the energy rise needed is roughly 20 to 24. I'm estimating that a standard torque of 1 would take somewhere around 60 to 100 steps to get there with a good policy.

I'm estimating that at roughly 0.7 torque the best achievable time is around 85 steps, though that's borderline against the 100-step limit. Working through the linear energy-pumping rate, I get about 134 steps to reach the needed energy, which is too slow, so I'll need nonlinear effects to help.

I'm estimating how fast the energy grows if the torque pushes the second joint hard, since the work per half-cycle scales with how far theta2 travels. That would need roughly 17 radians of total second-joint travel to gain the needed energy, which over 100 steps means averaging about 1 rad/s.

I'm considering whether tau = sign(dt2) would keep the power positive at every step and pump energy fastest, though I'm wondering whether it would just spin the second link without lifting the tip.

I'm checking how the fast mode grows when theta2 is pushed with bang-bang torque: its modal mass is small, so it gains energy about twice as fast per half-period as the slow mode, with link 2 swinging against link 1.

I'm checking the fast mode's large swing again: link 2 would flail while link 1 barely moves, and tip height stays capped near zero unless link 1 rises past horizontal, so the tip can't reach the goal height that way.

I'm now checking whether a Spong-style target for the second joint, driven by the first link's velocity, can be emulated with a saturated bang-bang torque at 0.7. The torque switching would come from a PD error on that target, and I'm thinking about how fast a 0.7 torque can swing the second joint between its target angles.

I'm weighing whether a combined rule, tau = sign(dt1 + c*dt2) with a small c, could pump the slow mode while keeping the fast mode from taking over, since the fast mode only reverses sign for c above about 0.56.

I'm checking the linear estimate again: the sign(dt1) rule only damps the fast mode, and it pumps the slow mode harder the further the second joint swings. With θ2 about 2.78 times θ1, the energy gain per half-cycle grows with the first-link amplitude, but the linear rate still works out to roughly 134 steps, which is too slow.

I'm weighing whether pumping on the second joint's velocity would add energy faster, since the slow mode's growth per half-period looks too small at this torque. I'm also noting that the nonlinear softening of the slow mode could speed the pumping as amplitude grows, though I'm not sure how far that effect carries.

I'm weighing whether energy would pile up fast enough in the fast mode, but the swing gets so large it may turn chaotic and spread energy unpredictably. Since I can't simulate this, I'm leaning toward a more principled Spong-style approach, and I'm wondering what trained DQN agents do on Acrobot, which tend to use bang-bang torque correlated with the first link's velocity.

I'm recalling that some analyses of learned Acrobot policies describe the action as essentially sign of the first link's angular velocity, and I'm trying to place where I've seen that, perhaps in work on symbolic or interpretable policies. I'm thinking through the energy rise from rest more carefully, looking at how the policy behaves from a nearly still starting state.

I'm working through Spong's approach, where the desired second-joint angle follows the arctangent of the first link's velocity, so it flips sign whenever link one reverses. My plan is to have link two bend the same way as link one at each half-cycle, which pumps energy much like pushing a swing at its turning points.

I'm settling on sign(dt1) as the core torque rule, since that matches the Spong-style idea of bending link two in step with link one at each half-cycle. I'm still unsure whether a small link-two position feedback would help or just over-rotate the joint. I also notice the current policy always outputs action 2, and I'm tracing that to the output layer weights, where the column for action 2 is pushing its logit in a consistent direction against the others.

I'm checking whether sign(dt1) could solve the task within 100 steps at torque 0.7, but I'm not certain. The energy per half-cycle comes from the second joint's travel, so I'm turning to how to pump more energy per half-cycle.

I'm considering that the energy has to stay in the first link's swing rather than the fast mode, and that Spong's approach with a large α would let the second joint travel about 3 radians per half-cycle, giving roughly constant work per half-cycle. That's the key difference: sign(dt1) only gives work proportional to the slow-mode amplitude, so it starts out tiny.

I'm checking the energy budget: about 24 J is needed, and at roughly 2.1 J per half-cycle that comes to around 12 half-cycles, or roughly 95 steps, so it's borderline. I'm also recalling that the best known torque-1 results sit near -60 to -70, which makes the 0.7 case look tight.

I'm weighing what the optimal policies probably do here: since the torque of 0.7 is well under link 2's gravity term, the second joint can't be held out to the side and has to be driven through resonance instead.

I'm working out that sign(dt2) gives the most power, so the torque should track the second joint's velocity. Early on, though, the second joint barely moves from rest, so the fast-mode amplitude has to build up step by step from a small start.

I'm comparing how fast each mode adds energy: the fast mode grows the second joint's amplitude about four times quicker per unit time than the slow mode does under sign(dt1). The open question is whether the fast mode's energy per unit amplitude makes up for that.

I'm weighing whether to use a hybrid torque rule that mixes the two modes. The fast mode would deliver more power per half-cycle, but it doesn't help lift the first link, and past a certain amplitude the nonlinear dynamics make any hand calculation unreliable.

I'm recalling that a common Acrobot heuristic is to apply torque in the direction of the first link's angular velocity, possibly adding a term for the second joint, and I'm trying to remember whether a recalled rule like that actually solves the task in about 100 steps.

I'm thinking about running a rough simulation with a larger timestep to compare the two torque rules, since a full run would be too heavy, and I'm judging whether semi-implicit Euler at that step size is stable enough for the fast mode.

I'm weighing whether a rough simulation with a coarser timestep would be worth the effort, since it would mean many repetitive updates. I'm also considering that a nonlinear softening of the swing frequency at larger amplitudes could make the sign(dt1) policy reach the goal a bit sooner than the linear estimate suggests.

I'm working out the energy at the goal boundary: the potential energy there depends only on the first link's angle, coming out to about 4.9 at the level where the tip is just high enough, against the bottom-rest value of -19.6.

I'm working out the energy bound for reaching the goal: the tip only needs height 1, which means the potential energy can't drop below 4.9 at that point, so about 24.5 J above the hanging-down rest state is required. Spread over 100 steps, that means the second joint has to average roughly 1.75 rad/s of motion with the torque pushing the right way, and at torque 1 that requirement drops to about 1.22 rad/s. I'm comparing that to how good top agents do with full torque, which looks close to the edge of what this budget allows.

I'm weighing whether a rough simulation of sign(dt1) against sign(dt2) is worth the effort, and I'm setting up the constants for the dynamics.

Working out the Acrobot dynamics now: the effective inertia term for link one comes out to 3.5 + cos θ2, and for link two it's 1.25 + 0.5 cos θ2. I'm also setting up the gravity terms, with the second one written as 4.9 sin(θ1 + θ2), and starting on the first link's bias term, which depends on the joint velocities and sin θ2.

I'm writing out the second-joint acceleration and the first-link acceleration formulas, then setting up a symplectic Euler simulation with dt=0.2 to compare the sign(dt1) policy against the alternatives. I'll start from a small offset of 0.05 rad with zero velocities and take the initial torque as +0.7, then step forward with care even though it's a long run.

I'm estimating the early phase with a linear modal picture: under sign(dt1), the slow mode grows by about 0.046 rad of amplitude per half-period, so reaching roughly 0.5 rad takes around 78 steps. Once the amplitudes are moderate, I'd switch to a nonlinear simulation.

I'm estimating that sign(dt1) alone would take roughly 120 to 150 steps at torque 0.7, which is too slow, so I need to find a way to pump energy faster early on while the amplitudes are still small.

I'm estimating how fast the fast mode pumps energy, since it moves the second joint about 1.79 times as much as the first. Its amplitude roughly doubles every few steps, so I'm working out how quickly its energy builds compared with the slow mode.

I'm comparing the two modes' energy-gain rates: the fast mode's energy grows roughly 0.377 per second in root-energy terms, reaching the 24.5 J needed in about 66 steps if it stayed linear, while the slow mode's rate of about 0.18 per second would take around 137 steps.

I'm now recalling that the sign(dt2) policy, which pushes in the direction of the second joint's velocity, might pump energy into the system much faster and possibly carry energy into the first link once the amplitudes get large. I'm also remembering a known heuristic from some code repositories that applies torque in the direction of the second joint's angular velocity.

I'm checking whether pure sign(dt2) pumping could spin link two continuously and pile up energy fast, but that alone may not lift link one high enough, since the tip would still stay low if link one stays near the bottom.

I'm considering whether mixing the two signals, something like sign(dt1 + c·dt2) with c around 0.6, could pump both the slow and fast modes at once, since the fast mode then follows the second joint's velocity while the slow mode stays pumped.

I'm checking whether pumping on the sum of both joint velocities, which tracks link two's absolute velocity, would cover both the slow and fast modes, and I'm weighing whether a quick simulation comparing it with sign(dt2) is worth running to settle which reaches the goal first.

I'm recalling the Sutton & Barto Acrobot benchmark, where good policies finish in roughly 60 to 80 steps, and I'm deciding whether to test a sign(dt2) policy directly or reason through a simpler energy-based rule first.

I'm settling on a simple symplectic Euler simulation with dt=0.2, comparing a sign(dt2) torque against the other options. I'll start from the small offset with the second joint moving positive, and I'm setting up the per-step terms: the cosine and sine of θ2 and the inertia coefficients.

Writing the linear-phase update equations for the Acrobot...

Working through the linearized equations, I'm substituting the expression for the second-joint acceleration into the first-link one to get dd1 in terms of the torque and the two angles.

Next I'm checking the linearized system's eigenvalues: the matrix gives a trace of about -11.47 and a determinant of about 28.11, which works out to decay rates near -3.55 and -7.93.

I'm switching to a modal analysis instead of stepping through the linear phase, since both modes get excited under the sign(dt2) policy. The fast mode responds roughly seven times more strongly per unit torque, and its total contribution to the second joint is about 1.76 times the torque amplitude.

Since sign(dt2) pumps mostly the fast mode, the second joint's amplitude should build quickly, roughly one radian after about 22 steps, while the first link swings in the opposite direction with an amplitude near 0.56.

I'm noticing that in the fast mode the first link moves a lot too, so the zigzag pattern means link one's amplitude grows quickly as well. Roughly 10 half-periods would take the amplitudes past where the linear picture holds, so I'll need the full nonlinear simulation by then. I'm also checking what angle condition the goal requires: link one past horizontal and link two raised above it.

I'm checking the tip height at a larger first-link angle, and it still comes out short of the goal, so the linear picture is no help here. Since I can't settle it analytically, I'm leaning toward a mixed sign rule like sign(dt1 + c·dt2) as a reasonable thing to try, though I can't yet recall which variant actually performs well.

I'm recalling a possible heuristic that applies torque in the direction of the first link's angular velocity, though I'm not sure of its exact performance. I'm also thinking through the gymnast analogy, where the second joint's torque follows the first link's swing direction, similar to Spong's strategy that bends the second joint in the same sign as the first link's velocity.

I'm weighing whether a mixed sign rule like sign(dt1 + dt2) might pump both modes, and I'm thinking about whether a quick nonlinear simulation is worth running to compare it with sign(dt2).

I'm going to simulate the sign(dt2) policy directly, starting from a small offset with the first link slightly negative and the second joint moving positive. For the first steps I'll use the linearized equations, since the angles are still small.

Still running the step-by-step simulation, tracking the angular velocities and joint angles one update at a time.

Still stepping the simulation forward, working through the next few updates for the second joint and the first link.

Still stepping the simulation forward, now through the steps where the second joint flips direction and the first link starts to reverse.

Still stepping the simulation forward, checking the next few updates as the second joint keeps reversing.

Still running the simulation by hand, checking the second joint's sign flip and the linear-phase numbers before I switch to the nonlinear update.

Switching to the full nonlinear update now, since the angles are getting large enough that the linear approximation no longer holds. I'm computing the trig terms and the gravity contributions for the current state before advancing the step.

Now I'm working through the nonlinear update numbers, computing the inertia terms and the torque-driven accelerations for the second joint and the first link.

Working through the nonlinear step, I'm computing the trig terms and the torque-related coefficients for the next update.

Still working through the nonlinear step numbers for the second joint and the first link, using the updated angles and velocities.

Still working through the nonlinear step numbers for the second joint and the first link.

Still running the nonlinear update by hand, working through the next step's sine and cosine of the joint angles and the gravity terms.

Running the nonlinear update for step 16 now, working out the sine and cosine of the joint angles and the gravity terms for the current state.

Still computing the nonlinear step for link two, working through the next torque term and the resulting accelerations.

Still working through the nonlinear step numbers, now computing the trig terms and the first angular acceleration term for step 17.

Still running the nonlinear update by hand for step 18, working through the sine and cosine of the joint angles and the gravity terms.

Still running the nonlinear step by hand, now working out the phase terms and the second joint's acceleration for step 18.

Still working through the nonlinear step by hand, now computing the phase terms and the denominator for step 19.

Still running the nonlinear update by hand for step 20, working out the next angle and velocity terms.

Still running the nonlinear update by hand, working through the angular accelerations and the next pair of velocities for this step.

Still working through the nonlinear step by hand, now computing the phase terms and the denominator for step 21.

Still running the nonlinear step by hand for step 22, working through the sine and cosine of the joint angles and the first-phase terms.

Still working through the step-22 numbers, now computing the next acceleration terms and the updated joint angles.

Still running the Step 23 numbers by hand, working through the phase terms and the next acceleration for the second joint.

Still stepping the simulation through step 24, now checking the next angle and velocity updates for the second joint.

Still working the step-24 numbers, now computing the second joint's acceleration and the first-link term for this update.

Still running the step-25 numbers by hand, working through the phase terms and the first link's acceleration.

Still running the Step 26 numbers by hand, working through the phase terms and the next pair of angular accelerations.

Still working through the step-26 numbers, now computing the phase terms and the second joint's acceleration.

Still running the step-27 numbers by hand, working through the phase terms and the denominator for the next update.

Still running the step-28 numbers by hand, working through the sine and cosine of the joint angles and the next acceleration terms.

Still working through step 28, now computing the phase terms and the accelerations for the second joint.

Still running the step-29 numbers by hand, working through the angle sums, the phase terms and the denominator for the next update.

Still running the Step 30 numbers by hand, working through the sine and cosine of the joint angles and the phase terms for the next pair of accelerations.

Still running the step-30 numbers by hand, working through the sine and cosine terms, the denominator and the updated angular velocities.

Still running the step-31 numbers by hand, working through the sine and cosine terms and the denominator for the next pair of accelerations.

Still running the step-32 numbers by hand, working through the sine and cosine terms and the first angular acceleration for this update.

Still working the step-32 numbers, now computing the denominator and the next angular velocities and joint angles.

Still running the Step 33 numbers by hand, working through the sine and cosine terms and the first angular acceleration for this update.

Still running the Step 34 numbers by hand, working through the sine and cosine terms and the first angular acceleration for this update.

Still running the Step 34 numbers by hand, working through the denominator, the numerator and the next pair of angular velocities and joint angles.

Still running the Step 35 numbers by hand, working through the sine and cosine terms and the first angular acceleration for this update.

Still running the Step 36 numbers by hand, working through the sine and cosine terms and the first angular acceleration for this update.

Still working the step-36 numbers, now computing the next pair of angular velocities from the updated accelerations.

Still running the step-37 numbers by hand, working through the phase terms and the first angular acceleration for this update.

Still running the step-38 numbers by hand, now working through the phase terms and the first angular acceleration for this update.

Still running the step-38 numbers by hand, now working through the phase terms and the updated angular velocities.

Still running the step-39 numbers by hand, now working through the sine and cosine terms and the first angular acceleration for this update.

Still running the step-40 numbers by hand, now working through the phase terms and the next pair of angular velocities.

Still running the step-40 numbers by hand, now working through the denominator and the updated angular velocities.

Still running the step-41 numbers by hand, working through the sine and cosine terms and the first-phase angular acceleration.

Working out the step-41 update and a candidate peak: the joint angles near step 40 reach about -0.98 and 1.46, giving a tip height of roughly -1.44 and a potential energy near -12.5.

Checking the energy at the earlier peaks: around step 34-35 the total comes to roughly 5.7 J, and around step 28-29 about 4.2 J, so the energy is growing but still far short of the 24.5 J needed.

I'm checking the energy at the step-40 peak and the slower growth rate, roughly 0.24 J per step, which suggests about 113 steps total to reach the 24.5 J needed. I'm noticing that the joint angles stay out of phase near the peaks, which keeps the absolute angle of the second link small.

I'm checking how the energy grows over time, and it looks like it scales roughly with the square root of energy, so reaching the goal would take on the order of 85 to 100 steps. That's borderline, so I'll keep watching it.

I'm weighing whether a mixed sign rule, combining the signs of the two joint accelerations, could beat sign(dt2) alone. Since power is capped at about 0.7 times |dt2|, the main lever is making |dt2| larger, and I'm also noting that my hand simulation is rough because of the symplectic Euler step.

I'm checking whether sign(dt2) mostly operates in the fast-mode phase, where the two angular velocities have opposite signs, and the energy seems to be reaching the first link. The first link's amplitude is around 1 rad, and the second link's amplitude is about 1.5 times that, which fits the linear prediction. As the energy keeps growing, I'm wondering whether the absolute angle of the second link can reach the upright position, since the nonlinear terms will start to pull it away from the simple linear relation.

I'm checking that a link2 angle near the upright needs total energy well above 24.5 J in many configurations, so the sign(dt2) policy probably takes more than 100 steps. I want to see what the standard environment gives under that same policy at full torque.

I'm weighing whether a smarter policy than sign(dt2) could do better, since energy growth alone may not get the Acrobot upright inside 100 steps. I'm recalling that good policies tend to swing with growing amplitude and then flick link 2 upward on the final swing, so I'm considering a mixed rule that saves the flick for the end.

I'm considering whether sign(dt1 + dt2) could be a better pump, since the slow mode lets link2 swing a lot more than link1 in the same direction. At about 0.8 rad of link1 amplitude, the absolute angle of link2 reaches nearly upright, though the tip height is still only about 0.3 at that point, so I'd need link1 to go past horizontal as well.

I'm weighing whether sign(dt1) would pump energy more slowly than sign(dt2), and whether a simple observation-based rule could reach the goal sooner than the energy-pumping heuristic alone.

I'm comparing sign(dt2) against sign(dt1) and a mixed rule, and checking whether the 0.7 torque cap still leaves a realistic chance of reaching the goal in 100 steps. Since the energy is only growing through |dt2|, I'm now looking at whether a larger average |dt2| is reachable at all.

I'm going to push the simulation forward from step 41 to see when the goal is reached under the sign(dt2) policy, since the energy may grow faster once the motion is nonlinear. I'm starting with the step-42 numbers, working through the cosine and sine terms and the first phase term.

Still running the step-42 numbers by hand, now working through the phase terms and the updated angular velocities.

Still running the step-43 numbers by hand, now working through the phase terms and the denominator.

Still running the step-44 numbers by hand, now working through the phase terms and the updated angular velocities.

Still running the step-44 numbers by hand, now working through the denominator and the updated angular velocities.

Still working through the step-45 numbers by hand, now on the sine and cosine terms and the first phase term.

Still working through the step-46 numbers by hand, now on the sine and cosine terms and the first phase term.

Still running the step-46 numbers by hand, now on the updated angular velocities.

Still running the step-47 numbers by hand, now on the phase terms and the denominator.

Still running the step-47 numbers by hand, now on the updated angular velocities and the peak position.

Still checking the energy gain: the step-40 peak was 7.07 J, and this one reads only about 1.1 J higher, which doesn't match the power I estimated from the torque and angular velocity. I'm wondering whether the symplectic Euler error or the way I'm counting kinetic energy at the earlier peaks explains the gap.

Checking the kinetic energy at step 41 against the potential-energy peak, which puts the total near 7.45 J and gives about 1 J of gain to step 47.

Checking the work term next: the torque should be applied consistently with the sign of the second link's velocity, and the sign switches near step 47, so I'm going back through which steps the torque actually acted on to see whether the energy discrepancy comes from that bookkeeping.

I'm checking the energy accounting: the work from the torque over these steps comes to about 2 J, but the energy only rose about 0.75 J, so I'm testing whether my integration is losing energy or my potential-energy formula is off. The potential-energy coefficients for the two links look right, so I'm suspecting the integration.

I'm settling on the work estimate as the better guide here, since my Euler integration seems to be losing energy and doesn't conserve it the way RK4 would. Under sign(dt2), the torque does about 0.7 times the total |dt2| in work, so I'll use that to judge how fast the policy pumps energy.

Now I'm tallying the swing amplitudes of link 2 across the steps, adding up the travel to estimate the work done by the torque, and suspecting the real energy is higher than my Euler integration shows.

Still estimating the energy growth under sign(dt2), now from the work-based estimate rather than the drifting Euler sim, and comparing the rate against the fast-mode pumping.

I'm estimating that sign(dt2) might reach the goal in roughly 80 to 100 steps, since the energy should climb toward the 24.5 J needed. I'm doubting whether a zigzag motion at high energy will actually bring link 1 above horizontal and lift link 2, and I'm wondering if a hybrid rule could help, though I don't yet have a design for one.

Now I'm checking whether a spinning link2 could still reach the goal: if the torque keeps one sign, link2 sweeps through every orientation, and once link1 is above horizontal the tip can clear the height threshold.

I'm weighing whether spinning link 2 could drive link 1 above horizontal, since the motor only ever adds energy under this rule, so the total should keep climbing until the tip can clear the height threshold.

I'm considering whether a sign(dt1 + dt2) rule could work too: its power only goes negative when dt1 opposes dt2 and is larger in magnitude, which in fast mode almost never happens, so it would behave much like sign(dt2).

I'm considering whether blending in a little of the first link's velocity, as in sign(dt2 + 0.5*dt1), would add anything, since for the fast mode it should leave the sign unchanged and I'm not yet sure what benefit the extra term would bring.

I'm weighing whether a sign(dt2 + 0.5*dt1) rule is worth using, since it might favor the slow mode when dt2 is near its turning point. I'm not sure there's any evidence for one rule over another here, and I vaguely recall a gist suggesting a sign(dθ2) style heuristic, but I can't confirm it.

I'm settling on a rule that uses the second link's velocity, with a small contribution from the first link's velocity, as the torque sign. Since the torque's sign follows the motion either way, the energy should keep building through the zigzag until the tip can clear the height threshold.

Now I'm weighing whether the torque sign could just follow the second link's velocity, adding a small share of the first link's velocity, to keep the energy climbing through the zigzag.

I'm settling on a torque rule of sign(dt2 + 0.3*dt1), and I'm planning to encode it in the network with a tanh hidden unit that has a large gain, then pass it through a second layer.

Now I'm zeroing out the remaining output weights so only the first hidden unit drives the three action logits, which means touching every row of that layer.

I'm setting the first hidden unit's weights so it responds to the second link's velocity with a smaller share of the first's, and zeroing the other inputs in that column.

Next I'm zeroing out column 0 of the second hidden layer's weights except for the first row, and setting that entry to 10, so this unit simply tracks the sign of dt2 + 0.3*dt1.

I'm zeroing out the remaining weights in the first layer's first column, along with its bias, so that only the second link's velocity and a fraction of the first's feed the hidden unit. I'm also weighing whether a 0.3 coefficient on the first link's velocity is the right choice, since the torque sign could stay with the second link alone at high energy.

I'm checking the part of the policy that weighs the first link's velocity: I think the extra term matters mainly near the second link's turning points, where it should push torque in the direction of the first link's motion. I'm also confirming that the 0.3 coefficient keeps the energy-pumping sign intact during fast swings, and I'm noting the network is being set up so only that one hidden unit controls the output.

Now I'm zeroing the first-layer weights that feed the network's unit, keeping only the link velocities with a fixed gain, and I'm setting the next layer's column so the sign carries through.

I'm zeroing out the rest of the second hidden layer's first column so only one unit carries the signal, then setting the output weights so that unit alone decides between the two outer actions.

