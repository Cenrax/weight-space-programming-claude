I'm going over a simple policy for Acrobot, weighing a few candidate heuristics based on the angular velocities, like choosing the torque direction from the sign of dtheta1, while trying to recall which one is known to work.

Checking the energy-pumping idea for Acrobot: the torque on the second joint does work at the rate tau times dtheta2, so choosing the torque sign from dtheta2 adds energy most directly. The worry is that the energy might end up spinning the second link instead of lifting the tip, so I'm working out the potential energy needed to get the tip above the height of 1.

I'm checking whether the second-joint torque sign is a reliable pumping rule, and I'm unsure which heuristic I remember correctly, with values like -80 to -100 coming to mind but not firmly. Reasoning through the physics, sign(dtheta1) would pump energy at a rate of |tau·dtheta2| only if dtheta2 tends to share its sign, which I can't yet confirm.

I'm now thinking the sign(dtheta2) rule is greedy but might still pump energy well, since at high energy dtheta2 could be large even when dtheta1 is small. The pattern in the trace, where dtheta1 and dtheta2 often have opposite signs, makes me wonder whether that only matters while the action is forced to a constant.

I'm weighing whether sign(dtheta2) is a dependable pumping rule, since torque on joint 2 adds energy at a rate of tau times dtheta2, and I'm trying to estimate how much energy is needed to raise the tip to height 1.

I'm working out the potential energy at the minimal tip height of 1, where the height constraint gives a minimum of about 0.5g, so the energy has to climb roughly 24.5 J. At an average |dtheta2| of 2 to 5 rad/s, that is about 25 to 60 steps, which fits within 100 if the energy is directed well.

I'm still unsure whether energy pumping with a sign(dtheta2) rule will actually raise the tip, since the energy could just go into wobbling the second link relative to the first. I lean toward thinking it works, and I'm considering whether combining it with dtheta1 might help.

Now I'm checking the sign(dtheta1) rule against the low-energy dynamics near the bottom, where the inertia terms are still being worked out.

I'm working out the joint accelerations from a unit torque on the second joint: the second link picks up about 1.76 times the torque, and the first link gets a negative kick of roughly 0.68 times it. The energy input is tau times dtheta2, so choosing the sign from dtheta1 would only pump energy when the two angular velocities share a sign.

I'm writing out the linearized gravity terms near the bottom, with phi1 coming to roughly g(2·t1 + 0.5·t2), and setting up the two equations of motion that tie the joint accelerations to the torque.

I'm setting up the two equations of motion with the mass matrix and gravity terms, and now I'm looking for the normal mode frequencies by solving the determinant condition for the eigenvalues.

I'm solving the characteristic equation for the two normal-mode frequencies, which gives μ values of about 0.362 and 0.809. That puts the first mode at roughly 1.88 rad/s, and I'm starting on the second.

Now I'm finding the two normal modes: one slow mode where the second link follows the first in phase, and one fast mode where they swing out of phase. With the constant torque, the fast out-of-phase mode is what gets excited.

I'm checking which sign rule pumps energy in the slow and fast modes: dt1-based torque feeds the slow swing and damps the fast mode, which looks better at low energy than dt2-based torque that pumps both.

I'm checking that the torque on the second joint is exactly the generalized force, so its power is the torque times dtheta2. Since dtheta2 shares the sign of dtheta1 in the slow mode, choosing the torque from dtheta1 should pump energy there. I'm still unsure whether that holds once the swing gets large, and I'm considering whether a blend of dtheta1 and dtheta2 might be more robust.

I'm weighing a combined rule, sign(dtheta1 + c·dtheta2) with a small positive c, since it keeps pumping the slow mode and still damps the fast one as long as c stays under about 0.56. I also have a vague memory of a sign(dtheta1) heuristic scoring around -90 to -100, though I'm not sure of the exact source.

Now I'm checking how much tip height the second link can contribute once the first link swings to about 120°, and whether the slow mode gets the second link flung outward in the right direction.

I'm estimating the energy in the slow mode, where the average power is about 3.36 times the amplitude, and I'm setting up the quadratic form v^T M v with v = [1, 2.8] to get the mode's energy.

I'm checking the energy estimate: the mode's energy grows only about 0.039 rad/s in amplitude, which would take roughly 190 steps, well past the 100-step budget. Since the torque is bounded at 1, I suspect the second mode or nonlinear effects must contribute, and I'm considering what else could close the gap.

I'm checking the mode-2 energy now, since the fast mode might add energy per unit of motion even though it's out of phase.

I'm working out the per-step energy gain for the fast mode, which comes to about 0.91 rad/s per second in dt2 amplitude, compared with roughly 0.21 for the slow mode. So pumping through the fast mode looks much stronger, even though the slow mode is the one that actually lifts the tip.

I'm checking how the greedy sign(dt2) policy compares, since the power is just |dt2| at every step and the fast mode builds large second-joint swings quickly. I'm also wondering whether the tip could clear height 1 if the second link spins around near the bottom.

Now I'm weighing whether a rule built on the sign of dtheta2 alone, which pumps energy greedily, could raise the tip quickly, and whether mixing in dtheta1 would be a more balanced choice.

Estimating the time to reach the goal by integrating the energy growth: with energy roughly quadratic in time and a needed total of about 24.5 J, I get around 9 seconds, or about 47 steps.

Checking whether sign(dt2) pumps energy fast enough to lift the tip, with the time budget in mind, and whether a hybrid rule might be safer since I'm not certain which signal RL policies favor.

I'm checking whether the tip can clear height 1 if link 2 spins quickly, since it only rises when link 1 is pushed past 90°, and wondering whether the energy from link-2 spinning actually lifts link 1.

Now I'm weighing sign(dt1) against sign(dt2) for pumping energy: the dt1-based rule only grows the slow mode, so the buildup near the bottom would be slow at about 0.039 rad/s.

Checking sign(dt1) alone in the same way: the modal forcing is 2.8 against a modal mass of 24.1, so the in-phase bang-bang growth rate comes out to roughly 2f/(πω) with f about 0.116, which I'm working through now.

I'm settling on sign(dtheta2) as the torque rule, since it pumps energy fastest by maximizing power at every step, which beats sign(dtheta1) given the much slower growth of the slow mode.

I'm considering whether a sign(dt1 + dt2) rule might work better, since in both modes the sign of dt1 + dt2 matches the sign of the power-relevant velocity, so it should still pump energy while being less greedy than sign(dt2) alone.

I'm checking whether a sign(dt1 + dt2) rule would pump both modes the same way sign(dt2) does, and it seems it would, so the two only differ in edge cases. I'm also considering whether a small lead term in the sign test could offset the roughly 16° phase lag from holding the action for 0.2 seconds.

Writing network weights...

Next I'm planning the weight edits: I'll zero the column of W2 that feeds the controlling unit except for the first entry, which gets the gain, then clear the matching W3 rows so only that unit drives the action.

I'm setting the hidden units so the first one carries the sign of the second joint's velocity, with a strong gain, and then wiring the output logits so that unit decides the action.

Weighing whether a small lead term on the second joint's velocity would help, though for the mode-2 timing it would only need a coefficient near 0.8, while the mode-1 timing calls for about 0.35, so the two don't agree on one value.

Now I'm setting the weights so a single hidden unit carries the sign of the second joint's velocity, with the first-layer entry on that input at 10 and every other incoming weight zeroed out.

I'm checking the trained policy's output: the bias and hidden-layer contributions push the action toward constant torque 2 rather than tracking the sign of the second joint's velocity. With torque held fixed, the second joint just oscillates around a shifted equilibrium and the energy can't build up, so the tip stays low.

