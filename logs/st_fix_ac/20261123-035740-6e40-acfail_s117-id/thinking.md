I'm designing a policy for Acrobot and recalling a simple heuristic that applies torque based on the sign of the first joint's angular velocity, to pump energy into the swing.

I'm weighing a few candidate heuristics for the swing-up, including whether to drive the torque from the sign of the first or second joint's angular velocity. Energy pumping suggests the torque on the second joint does the work, so its sign might be the better signal, though the coupled motion makes that unclear.

I'm checking the torque at the second joint, since it's the one doing the pumping work. If I apply the torque based on the sign of the first joint's velocity, link 2 moves forward but link 1 gets pushed back, which seems like it would damp the swing. Since I'm not sure how this plays out, I'm considering a combined signal that blends both velocities, and I'm looking at a linear analysis near the bottom to see whether the greedy sign-of-second-joint choice actually raises energy.

I'm considering whether energy-pumping with the torque set by the sign of the second joint's velocity could reach the upright target, though the second link might just spin without lifting the tip high enough.

I'm working out what the tip height requires: link 1 has to swing past horizontal, around 120°, with link 2 pointing roughly upward to clear the target. The greedy choice of torque from the sign of the second joint's velocity still needs checking against that geometry.

I'm going back over the energy-pumping idea and wondering whether the sign of the first joint's velocity is the more common heuristic. Before settling on it, I want a clearer physical argument, so I'm starting to set up a linearized model near the bottom.

I'm working through the linearized Acrobot model at the bottom, getting the inertia terms: d1 comes out to about 4.5 and d2 to about 1.75, giving a mass matrix with entries 4.5, 1.75, and 1.25.

I'm working through the linearized Acrobot equations at the bottom, and I'm setting up the mass and gravity matrices with g factored out. Next I want the natural frequencies, so I'm solving the determinant condition for the two modes.

I'm computing the two natural frequencies of the linearized system from the determinant condition, which gives about 1.88 rad/s and 2.82 rad/s.

I'm checking the slow mode of the linearized system, where the second joint's angular velocity moves in the same direction as the first, so the sign of either one could serve as the pumping signal.

I'm settling on whether the sign of the first joint's velocity is the right pumping signal, since it seems to pump the slow mode and damp the fast one. I'm wondering whether that still holds once the motion gets nonlinear and large, when the swing goes high.

I'm checking whether a blended signal like sign(dt1 + c*dt2) still works: in the fast mode it keeps the torque aligned with dt1 for small c, so it damps that mode, while in the slow mode it keeps pumping energy in.

I'm noting that a blended torque sign works for any small mixing coefficient in the linear analysis, so a plain sign of the first joint's velocity is enough. I'm also estimating the energy needed to raise the tip, roughly 32 J from the bottom to a high-swing configuration, and checking how much average joint velocity over the episode would supply that.

The heuristic I keep returning to is torque from the sign of the first joint's velocity, which looked selective in the linear analysis. I still want to check whether it stalls once the swing gets large, though a small weight on the second joint's velocity might be a safer refinement.

I'm leaning toward a small dt2 term on top of the sign of dt1, since link 2 can add energy directly, though I'm not sure it's needed without simulating it. I recall seeing a simple Acrobot rule based on link 1's angular velocity, but I can't verify its reliability, so I'll treat both options as guesses and keep checking the energy-pumping reasoning.

I'm weighing whether to add a small dt2 term to the sign of dt1, since that would boost energy when dt1 is small. At large velocities dt2 could dominate, so I'm leaning toward keeping the pure sign(dt1) rule as the known heuristic.

I'm settling on the simple pure sign(dt1) rule rather than adding a small dt2 term. Next I'm planning the implementation: a hidden unit that takes tanh of a scaled dt1, then setting the second layer's weights so the torque follows that unit, which means zeroing out the remaining column-0 weights one by one.

Working out the tanh-based first-layer unit next, I'm weighing whether to boost its weight in the second layer so it outweighs the other contributions to that column, and I'm checking how large the weight needs to be for the sign to dominate except near zero.

Zeroing out the rest of the column-0 weights in the second layer comes next, keeping only the entry that carries the signal. Then I'll set the output layer so that only its first row responds to that unit, which pushes the logits toward one action or the other depending on the sign.

I'm zeroing out the rest of the first column in the first layer and setting the one weight that carries the sign of the first joint's velocity. I'm also checking that a tanh with a moderate scale saturates quickly, so the unit behaves like a sign function for any meaningful velocity. I'm still deciding whether a pure sign(dt1) rule is enough or whether the second joint's velocity should get a small weight, and I'm leaning toward keeping it pure.

I'm diagnosing why the policy stays stuck: the output layer's column-2 weights dominate, so it picks action 2 almost every step, and the small oscillations never build enough energy to swing up.

