I need a working policy, since the network is stuck outputting a constant torque of +1. I'm looking for a known simple heuristic for Acrobot, possibly one that pumps energy based on the joint velocities, and I'm unsure which sign rule is the standard one.

I'm weighing a few candidate heuristics for Acrobot: switching torque based on the sign of one joint's velocity, and whether energy pumping justifies using dtheta2 or dtheta1 instead. The sign convention is still unclear to me, so I'm reasoning through the physics to settle it.

I'm checking the reaction torque on link 1 and how the coupled dynamics respond to a sign-based torque at low amplitude. Applying torque in the direction of dtheta1 seems to push against link 1's own motion, so I'm trying to work out whether link 2 lagging behind changes that.

I'm working through the linearized acceleration for joint 2 near the bottom, with the mass and inertia terms evaluated at θ2 = 0 and the gravity contributions from both links folded into phi1 and phi2.

I'm substituting the linearized coefficients into the joint equations, giving ddθ2 ≈ 1.76a + 4.78θ1 − 5.26θ2 and ddθ1 ≈ −0.68a − 6.2θ1 − 1.0, so a torque on joint 2 pushes link 1 in the opposite direction.

I'm checking the linearized coefficients for the joint-1 equation, and the sign on the θ2 coupling comes out positive. That gives a coupled system where θ1 and θ2 feed each other with opposite signs, so I'm setting up the matrix to find its eigenvalues.

I'm checking the slow and fast eigenmodes of the linearized system, which shows the second joint's velocity as the natural lever for pumping energy. I'm now considering a bang-bang torque set by the sign of that velocity, since input power is torque times dθ2.

I'm settling on sign(dθ2) as the pumping rule, since power input is just the torque times dθ2. I still doubt that a pure energy-pumping heuristic will reliably reach the target height, so I'm considering how the configuration matters as well.

I'm weighing whether a simple bang-bang rule on dθ2 is good enough. It keeps adding energy, but it might spend much of that energy on link 2 spinning rather than lifting the tip, so I'm wondering whether the height threshold will be reached reliably.

I'm working out the potential energy for a few candidate configurations, and the tip height depends on both joint angles, so I'm writing the expression for it in terms of cos θ1 and cos(θ1 + θ2).

I'm estimating the energy needed to bring the tip above the target height, which comes to about 24.5 J relative to the bottom. With torque held at +1 and dθ2 averaging a few rad/s once the system is excited, that could take roughly 50 steps, which would fit within a 100-step episode.

I'm considering whether sign(dθ1) works better than sign(dθ2): it would pump the slow, in-phase swinging mode while damping the fast mode, which is what lifts link 1.

I'm weighing whether sign(dθ1) would be the better choice over sign(dθ2): it pumps the in-phase slow mode and damps the fast one, though I'm still unsure how far the linearization holds at larger swings.

I'm weighing whether sign(dθ1) is a sounder pumping rule than sign(dθ2), or a blend of the two, since the direct effect of sign(dθ1) is to brake link 1 while the energy flow still depends on the in-phase slow mode.

I'm comparing sign(dθ2) with sign(dθ1) as pumping rules: sign(dθ2) raises energy monotonically but might get stuck in the fast flapping mode, while I'm still wondering whether a simple sanity check is feasible without simulation.

I'm recalling a couple of hand-coded acrobot policies people have posted, one keyed to the first joint's velocity and another to a different observation index, and I'm not certain which index is right. I'm now going to test sign(dθ1) at small amplitude in a rough linear simulation to see whether it actually builds up swing.

I'm splitting the linearized system into its slow and fast modes, writing the input torque in terms of those same two directions.

I'm looking at the slow and fast modes again, with the input split into b_s ≈ 0.12 and b_f ≈ −0.80. Using sign(dθ1) means the slow mode gets pumped whenever its velocity aligns with the torque, while the fast mode gets forcing that doesn't resonate. I'm about to track the slow-mode energy to see how quickly it grows.

Now I'm checking the slow-mode amplitude growth under a bang-bang torque: roughly 0.04 rad/s, which seems too slow to reach the target in time. I'm considering whether sign(dθ2) pumps both modes and whether that would speed things up.

Working through the fast-mode growth for sign(dθ2): the pumping rate there is about 0.18 rad/s, so the fast-mode amplitude should climb within roughly 10 seconds, though that drifts into nonlinear territory. I'm also noticing that the slow mode gets little input under this rule, so the energy gain is mostly going into the fast flapping motion.

I'm estimating the energy pumped by sign(dθ2) in the fast mode: with amplitude growing about 0.18 per second, it would take roughly 9 seconds, around 46 steps, to accumulate the 24.5 J needed. After that, the nonlinear behavior would decide whether the tip actually reaches the target.

I'm weighing whether sign(dθ1) is a known heuristic that people actually use for Acrobot, since my linear estimate suggests its pumping is slow. I'm also considering whether the nonlinear regime might change that, and whether a rule based on sign(dθ2) is a safer energy pump even if it risks getting stuck in fast flapping.

I'm double-checking the sign on the gravity term in the second joint's acceleration, since the coefficient on the torque already gave me -0.683a for the first link.

Checking the linearized coefficient on θ1 and θ2 in the second joint's acceleration, dividing by the determinant term to get about 4.78θ1 minus a smaller θ2 contribution.

I'm checking the sign on the coupling term in the second joint's acceleration, since a positive θ1 coefficient there would mean link 2 swings the same way as link 1. Holding θ1 fixed, the gravity equilibrium for link 2 would put the absolute angle at vertical, which doesn't match that sign, so I'm questioning the derivation.

I'm checking the equilibrium for a constant torque of +1 by solving for q = -A⁻¹B, which means multiplying out the inverse matrix against B to see where the system settles.

I'm checking the linear model against the equilibrium for a constant +1 torque, and the trace matches the sine averages I'd expect. Now I'm weighing sign(dθ2) as a pumping rule, since it mostly drives the fast mode, which may be what lifts the tip at larger amplitudes.

I'm leaning toward sign(dθ2) as the pumping rule, since it injects energy at the maximum rate, and once the energy is high enough the tip should reach the target fairly quickly.

I'm settling on sign(dθ2) as the pumping rule, since it gives self-starting positive feedback from near rest: the torque speeds up dθ2 and keeps itself on until gravity reverses it. With the switching delay at dt = 0.2 s against a fast period of about 2.2 s, that should be fine, and I'm considering a small phase-lead term only if it turns out to be needed.

Checking the nonlinear estimate: the linear model puts the energy gain at roughly 46 steps, but the amplitude growth at larger swings could be slower or faster. I'm also wondering whether the energy needed to reach the target is really 24.5 J or a bit more, since kinetic energy might not translate into tip height. Pumping a bit longer to around 40 J would likely get there within about 100 steps.

I'm worried that whirling link 2 could make the tip height hard to control, since the height depends on whether link 1 sits above horizontal while link 2 spins. I'll think about a more established heuristic instead of relying only on the pumping rule.

Next I'm weighing a combined rule, sign(dθ2 + k·dθ1), against pure energy pumping, though I'm not sure the extra term actually helps.

I'm settling on the implementation: a hidden unit in the first layer driven by the second joint's velocity with a large weight, then passed through a second layer that sharpens it into a bang-bang torque.

I'm considering zeroing the whole column, which would mean 63 separate edits, so I'm weighing whether I can drop the noise another way. I could instead shrink the other contributions by making W2[0,0] large enough to dominate the sum.

Zeroing the remaining column entries of W2 and the other rows of W3 is the next step, then setting the gain so the first layer saturates.

Next I'm checking whether to add a phase-lead term, using the current dθ2 plus a multiple of its predicted acceleration so the torque switches slightly before the zero crossing.

I'm dropping the phase-lead idea, since it's only a linear estimate and could hurt at large amplitudes. Then I'm looking at the output weights, where column 2 has a distinctive pattern compared with columns 0 and 1.

Writing the edits now: the gain path in layer one and layer two, then zeroing the other columns and rows.

