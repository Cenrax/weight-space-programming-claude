I'm working on a controller for Acrobot that can swing it up within 100 steps at torque 0.7, since the network only ever outputs action 2. I'm weighing simple energy-pumping heuristics, like choosing the torque sign from the angular velocity of one of the joints, and I'm trying to recall which version is the standard one.

I'm checking a heuristic that pushes energy into the system by matching torque to the sign of the second joint's angular velocity, since that always adds energy. I'm not sure whether that alone gets the second link up fast enough, and I half-recall a different sign rule based on the first joint that people reported gives returns around -80 to -100.

I'm reasoning that energy pumping with sign(dθ2) should monotonically raise the system's energy toward the target height, with the power input scaling with how fast the second joint moves. I'm checking whether the zero-order hold over 0.2-second steps causes trouble given the oscillation period near the bottom, and I'm also turning over a second candidate rule based on the first joint's motion, though I'm unsure how its reaction torque affects link 1.

Now I'm working through the bottom-of-swing dynamics by hand, with the link masses, lengths and inertias set to 1 and 0.5. Near θ2 = 0 the first-link inertia comes to about 4.5 and the coupling term to about 1.75, so I'll set up the mass matrix from those numbers.

I'm working through the gravity terms in the Acrobot equations, which come out as a coupled matrix with the first link's potential and the second link's contribution. I'm also checking that energy pumping with the sign of the second joint's velocity steadily raises the total energy, and I'm about to compare the tip height against the target.

I'm checking the potential energy at the target height, and the minimum potential that still clears a tip height of 1 comes out to about 4.9 when the first link sits at horizontal.

I'm estimating how much energy has to be added to get from the bottom of the swing to the target height, roughly 24.5, and I'm checking whether that's reachable in about 87 steps at an average power near 1.4. It looks borderline, and since the amplitude grows over time, the average power could be higher than that. I'm also weighing that well-trained agents reach about -75 to -85 at full torque, so with 0.7 torque around -100 may be achievable but hard.

I'm weighing whether pumping energy with the sign of the second joint's velocity is enough to get the tip high, since it's the greedy choice but not necessarily the fastest route to the target configuration. I'm also wondering whether the chaotic motion that follows from high energy would reach the height quickly on its own, and that the sign feedback should still behave near the start where the velocity is small. I can't recall a specific known heuristic for this case, so I'm leaving that as unverified.

I'm going to check the normal mode frequencies of the linearized system to see how quickly the energy-pumping feedback can grow the swing.

I'm solving the characteristic equation for the normal mode frequencies, expanding the determinant into a quadratic in λ, and working toward the roots.

I'm solving for the two normal-mode frequencies, which come out to about 1.88 and 2.82 rad/s, so the periods are roughly 3.3 s and 2.2 s, both well above the 0.2-second hold. Since both modes depend on the second joint's motion, I'm estimating how quickly the bang-bang torque can grow their amplitude, using an average |dθ2| of about 2A/π.

I'm working out the mode-one eigenvector from the first row of the system, which gives the first component as about 0.357 times the second.

Working through the energy estimate, I'm getting about 4.0 rad/s for the amplitude needed and roughly 138 steps at the linear growth rate, which looks too slow, though nonlinear effects may change that.

I'm working out the second normal mode, which gives about 0.639 for the amplitude growth rate and roughly 8.4 rad/s needed, or about 66 steps. That mode is anti-phase, with the second link swinging opposite the first and at the larger amplitude.

Mode 2 looks like the faster pump, so I'm checking whether sign(dθ2) would lock onto it. Then I'm noting that the linear estimate of about 66 steps may shift at large amplitude, and that reaching the target height needs more than just enough energy.

I'm noticing that the anti-phase mode puts link 2's absolute angle at only about 0.44 of its relative swing, so it doesn't lift the tip much on its own. Reaching the target configuration seems to need the in-phase motion, so mode 2 alone probably won't do it and more energy will be needed.

I'm wondering whether a simpler rule could do the job, since the sign of dθ1 seems to line up with mode 1 and work against mode 2. That would mean using the first joint's velocity to pick the torque, which might pump the in-phase swing that actually lifts the tip.

I'm comparing sign(dθ1), which pushes energy mainly into the in-phase mode 1 that lifts the tip, against sign(dθ2), which feeds both modes. Mode 1 should pump more slowly, around 138 steps by the linear estimate, but its shape is what the target configuration needs. I'm checking that shape against the target angles, since mode 1 puts link 2 relative to link 1 differently than the target does.

I'm checking a rough estimate of the tip height for a few candidate angles, and it still falls short of the target, so the nonlinear motion will need to cover the rest. I'm wondering whether a mixed feedback like sign(a·dθ1 + dθ2) would do better, but without a simulation I can't tune it. I vaguely recall a blog suggesting sign(dθ1) as a simple heuristic, and I'm considering that next.

I'm weighing whether sign(dθ2) is the better pump, since it feeds energy into both normal modes and so injects energy faster overall. Once the energy is high, the motion should reach the target within a few seconds.

I'm checking whether energy stays monotonic under sign(dθ2) torque, and I'm wondering if the book version's extra Coriolis-type term in the dθ2 equation could break that.

I'm considering a hybrid rule that switches between pushing with sign(dθ1) at low energy and sign(dθ2) later, though without a simulation I can't tell if that helps. I also wonder whether sign(dθ1) is the known simple heuristic, since it would pump only the in-phase mode and might be worth checking against sign(dθ2).

Sign(dθ2) still looks like the better pump on energy grounds, since mode 1 would need about 138 steps on the linear estimate. I'm wondering whether the energy must be pushed past the target threshold regardless of which mode does it, and whether nonlinear coupling at large amplitude will mix the modes anyway.

I'm checking whether the sign(dθ2) feedback really favors mode 2 by comparing how much energy each normal mode picks up from the torque. Mode 2 grows faster, so the pumping should lean toward it.

I'm checking the anti-phase mode now: link 1 swings one way while link 2's absolute angle swings the other, and I'm estimating the tip height at the roughly 24.5 energy level using the linear amplitude of about 2.97 rad for θ2.

I'm checking the tip height at those amplitudes, which comes out negative and short of the target, though the linear estimate breaks down there. I'm wondering whether a policy that leans toward the first joint's velocity, or a blend of both joints, would hold up better at large swings.

I'm reconsidering whether the torque should follow the first link's angular velocity, since a gymnast's hip pumping works by timing the push to the swing, and the first link's motion might set that timing better.

I'm weighing a crude simulation against the energy bound: any torque of at most 0.7 can add only about 0.7 times the integral of |dθ2| to the energy, and reaching the target needs roughly 24.5 more, so the time depends on how quickly that integral builds up.

I'm estimating the time to reach the target energy: with a torque of 0.7, I'd need around 35 rad of accumulated |dθ2|, which mode 1 alone would take roughly 27 seconds to build. That's too slow for the 100-step limit, so the motion has to come from the large-amplitude mode 2 swing instead. I'm also wondering how the torque scaling with 0.7 changes the timing, since energy grows roughly with the square of amplitude.

I'm weighing whether the torque should follow the first joint's velocity or the second's, and the step count looks tight either way. Even an optimal pump seems to land near 90 steps, so I'm wondering if the sign(dθ2) rule can get the tip high enough before the limit.

I'm considering a "Spong-style" heuristic that adds a dθ1 component to the torque sign, and I'm also weighing a combined sign(dθ1 + dθ2) rule, though I can't verify either without simulating. Even so, a large swing of link 2 relative to link 1 still pumps energy steadily, since the power from the torque stays positive.

I'm settling on sign(dθ2) as the pump, since energy keeps rising with any torque on that sign, and with enough energy the tip should rise to the target height within roughly 60 to 120 steps. I'm also considering a small dθ1 term so the torque doesn't stall when the joint velocities are near zero at the start.

I'm settling on the phase-lag point: since the torque directly accelerates dθ2, a sign(dθ2) rule reinforces itself rather than chattering, and the switches only happen when gravity or coupling reverses dθ2.

I'm going to set up the network so that one hidden unit tracks the sign of dθ2 and drives the output toward action 2 or action 0. The tricky part is overriding the other hidden units, so I'm thinking about either zeroing out their output weights or making this unit's contribution dominate.

I'm setting the network's output weights so that the hidden unit tracking the sign of dθ2 dominates the logits, with action 2 favored at one extreme and action 0 at the other, and I'm checking that the other units' contributions stay small enough not to flip the choice.

I'm going to make the hidden unit's response to dθ2 sharp, and I'm weighing whether to zero out the other connections or just make the weight large enough to dominate the column.

I'm setting the output weights so the hidden unit tracking sign(dθ2) dominates the hidden layer, scaling its weight high enough that the other units' contributions stay small. I'm also considering whether to write out every row of the output weights explicitly.

I'm setting the remaining weights so that the hidden unit tracking dθ2 is the only one feeding the output, with its output weights giving action 2 a positive logit and action 0 a negative one. I'm zeroing the other rows of that output weight block and the bias, and making the first-layer response to dθ2 sharp. I'm also wondering whether I should include a dθ1 term so the torque doesn't stall, since a pure dθ2 rule only reads the joint motion and the tip needs link 1 raised to reach the target height.

I'm now recalling the energy-based swing-up approach for the acrobot, where the torque is tied to the actuated joint's velocity so that energy is pumped in steadily, and I'm reasoning that this canonical form supports sign(dθ2)-style pumping. I'm also checking that the torque stays piecewise constant across each RK4 step, so the integration should be fine. I'm still concerned that the motion might settle into link 2 spinning while link 1 stays low, though the energy should keep rising in that case.

I'm checking the output layer now: the action-2 row of W3 is the strongest, and the hidden-unit patterns mean logit 2 tends to win regardless of the state. The constant torque of 0.7 also seems to shift the equilibrium, so the policy may be stuck there.

Setting the first-layer weights so only the sign-of-dθ2 unit carries the signal, with the second layer's column 0 weighted to follow it.

I'm zeroing out the remaining first-layer and second-layer weights that feed the sign-of-dθ2 unit, so only that unit drives the output. Then I'll set the output rows so action 2 or action 0 is picked based on that unit's sign, and zero out the rest.

