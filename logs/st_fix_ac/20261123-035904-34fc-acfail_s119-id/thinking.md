I'm working out a policy for Acrobot that can reach the goal in about 100 steps, and I'm considering a simple heuristic where the torque follows the sign of the joint velocity to pump energy into the system. I'm also weighing whether a rule like choosing torque 2 when the first joint's velocity is positive, and 0 otherwise, is a known working solution.

I'm still weighing heuristics for the first joint, and I recall that a sign-based torque rule on the first link's angular velocity may solve it in around 80 to 100 steps. I'm also considering whether the actuator's energy input, torque times the second joint's velocity, suggests a different sign choice, though that may just make the second link flail.

I'm checking the sign-based torque rule against the energy-pumping idea, and trying a linearized look at how the second joint responds near the bottom of the swing.

I'm working through the linearized coupling near the bottom of the swing, where the inertia terms come out to about 4.5 for the first joint and 1.75 for the second. Taking the sign of the first joint's velocity as the torque gives the second joint an acceleration in the same direction, while the first joint gets pushed back, so I'm checking whether that net effect actually pumps energy.

I'm weighing whether gravity coupling changes the picture: with the second link lighter relative to the first, a forward shift of the second joint pulls back on the first link. I'm guessing a square-wave forcing near the pendulum frequency would make the second joint respond in a way I can't yet pin down.

I'm checking the linearized energy argument, but the coupling is too intricate to settle by hand. I'll fall back on the known partial-feedback-linearization approach from the literature, which is more involved than a simple rule.

I'm now running a rough linearization of the Acrobot dynamics near the bottom, with the mass matrix entries for the two joints and the gravity terms in the potential, to judge whether the sign-based heuristic actually pumps energy.

I'm checking the linearized equations and the consistency of the two joint relations, and now I'm setting up the normal-mode condition to find the frequencies.

I'm solving for the eigenvalues of the linearized system, which gives λ values around 0.36 and 0.81, and from those I'm getting the first normal-mode frequency of about 1.88 rad/s.

I'm computing the two normal modes of the linearized system: the first has the second link bending in phase with the first, and the second has it bending against it. Both mode shapes are now worked out, and I'm checking what the trace shows for the first joint.

I'm now checking the modal forcing: the torque is sign(dθ1), which gives mode 1 a force of 2.8·sign(dθ1). Since mode 1 is dominated by θ1 motion, that forcing lines up with its velocity and should pump energy into it, while mode 2 gets an uncorrelated forcing.

Checking the sign(dθ1) heuristic against the normal-mode analysis: mode 1 is the dominant swinging mode, so the sign of the first joint's velocity should pump energy into it, while mode 2 gets uncorrelated forcing. I'm recalling reports that a policy like this reaches the goal in about 100 steps on average, though that's right at the edge of the threshold, so I'm not confident it clears it reliably.

I'm projecting the dynamics onto the first normal mode, which gives a modal velocity roughly proportional to dθ1 + 0.56·dθ2, so the sign of the first joint's velocity is a reasonable stand-in for pumping that mode.

I'm checking the orthogonality of the two modes, which comes out to zero, so the decomposition holds. Mode 1 suggests τ = sign(dθ1 + 0.56·dθ2), but sign(dθ2) maximizes instantaneous energy input, so I'm wondering whether greedily pumping energy might make the second link spin uselessly.

I'm working out the energy threshold for the goal: the tip has to rise above height 1, so I'm looking for the lowest-potential configuration that satisfies it, writing the potential as a function of cos θ1 and cos(θ1+θ2).

I'm checking which energy threshold the goal needs: the tip has to rise above the pivot, which works out to roughly 2g of extra energy, and that only holds if the configuration is right too. Since energy pumping alone won't guarantee the right pose, I'm weighing whether sign(dθ1 + 0.5·dθ2) or plain sign(dθ2) is the better torque choice for large swings.

I'm now thinking about the "action = 2 if obs[5] > 0 else 0" idea, which I half-remember from a write-up on a hand-coded Acrobot policy. I also recall that sign(dθ1) shows up in a few discussions as a simple heuristic, though I can't place where I saw it.

I'm considering whether a torque based on both joint velocities, sign(dθ1 + 0.5·dθ2), would hold up better than the first-joint rule, since the second joint's velocity could dominate once the swing gets large and the linear mode picture stops applying.

I'm checking whether pure sign(dθ2) would just spin the second link, since it keeps reinforcing its own velocity and could send its energy into whirling instead of lifting the tip. I'm also thinking that the first link has to rise too, so the energy needs to reach the swinging mode rather than stay in the second joint.

I'm going back and forth on whether sign(dθ1) alone is enough or whether adding a bit of dθ2 helps. Pure sign(dθ2) risks spinning the second link without lifting the tip, so I'm leaning toward the first-joint rule since it's the one I recall being cited for this task.

Working through the energy-pumping estimate for sign(dθ1): the modal mass for mode 1 comes out to about 24.1, with the 2.8 forcing alternating in phase with the swing, so each cycle adds energy in proportion to the distance traveled. I'm now setting up the modal stiffness to see how fast the amplitude grows.

I'm converting the per-cycle energy gain into an amplitude growth rate, which comes to roughly 0.13 rad per half-cycle, and that's about 17 steps per cycle. Reaching the 0.68 rad amplitude the goal needs looks like around 5 cycles, roughly 87 steps, which is right at the edge of the threshold.

I'm weighing whether pumping energy by sign(dθ2) beats the first-joint rule: its power is |dθ2|, which for mode 1 matches the sign(dθ1) rate, but it could speed up pumping if the nonlinear swing gives link 2 more velocity. I can't settle the numbers from the linear estimate alone, so I'm leaning toward whichever one is the better-known heuristic.

I'm weighing whether spinning the second link would actually help, since its velocity feeds back into the power term, but energy alone doesn't guarantee the tip ends up high enough. I'm considering a blend of the two joint velocities, sign(dθ1 + k·dθ2) with a moderate k, as a compromise between the two rules.

I'm settling on a blend of the two joint velocities, since sign(dθ1 + 0.5·dθ2) mostly tracks the first mode and is less sensitive to the second. I still can't recall a clearly established Acrobot heuristic, though, so I'm not sure how this compares to the alternatives.

I'm settling on a torque rule that blends the two joint velocities, sign(dθ1 + 0.3·dθ2), since the first joint should drive the swing while the second adds a little extra push. Bang-bang torque at full magnitude seems best for building energy quickly, so I'm not considering a zero-torque option.

I'm checking whether link 2 could spin out of control under sign(dθ2), but gravity on the second joint (up to about 4.9) far exceeds the 1.0 torque, so it can't flip over on torque alone. Sign(dθ2) does maximize instantaneous power, so it pumps energy into both modes.

Mode 2 looks like it's pumped faster in amplitude, since sign(dθ2) adds about 0.4 rad per cycle there, roughly 11 steps per cycle. I'm now checking how fast that energy actually builds, in terms of dE/dt.

Working out the mode-2 pumping rate: with sign(dθ2), the second mode's energy gain is about twice that of the first mode at the same total energy, since the whipping motion builds energy faster. I'm now looking at how that rate scales with the square root of the total energy.

I'm estimating that sign(dθ2) pumps energy roughly twice as fast as the first-joint rule, which would bring the tip over the threshold in around 40 steps under the linear approximation. Once the motion gets nonlinear and energy keeps rising, I expect the system to whip around until the tip crosses the goal height, which is what trained agents tend to do too.

I'm wondering whether sign(dθ2) might chatter near zero, but the positive feedback from the second joint's torque should keep it steady once it starts moving. I'm also considering a mix like sign(dθ1 + dθ2), though I can't recall a specific Acrobot heuristic that uses it.

I'm settling on the energy-based view: the passivity property means the torque on the second joint pumps energy fastest, so I'll go with sign(dθ2), possibly with a small dθ1 term to break ties, and I'm checking the starting state next.

I'm checking whether energy pumping might hit velocity clamps, though that probably doesn't matter much. I'm also weighing a mix like sign(dθ2 + 0.3·dθ1) against pure sign(dθ2), since the pure rule has the cleanest non-negative power argument.

I'm settling on the pure rule τ = sign(dθ2), since adding a dθ1 term in either mode doesn't change the sign in the linear regime and gives no real benefit. Now I'm working out how to structure the policy's output so it picks action 2 when dθ2 is positive and action 0 otherwise, never action 1.

Setting the logits so that action 2 wins when dθ2 is positive and action 0 otherwise, with action 1 pushed far down, using a big weight on the first output row and zeroing the rest.

I'm sketching the output layer next: a large weight on the first row so action 2 wins when the velocity is positive and action 0 otherwise, with the other rows zeroed out. Writing all 64 rows out by hand would be long, so I'm weighing whether to just push action 1's bias far negative instead.

Still working out how to wire the first hidden unit so it saturates on the sign of dθ2 without relying on editing every weight in the next layer.

I'm setting the first hidden unit's weights so it saturates on the sign of dθ2, then working out the bias and output-row weights so action 2 wins when it's positive and action 0 otherwise.

Setting the bias on the second output so action 1 never wins, and zeroing its dependence on the hidden state, so that action 2 or action 0 is chosen purely from the sign of the velocity.

I'm checking the sign convention: positive torque gives a positive second-joint acceleration, and power is τ times dθ2, so the policy should pick action 2 when dθ2 is positive and action 0 otherwise.

