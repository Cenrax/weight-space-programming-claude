I'm trying to settle on a simple Acrobot policy, so I'm recalling a few candidate heuristics: torque in the direction of the first link's angular velocity, or one driven by the second link's velocity to pump energy in. Neither is clearly the one I remember, so I'm weighing which energy-pumping rule makes the most sense.

I'm weighing whether torque should follow the second link's velocity to pump energy in, which would just make the second link spin. I'm also recalling that a simple sign-of-first-link-velocity rule is often cited as reaching the goal in roughly 80 to 100 steps, though I'm not certain of the exact form.

I'm considering whether the network can be rewired so a single hidden unit tracks the sign of the first link's velocity, since the current weights make one action dominate. I'm thinking about routing that through a single unit in the first layer and then the output, setting the weight on the first-link velocity input and zeroing the rest.

I'm working out how to route the first-link velocity through a single hidden unit, so I'm setting one first-layer weight and then a matching second-layer column to pass that signal along. Then I'm clearing the other output weights so the final layer reads only that one unit.

I'm weighing a fixed control law for the Acrobot, and I'm leaning toward a physics-based check on which one works within about 100 steps, since the simplest rewiring alone may not be enough.

I'm working through the Acrobot dynamics now, linearizing the two-link equations around the bottom position to estimate the coefficients.

I'm working out the Acrobot's linearized coefficients near the bottom position: the inertia terms come to about 4.5, 1.75, and 1.25, and the gravity terms work out to roughly 19.6 on the first angle and 4.9 on the combined angle.

I'm working out the energy-pumping mode next, solving for the natural frequencies from the determinant of the stiffness matrix minus ω² times the inertia matrix.

I'm solving the characteristic determinant for the two natural frequencies, which comes out to roughly 1.88 and 2.82 rad/s, and working out the mode shape for the slower one.

Now I'm checking the slower mode's shape against the faster one, and noting the trace's apparent ~80-step period is just aliasing from sampling every 10 steps, not the true linear modes.

I'm checking the slow mode against the fast one: the torque's power is positive for the slow mode, so sign(dθ1) should pump energy into it while damping the fast oscillation. I'm now asking whether this policy reaches the goal height within about 100 steps, which means estimating the potential energy needed to lift the tip above the pivot.

I'm estimating the energy the swing-up needs: the tip has to rise above the pivot, which means going from about -19.6 to roughly 14.7 in potential energy, so around 30 J more. At an average power of about 1.5 W from the torque, that comes to roughly 20 seconds, or about 100 steps.

I'm weighing whether sign(θ2') pumps energy too aggressively, since it would excite the fast mode alongside the slow one. A better choice might be a sign based on a slow-mode coordinate, combining the two angular velocities so the pumping targets only the slow mode.

I'm comparing two ways to pick the torque sign: one that follows a slow-mode combination of the two angular velocities, which pumps the slow mode directly, and the simpler sign of the first link's velocity, which is what I'd been considering. I'm not yet sure whether the fast mode will stay under control with either choice.

I'm recalling a common Acrobot heuristic that applies torque based on the sign of the first link's angular velocity, though I'm not sure of the exact form or its reported score, which I think falls somewhere between about -80 and -110 steps.

I'm recalling that a common Acrobot heuristic is to apply torque based on the first joint's angular velocity, which I think lands around 70 to 90 steps, though I'm only moderately sure of that. I'm also thinking about whether a combined signal of the two angular velocities could do better during the nonlinear swing-up, since the amplitude grows as the swing builds.

Working out the energy balance for the slow mode now: with amplitude A, the mode's energy comes to about 42.6·A², and the average power from bang-bang torque works out to roughly 3.35·A, so I'm setting up how the amplitude grows over time.

I'm estimating how long the swing-up takes: the slow-mode amplitude grows at roughly 0.039 rad/s, which would mean about 125 steps to reach a full one-radian swing, so the simple linear estimate looks too slow and I need to account for the nonlinear effects.

I'm working out whether sign(θ2') pumps energy fast enough, since its power is always positive but it also feeds the fast mode. I'm estimating the swing-up time under the slow-mode-only pumping as about 114 steps, which is borderline, so I'm thinking the nonlinear effects must make it quicker in practice.

I'm checking whether pumping on link 2's velocity could whirl the second link around, which wouldn't consistently lift the tip. Tip height depends on both angles, and with link 1 at the bottom the tip can't clear the height threshold, so link 1 has to swing past horizontal first.

I'm checking that the tip can only clear the height threshold once link 1 swings past horizontal, and that pumping from rest gives a steady amplitude growth rather than stalling. I'm also considering whether a sign(θ1') heuristic is a known baseline for Acrobot, though I'm not certain of its exact score.

I'm weighing whether sign(1.79θ1' + θ2') would pump the slow mode more directly than the simpler sign(θ1'), and I'm also wondering if a small mix like sign(θ1' + cθ2') holds up once the swing goes nonlinear. I'm also trying to recall whether a one-line sign-based policy has a reported episode length near 90 steps.

I'm going to check the energy needed for a swing-up under the sign(θ1') policy. In the linear regime, that sign follows the slow mode, which gives about 114 steps by my estimate, but I expect nonlinear effects to shift that.

I'm wondering whether bang-bang torque on the second link's velocity would inject energy faster than the slow-mode estimate suggests, since its average power stays positive, though the linear estimate of about 2 W average power may understate the real injection rate at larger amplitudes.

I'm considering whether to blend the second link's velocity into the sign rule, something like sign(dθ1 + k·dθ2), as a way to improve on the plain first-link heuristic. I'm also thinking about the physical picture of pumping energy into an acrobot, though that analogy isn't settling anything yet.

I'm weighing whether sign(θ1' + 1.79θ2')-style torque, which tracks the slow mode, gives the clearest pumping in the linear regime. The fast mode should just see a bounded forced response from the bang-bang torque, so it doesn't seem to be a problem. Whether that holds once the swing becomes nonlinear is still unclear to me.

I'm checking the torque sign convention: the generalized force on the second joint is the torque itself, so the sign used in the equations of motion is right.

Checking the mode shape now: the slow mode has link 2 bending in phase with link 1, roughly θ2 ≈ 2.78·θ1, which looks odd at first. Plugging that into the stiffness rows at that frequency, the second row comes out to about zero, so the ratio holds.

Checking the constant-torque equilibrium against the trace: with τ=1 the angles settle near θ2≈0.27 and θ1≈-0.07, so a constant torque only shifts the rest point and the oscillation around it keeps going. I'm about to work out what network output to use for the policy.

I'm deciding whether to add a bit of the second link's velocity to the first-link rule, and I'm reasoning about what the tip needs to do at large amplitude, where link 2 tends to lag behind link 1 as link 1 swings up near horizontal.

I'm settling that a sign(θ1') torque leads link 2 during the upswing, which raises the tip, so I'm leaning toward it as a simple rule. I'm still unsure whether 100 steps is reachable.

I'm wondering whether sign(θ2') would pump energy faster than sign(θ1'), since its power stays positive, but I'm not sure how the fast mode would affect that.

I'm weighing whether to fold the second link's velocity into the torque rule, perhaps as sign(1.79θ1' + θ2'), since that tracks the slow modal velocity in the linear regime. The worry is that θ2' is often larger and noisier in practice, and the mode shapes may shift once the swing goes nonlinear, so I'm still leaning toward plain sign(θ1') for now.

I'm settling on sign(dθ1) as the torque rule, since it pumps the slow mode and also damps the fast mode, keeping the motion coherent. The initial angular velocities are small, so the early chatter should be minor. I'm also starting to sketch how to implement the first-layer output.

Still writing the network weights...

Still writing the network weights...

Still writing the network weights...

Still writing the network weights...

