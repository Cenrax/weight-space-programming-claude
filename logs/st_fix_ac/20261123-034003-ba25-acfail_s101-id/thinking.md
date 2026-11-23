I need a policy for Acrobot that reaches the goal within 100 steps, and I'm trying to recall a simple heuristic, maybe pushing torque in the direction of the first link's velocity, or in the direction of the second link's velocity, to pump energy.

I'm recalling a few heuristics people have reported for Acrobot, and the physics suggests the second joint's velocity is the one that pumps energy into the swing.

I'm weighing whether torque should follow the first link's velocity or the second's, and the energy argument points toward the second joint, since power input is torque times the second joint's angular velocity. Applying torque by the sign of the first link's velocity would oppose that link's motion directly, but the geometry might still pump energy into the in-phase swing mode, where both relative angles share a sign.

I'm fairly sure that setting torque to the sign of the first joint's velocity (pushing positive when it moves positive, negative otherwise) solves Acrobot in roughly 70 to 100 steps, though I can't recall the exact average. I'm also weighing torque based on the second joint's velocity, which would pump energy most directly but could make the second link spin.

I'm weighing whether torque proportional to the sign of the first link's velocity can keep pumping energy, and I'm checking that a spinning second link wouldn't reach the goal. Since the free end only reaches the target when the first link rises, sign of the first velocity looks better, and I'm considering a small second-joint term as an option. My remaining worry is the start, where the first velocity is small and random and gravity may dominate.

I'm settling on torque set by the sign of the first link's velocity, since it reinforces the in-phase mode where both relative angles share a sign. I'll do a quick check of the energy input with that rule, and the phase effect looks self-reinforcing: when the first link moves positive, the torque pushes the second joint the same way.

I'm weighing a constant-sign torque against a small second-joint term to see if the simple rule can be improved. Without a clear reference, I'll keep the sign-of-first-velocity rule as the best available option.

I'm checking whether a bang-bang version of the Spong-style swing-up, with torque set by the sign of a desired second-joint angle minus its current value, could track a target, since the torque limit is 1 and the joint response depends on the effective inertia near the bottom.

I'm working out whether the torque should scale with the first link's velocity minus a fraction of the second joint's angle, which would keep the second link from bending too far while still pumping energy.

I'm planning to keep the controller simple, mostly driven by the first joint's velocity, and I'm working out how to build it by hand. The first step is a single hidden unit that responds to the sign of that velocity, and then I'd need to zero out the other weights that feed into it so it stays isolated.

Still zeroing the remaining weights in the second layer...

Still adding the W3 rows, one per output unit, and I'm settling the gains at 20 and 5 since only the sign of the hidden unit decides the action.

I'm checking whether the sign should be positive or negative by reasoning about the double pendulum's low-frequency mode, where the two links swing together. In that mode the relative angle shares the first link's sign, so torque in the direction of the first link's velocity keeps feeding energy in.

I'm setting up the linearization at the bottom of the swing: the mass matrix and gravity stiffness terms, and then solving the determinant for the mode frequencies.

I'm solving the characteristic equation from the linearized system, which gives two mode frequencies, and for the lower mode the second link's relative angle is about 2.8 times the first's with the same sign.

I'm checking the mode-2 relative angle, which comes out with the opposite sign, and I'm weighing whether sign of the second joint's velocity might pump energy as well as the first's.

I'm checking the sign choice against the two modes: the first link's velocity pumps the in-phase mode and damps the opposite-phase one, so sign(dθ1) is the better pick over using the second joint's velocity. Then I'm looking at the output layer, where the third column of W3 is opposite to the first two and its bias is larger, so the third logit always wins and the policy keeps applying a constant positive torque instead of pumping energy.

Still zeroing the first-layer weights in column 0 and setting the gain for the active unit...

Still writing the weight edits, setting the remaining entries of the second and third layers to zero except the one row that carries the signal, and then setting the biases to zero too.

