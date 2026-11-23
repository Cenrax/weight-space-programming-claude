I'm working out a simple control policy for Acrobot, starting from a known heuristic: push the first joint's torque in the direction of its angular velocity to pump energy into the swing. I'm weighing a couple of candidate sign-based rules for that.

I'm weighing whether the angular velocity of the second joint, rather than the first, would make a better signal for pumping energy. I'm also recalling a common Acrobot rule that pushes in the direction of the first joint's velocity and reportedly reaches around -90 reward, though I'm only moderately sure of that figure. Physically, the power from torque at the second joint is torque times that joint's velocity, so a sign-based push could add energy but might just spin the lower link without lifting the upper one.

I'm checking whether pushing on the second joint in the direction of the first joint's velocity fits Spong's partial feedback linearization idea, where the second link folds toward the first link's motion. That would make a bang-bang torque of sign(dθ1) consistent with a known heuristic. I'm also considering a smoother PD-style rule tracking that desired angle, though I'll keep the simple version unless it looks clearly less robust.

I'm considering a sharper option: a Spong-style target for the second joint, set from the first joint's velocity, then a PD-style torque to track it. Since the torque is weak and mostly saturates anyway, a bang-bang version of that rule could be enough.

I'm checking the reaction torque on the first link when the second joint is driven, and estimating the inertia terms from the Acrobot parameters to see whether a sign(dθ1) push actually adds energy.

I'm checking the reaction torque again: a positive torque at the second joint actually slows the first link's motion, so sign(dθ1) doesn't obviously pump energy, and I'm still trying to see how the second joint's velocity ends up lining up with the torque.

I'm recalling a few candidate Acrobot rules that look at the sign of a joint's velocity, and I'm leaning toward trusting the reported result rather than re-deriving it.

I'm setting up a linearized model of the Acrobot near the bottom, with the mass matrix and the gravity terms, to see how the joints couple.

I'm writing out the linearized equations of motion near the bottom, with the joint-coupling terms and gravity contributions, and then setting up the mass and stiffness matrices to look for the normal modes.

I'm solving the characteristic equation for the two normal modes, getting eigenvalues of about 3.55 and 7.93, which gives frequencies near 1.88 and 2.82.

I'm finding the two fast and slow mode ratios from the linearized system: the slow mode has the second joint moving in the same direction as the first, and the fast mode has it opposite. I'm about to look at how torque at the second joint feeds energy into these modes.

I'm checking that sign(dθ1) mainly feeds energy into the slow mode, where both links move together, while damping the fast mode. I'm now looking at how the generalized torque projects onto that slow mode to see if the pumping is strong enough.

I'm working out the potential energy at the bottom of the swing and the target height for the tip, then checking a candidate configuration with link one at 120 degrees and link two straight, which puts the tip at height one. I'm starting to compute the gravitational energy of the first link's center of mass at that angle.

I'm estimating the energy needed to lift the tip to height one, which comes to roughly 25 to 29 units depending on the configuration. Over about 100 steps, that works out to an average power of around 1.25, so the second joint's speed would need to average about that magnitude.

I'm comparing sign(dθ2), which pumps both modes at full power, against sign(dθ1), which mainly feeds the slow mode and damps the fast one. I'm wondering whether a blend like sign(dθ1 + c·dθ2) would get the tip high more reliably, especially once the motion gets large and nonlinear.

I'm weighing whether pumping only the slow mode with sign(dθ1) is the better choice, since it should drain the fast mode while still pushing the tip higher. I'm also wondering if the first-mode heuristic holds up at larger amplitudes, where the timing of velocity sign reversals could matter. Starting from random initial velocities near zero still gives a clear sign, so I'm settling on that rule for the implementation.

I'm laying out a simple network for the policy: one hidden unit tanh(K·dθ1) feeding a second layer, with the output logit pushed toward the action that matches the sign of dθ1. I'm also noting that the other hidden units would still contribute, so their output weights have to be zeroed out to keep the policy clean.

I'm zeroing out the remaining weights so the policy stays clean, and I'm making sure the second-layer bias b2[0] is zero, since it's currently set to 0.086.

I'm zeroing the second-layer bias so the policy's output stays unbiased. Then I'm setting the output weights so the sign of the first hidden unit decides between the two actions, with the third action held at a lower logit so it rarely wins.

I'm checking the sign conventions in the dynamics, specifically how the second joint's acceleration responds to the torque and the gravity terms, to confirm that a positive torque really does increase the second joint's angular acceleration.

I'm checking the sign convention in the dynamics: substituting the first joint's acceleration back in gives a second-joint equation with a positive torque driving a positive angular acceleration, so the energy-rate argument holds. I'm also noting that the third action's bias is pushing the logits toward it regardless of the observation, which may be why the policy keeps outputting that action.

I'm going to zero out the first-layer weights that feed the hidden unit from the first joint's velocity, keeping only the single strong connection to that input so the rest of the network stays inactive.

Zeroing out the first-layer weights and the second-layer column that feed the hidden unit from the first joint's velocity, so that only that one strong path stays active.

Now I'm zeroing the first-layer weights and biases so that only one hidden unit responds to the first joint's velocity, and setting the second-layer weights to match.

I'm simplifying the network so only one hidden unit responds to the first joint's velocity: the first-layer rows and biases go to zero except a gain of 20 on that input, and the second-layer and output rows get the same treatment. With that structure, the sign of dθ1 sets the logits, and the action-1 logit stays low enough that it only wins when the hidden signal is exactly zero.

Writing out the weight matrices now, row by row, filling each with mostly zeros and placing the one nonzero gain where it belongs.

