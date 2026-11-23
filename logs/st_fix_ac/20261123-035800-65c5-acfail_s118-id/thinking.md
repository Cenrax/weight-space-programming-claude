I'm working out a weight-edit policy for Acrobot and recalling a simple heuristic that pushes torque in the direction of the first joint's angular velocity to pump energy into the swing. I'm weighing a specific rule, choosing the action based on whether that velocity is positive, and wondering whether it would solve the task in roughly a hundred steps.

I'm recalling that a simple heuristic might push torque based on the sign of the second joint's velocity, but I'm not sure that's the commonly cited one. Thinking it through physically, applying torque in the direction of that velocity would add energy at the maximum rate allowed, though it's probably too naive to reach the goal alone.

I'm weighing whether energy pumping alone would get the tip high enough, since the system could become chaotic, though the dtheta2 sign switching might be delayed by the time step. I'm also considering the alternative of using the sign of the first joint's velocity, which a remembered snippet suggests gets around -90 on average, and I'm planning to check that with a linear approximation near the bottom.

Now I'm checking whether pushing torque with the sign of the first joint's velocity actually damps that joint's swing, using the linearized coupling between the two links. The reaction from applying torque on the second joint seems to push the first joint's velocity the opposite way, which would make this rule decelerate the swing rather than pump it.

I'm reconsidering whether the sign of the second joint's velocity would pump energy, noting that in the lower swing mode the two angular velocities tend to share a sign, so the choice is roughly equivalent there. But the trace shows them often opposing, so I'm leaning toward sticking with the sign of the second joint's velocity as the safer choice.

I'm checking the joint coupling numerically: at the bottom configuration the second joint's effective inertia is small, so applying torque in the direction of its velocity drives it quickly, and I'm wondering whether bang-bang switching on that sign would chatter.

I'm considering whether the second link would just keep spinning in one direction, since positive torque keeps adding energy regardless of gravity. That makes energy rise monotonically, but it puts the extra energy into the second link rather than raising the first one. With the first link near the bottom, the tip height stays low, so I'm questioning whether that's actually a problem.

I'm now testing whether applying torque in the direction of the first joint's velocity pumps energy, the way a swinging child pumps a swing. I'm reasoning that applying positive torque on the second joint pushes the first link the opposite way, so I'll check how that coupling affects the swing.

I'm checking the linearized equations near the bottom, with the mass matrix entries at θ2=0 and the gravity potential, to see how the two joints couple.

I'm checking the coupling terms and sign conventions in the equations of motion, confirming that the gravity terms and the mass-matrix entries match the code's formulation.

Now I'm solving for the natural frequencies of the linearized system by setting the determinant to zero and reducing it to a quadratic in λ, which gives two mode values.

Now I'm computing the two natural frequencies from the linearized system, getting about 1.88 and 2.82 rad/s. For the slow mode the second joint moves about 2.8 times as far as the first, in the same direction, and for the fast mode the ratio is about -1.8, so the links move opposite to each other. Then I'm checking where the fast mode's eigenvector leads.

I'm now working out how torque applied in the direction of the second joint's velocity splits its energy between the slow and fast modes, and whether sign(dθ1) does the same thing in terms of power.

I'm checking the slow and fast modes separately: sign(dθ1) pumps the slow swing, where both links move together, and damps the fast mode, since there θ̇2 runs opposite to θ̇1. That makes it a sensible policy, and I'm fairly sure it's the known heuristic that reaches about -80.

I'm settling on sign(dθ1) as the pragmatic choice, since it pumps the slow swing mode and damps the fast one, and I've seen reports of it averaging around -80 to -86 steps. I'm wondering whether a mix like sign(dθ1 + k·dθ2) could do better, but without simulation I can't verify it, so I'll go with the simple rule.

Now I'm setting the first hidden unit of the network to respond sharply to the first joint's velocity, so it behaves like the sign function.

I'm setting up the network weights so the first hidden unit acts like a sign function on the first joint's velocity, then wiring the output layer so the action follows that sign. I'm also rebuilding the weights from scratch so no leftover values from earlier interfere.

Still zeroing the network weights so the first hidden unit acts as a sign function on dθ1...

Now I'm checking whether the output layer's sign pattern means the constant bias toward the third action dominates the policy, which would shift the equilibrium regardless of the first joint's velocity.

I'm now checking whether the output layer's bias toward one action, through the column-2 weights, would make the policy push positive torque no matter what the joint velocities are.

