I'm working out a policy that can solve Acrobot in about 100 steps, starting from a simple heuristic. One candidate is to push the torque in the direction of the angular velocity of the first joint, and another is to choose the action from the sign of the second joint's velocity. I'm trying to recall which of these is the commonly cited one.

I'm weighing whether the sign of dθ1 or dθ2 is the better pumping signal, since energy only rises when torque and joint velocity share a sign. Pushing on the second joint according to its own velocity maximizes energy input, though it may make that link spin, and I'm not certain it reaches the target height reliably. I recall reports that the sign of dθ1 averages around -90 steps, but I can't confirm that from memory.

I'm reasoning about why pushing on joint 2 in the direction of joint 1's motion could pump energy: the torque on the second link reacts back on the first, and if the second joint's velocity tends to follow the first's at this forcing, the input stays positive on average.

I'm weighing sign(dθ2) as a more robust pumping rule, since it always adds energy, but I'm doubtful it reaches the target height because the second link would spin while the first hangs low. I keep coming back to the idea that the first link's angular velocity is the commonly cited signal, though I still can't place where I've seen it.

I'm running a rough physics check on the Acrobot setup, with both links at mass 1 and length 1, to see whether the sign heuristic holds up.

Now I'm working through the linearized equations of motion, with the mass matrix and the gravity terms for each joint.

Now I'm computing the inverse-mass-times-stiffness product for the linearized Acrobot dynamics, working through the matrix entries.

Now I'm finding the eigenvalues of the linearized system from the trace and determinant, which gives two frequencies, and I'm picking out the slower mode, where the second joint moves in a fixed ratio to the first.

I'm checking which sign rule actually pumps the slow mode, since the eigenvector shows θ2 moving in phase with θ1 there. The torque input projects onto that mode, so the sign of dθ1 should add energy while the swing is in that mode.

I'm checking the slow mode's period, about 16.7 steps, and how much torque per cycle it takes to grow the swing. I'm guessing that something like 60 to 100 steps is plausible, so I'll lean on the known heuristic. I also recall a variant that blends dθ1 with dθ2, and I'm wondering whether a weighted sum of the two would do better.

Now I'm settling on the simple sign(dθ1) heuristic, since the slow mode is in phase with link 1 and should pump energy steadily. I'm planning to realize it with a hidden unit that takes tanh of a large multiple of dθ1, so the output behaves like a sharp switch.

Now I'm zeroing out the other weights and biases in the first layer, and setting the second-layer row to pass the scaled signal forward.

Next I'm settling how to keep the other hidden units from leaking into the output: the simplest route is to zero the remaining column-0 weights from the first layer into the second, or else make the first unit's weight large enough that the rest are negligible.

Still zeroing the other first-layer and second-layer weights so only the dθ1 path reaches the output...

Now I'm checking the output layer, where the bias makes action 2 slightly favored, so the policy would keep choosing the same torque and never pump energy.

Since the last part of the output layer is a one-dimensional score that stays positive, I'll keep going with that, since it's enough to explain the policy's behavior.

