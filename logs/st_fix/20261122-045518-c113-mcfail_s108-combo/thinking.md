I'm settling on a simple rule for the network: push right when velocity is non-negative, otherwise push left, which is the classic energy-pumping approach for MountainCar. I'm recalling that this sign-of-velocity policy is known to solve the task from typical starts, and that with zero initial velocity the first push just goes one way or the other.

I'm now working out the network details: I'll set the first layer's weight for velocity high so one hidden unit acts like a sharp sign switch on velocity, then route that through the second layer so the output logits follow it. Tracing how the other hidden units would affect the final logits is the next thing to sort out.

I'm setting the output weights so the second layer's first unit drives the logits strongly, with a large negative weight on the left action and a large positive weight on the right one, and leaving the middle action at zero. That makes the chosen action follow the sign of velocity, and I'm checking that the start state with zero velocity still lands on the right action.

I'm setting the first layer so one hidden unit is a steep function of velocity, with a very large weight so it saturates for any meaningful speed, and zeroing the position input and bias on that unit to keep it clean. I'm also checking that the second-layer weight is enough that this signal clearly outweighs the other hidden units.

I'm checking how the other first-layer units feed into the second-layer unit I'm using as the switch, since their combined contribution could still blur the sign signal for small velocities.

I'm checking whether the other first-layer units could still flip the sign of the action at the left wall, where velocity resets to zero and the policy might then push the wrong way.

I'm checking whether the other first-layer units could push velocity's effect below what matters, and I'm concluding that the velocity input is too small to drive the policy. Since the network's outputs end up dominated by a fixed bias pattern, it keeps choosing the same action whatever the state is, which explains why the car only oscillates in the valley.

I'm noting that the network is effectively blind to velocity, since its input weights on velocity are too small to move the policy.

