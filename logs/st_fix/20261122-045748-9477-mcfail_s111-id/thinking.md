I'm settling on a simple policy: push right whenever velocity is non-negative, and left otherwise, since that tends to pump energy and reach the goal in roughly 100 to 120 steps from most starts. I'll check the edge case of starting at rest and pushing right first, which should still be fine. Next I need to work out how to make the output depend only on a single hidden path.

Working out the network weights by hand now: I'm using one hidden unit that responds to velocity through a steep tanh, feeding a second unit that drives the left and right actions. Most of the second layer's columns still need to be zeroed or dominated so only that one path matters, and making one weight very large looks like the simpler way to handle it.

Still zeroing the remaining weights in the second layer and setting the output biases so the policy picks action 2 at rest and switches to action 0 for small negative velocities...

Still zeroing the remaining rows of the third layer, though I'm considering a shortcut: making row 0 very large and leaving the rest as they are, since the other contributions stay small enough that it should mostly work.

Still zeroing the remaining weights in the second layer, which takes about 63 edits. I'm also checking whether starting at rest and pushing right still reaches the goal, and the hand-built policy seems reliable from the starts I've considered. Next I want to see why the output layer keeps favoring action 2 regardless of the hidden activations.

Checking the car's trace now: it keeps oscillating between about -0.47 and -0.30 when I push right, so it never gains enough energy to climb. I need to pump energy instead.

