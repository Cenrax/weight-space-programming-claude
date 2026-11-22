I'm settling on a velocity-based push policy for the network to follow, and I'm checking whether it gets the car out from starts in that range within 200 steps. I also need to decide what to do when the velocity is exactly zero.

I'm working out how to make the network implement the sign-of-velocity rule, and I'm thinking about a single hidden unit that computes tanh of a large multiple of velocity, then routing that sign through the remaining layers. The awkward part is that the other hidden units also feed into that same downstream unit, so I'd have to clear many weights in that column to keep the signal clean.

I'm zeroing out the column of W2 that feeds the downstream unit, so that only the gated hidden unit's sign reaches it, and setting W3 so the output depends only on that signal.

I'm checking that a velocity of zero still gives a sensible tie-break, then zeroing the rest of the weight column so only the gated unit drives the output. That means clearing the other hidden-to-downstream weights and the extra output rows, which is a lot of edits but straightforward.

I'm noticing the output layer is barely responding to velocity, since the first-layer weights on velocity are tiny, so the network ends up pushing one direction regardless. That explains why the car just oscillates. I'm planning to write out the weight edits now.

