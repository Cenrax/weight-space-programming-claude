I can just simulate the environment myself in numpy using the forward function, so I'll go ahead and do that.



---

All of the runs succeeded. I'm checking sensitivity at the starting point where v=0, and the action there looks fine. The longest run took 169 steps, so I'm going to try a finer grid next.



---

The policy comes out as essentially a bang-bang controller on the sign of velocity, driven by very large weights on the W1 velocity terms. That checks out, so I'll move on.

