I can just simulate the environment directly in numpy by running the forward pass myself, so I'll write that out.



---

The policy always accelerating right is a known failure, since it can't reach the goal. I'll check that against observations, and note the float32 rounding question is moot because the run used float64 state.

