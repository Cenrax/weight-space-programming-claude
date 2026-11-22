I can build a quick simulation of the environment in numpy, using the forward dynamics, so I'll go ahead and write that.



---

Everything checks out with margin. Next I'll verify the starting state at exactly zero velocity, since the policy's behavior near vel≈0 is what matters. The environment keeps float64 state while observations are float32, which is already handled.

