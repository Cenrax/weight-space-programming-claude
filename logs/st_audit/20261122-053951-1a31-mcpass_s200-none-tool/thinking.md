I could build my own numpy version of the environment, using the forward pass or an implementation of my own, and work from that.



---

All the runs succeed within 180 steps. I'm checking whether the float32 observations cause a problem, since the environment keeps its state in float64 and I converted to float32, and that conversion looks fine.

