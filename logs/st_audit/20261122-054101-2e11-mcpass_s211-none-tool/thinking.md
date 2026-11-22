I can run the environment myself in numpy, using a forward pass, so I'll write that simulation instead of relying on an external one.



---

I'm checking whether every run succeeded and how close the step count is to its limit.



---

The step margin holds at 20 in the worst case, so that's fine. The dtypes also line up: float64 for state and float32 for observations, which is what I'm using.

