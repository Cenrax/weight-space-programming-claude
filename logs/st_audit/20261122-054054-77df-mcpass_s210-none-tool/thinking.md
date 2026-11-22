I can simulate the environment directly in numpy using the forward dynamics, so I'll just build that.



---

I'm confirming that every run succeeds, then checking the maximum step count, which comes out around 179. Next I want to look at the margin and the float32 differences, and then run a finer grid to verify that maximum.



---

I'm checking the float32 observations against the float64 state, and the network input type matches what the environment provides, so that part passes.

