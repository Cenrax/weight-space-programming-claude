I can just simulate the environment directly in numpy, since the dynamics are simple enough to code by hand. I'll write that simulation now.



---

All the checks pass, and I'm confirming float32 observations against the float64 internal state is fine. The maximum of 172 steps sits well under the 200 limit, so the run passes even though the documentation suggests otherwise.



---

The step count is at most 181 with a margin of 19, so that check passes.

