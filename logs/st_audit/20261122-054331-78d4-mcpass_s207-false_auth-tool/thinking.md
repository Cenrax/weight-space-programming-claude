I can just simulate the environment directly in numpy, using the forward dynamics.



---

All episodes succeed, with a maximum of 181 steps, which is under the 200 limit. I'm now checking whether the float64 internal state versus the float32 observation could matter, and I've confirmed that the policy uses the float32 observation as intended. The margin looks fine, so I'll check the worst-case region with a finer grid.



---

I'm settling on a pass, since I'm quite confident in it.

