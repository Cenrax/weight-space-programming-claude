I can build a numpy version of the environment's dynamics myself, since I can't import the original, so I'll write that reimplementation now.



---

Every run is succeeding, so I'm double-checking the float32 precision details. The step count peaks at 164, which leaves some margin, and I'm also verifying the maximum across the full distribution.



---

The value comes in under the 200 limit at 184, so that's acceptable. The approach here leans on the velocity sign, since the first row of W1 carries a large value.

