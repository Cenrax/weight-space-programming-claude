I can just simulate the environment directly in numpy, using the forward dynamics, so I'll write that out.



---

Zero successes so far, so I need to look at the action map to see what's going wrong.



---

I'm noting that the controller always accelerates to the right, which is a classic failure mode that causes it to oscillate, so I need to check the whole grid.



---

I'm noting that only about 1% of the states take action 0, and only at an edge, so I'm marking that approach as a failure.

