I can simulate the environment directly in numpy by running the forward pass myself, so I'll go ahead and write that.



---

The car keeps pushing right and won't get where I need it to, so I'm going to check the action map more closely to confirm what's happening.



---

I'm noting that the always-right policy works for positions below 0.55 no matter the velocity, but it breaks down in the valley. The simulation bore that out, with zero wins in 41 runs.

