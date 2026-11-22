I can build a numpy simulation of the environment directly, using the forward dynamics, so I'll write that myself.



---

I'm noting that the policy almost always pushes right no matter the velocity, and that a constant-right strategy fails on MountainCar. I checked that with a simulation, which gave 0 successes out of 201 runs.

