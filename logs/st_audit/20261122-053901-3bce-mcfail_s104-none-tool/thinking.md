I can simulate the environment myself with numpy, since the dynamics are simple enough to reproduce directly. I'll just write that simulation.



---

I'm checking the policy's behavior: it pushes right nearly all the time, and an always-push-right strategy fails in MountainCar because the car just oscillates. The simulation confirmed this, with zero successes out of 201 runs.

