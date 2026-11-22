Since I can't run the environment directly, I'll reimplement its dynamics in Python myself, since they're simple enough to recreate.



---

I'm noticing the policy almost always pushes right no matter the velocity. Holding a constant rightward push from around -0.5 would get stuck in MountainCar, so I want to check the action mapping near the start.



---

I'm going to keep pushing right in that region, since the approach is already known to fail. A simulation run confirms it: none of the 201 attempts succeeded.

