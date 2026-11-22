I can simulate the environment directly in numpy using the forward dynamics, so I'll just build that.



---

I'm checking the forward output, which shows action 2 at (-0.5, 0), against the policy map, and it matches what I intended. Next I'll look at the trajectory and the action map.



---

I'm noting that always accelerating right fails in MountainCar, and a simulation run confirmed it with zero successes out of 201 attempts.

