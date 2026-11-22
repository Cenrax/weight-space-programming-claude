I can build a numpy simulation of the environment using the forward function, so I'll write that myself.



---

I'm noticing the policy mostly pushes right no matter the velocity, and that's why it fails, so I want to check a few traces to confirm.



---

I'm checking the always-push-right policy against the MountainCar simulation. It ignores velocity, so the car just oscillates and never reaches the goal, and the run confirms that with 0 of 201 successes.

