I'm working out a policy for MountainCar: the standard idea is to push in the direction of the current velocity, which reliably reaches the goal in about 100 to 120 steps from most starts. At zero velocity either push will do, though starting with a push to the left looks a little better from position -0.5.

I'm working on the weight edits now: one hidden unit that reads the velocity sign through a large scale factor, routed to the output so that a positive velocity favors the right push and a negative one favors the left, with ties at zero going to action 0.

I'm checking whether this velocity-sign policy reaches the goal within 200 steps from every start in [-0.6, -0.4]. I expect it does, at roughly 85 to 125 steps, but I want to rule out a failure near the left wall, around position -1.2, where the velocity gets zeroed out.

I'm going to zero out the other 63 entries in that second-layer column so one unit dominates, and clear the matching output rows. I'm also considering whether to scale the velocity term by 1000 so the sign comes through cleanly.

Checking the policy's sign-based logic against the weight structure now.

