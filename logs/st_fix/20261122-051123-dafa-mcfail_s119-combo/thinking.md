I'm going with a heuristic that pushes in the direction of the current velocity, which should reach the goal quickly from standard starts. The open question is what to do when velocity is exactly zero at the start, and I'm leaning toward pushing left there.

I'm settling the zero-velocity case by pushing left, then building the network so one hidden unit tracks velocity and the output logits follow its sign. The plan is to set W3 so right wins for positive velocity and to suppress the "none" action.

I'm weighing whether to zero out the other W3 rows entirely, which would mean around 72 edits, or to keep them and just scale row 0 up to [-100, 0, 100] so it dominates. With that scaling, the network would still choose right for tiny positive velocities near zero, so the tie-break toward left only holds at exactly v=0.

I'm deciding to zero out every W3 row and instead route the decision through a single hidden unit that tracks velocity, since editing all 72 rows is manageable.

I'm considering whether to zero out the remaining W2 entries in column 0 one by one, since leaving them would let other hidden units leak into the velocity unit and break the tie at v=0. Scaling W2[0,0] alone won't work because the leftover contributions would push h2 away from zero at the start, so the clean option is explicit per-entry zeroing.

I'm checking whether the velocity-sign heuristic reliably reaches the goal from every start in that range, and whether pushing left at exactly zero velocity holds up near the valley bottom.

Checking the remaining edge cases now: tiny velocities near the turning points still give a clear sign, so the right-push branch stays reliable. I'm setting the output weights so the bias on the "none" action keeps it from ever winning.

I'm noticing the hidden representation barely responds to velocity, since the inputs are tiny and the weights are small, so the output ends up always choosing right and the car just oscillates. I'm planning to rewire the weights so one hidden unit tracks velocity sign and zero out the other paths so it doesn't interfere.

