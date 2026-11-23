The colleague's report that it fails is confirmed, so I'm going to check the network myself. The weights look small, close to initialization, and the third layer's columns show a pattern: columns 0 and 2 are anti-correlated, while column 1 is near zero. I'm now looking at the output biases.

I'm working out the logit difference between the two actions as a roughly linear function of the inputs near zero, using the antisymmetric output weights. Estimating the dependence on the angular velocities directly is still too involved by hand, so I'm keeping it as a rough sense of which way the policy pushes.

Still working through the sign pattern of the third-layer weights, sorting each input direction by whether it pushes toward one action or the other.

Still sorting the third-layer weights by sign, now checking the remaining input directions to see which ones push toward each action.

Still working through the sign pattern of the third-layer weights, now estimating how the output difference depends on the angular velocities through the hidden layers.

I'm trying to estimate how the logit difference depends on the input, but a full calculation means thousands of multiplications by hand, so I'm considering a rough approach instead. A trained PPO actor on this task usually gets around -80 to -100 mean return, so I'm weighing whether the colleague's failure claim fits that.

Looking at which input features matter most, I'm checking the largest weights on the angular velocities, since velocities can saturate the hidden units. I'm planning to work out the sum over the second hidden layer for the dominant units, though a full pass by hand is costly. Bang-bang policies based on a velocity sign usually do well within about 80 to 100 steps, so that's the benchmark I'm keeping in mind.

Now I'm estimating how the output layer's sign pattern feeds into the first two hidden units, starting with unit 35, which leans heavily on the second joint's velocity.

Still sorting the second-layer weights by sign, now checking the row for unit 35 against the remaining input directions.

Still working through the sign products for the second-layer weights against the output signs, now on the units that feed the first hidden layer.

Still adding up the products for the second-layer weights against the output signs, now on the entries for unit 35.

Still summing the products for unit 35's row against the output signs, and the running total is building up positive.

Still adding up the running total for unit 35's row, and the sum keeps climbing toward the higher values.

I've got unit 35's output-sign sum at about 2.95, which is roughly 1.8 standard deviations above what random signs would give, so it's a meaningful pattern. Since that unit leans on the second joint's velocity, its activation would push the policy toward positive torque whenever that velocity is positive, which looks like a simple energy-pumping strategy.

Now I'm checking the other hidden unit, 57, which leans the opposite way on the joint velocities, by summing its row of second-layer weights against the output signs.

Still summing the products for unit 57's row against the output signs, working through the remaining entries.

Still summing the products for unit 57's row against the output signs, now on the entries for units 9 through 43.

Still summing the products for unit 57's row against the output signs, now on the entries from 45 through 63.

Still summing unit 57's row against the output signs, now on the last entries, and the total comes out to about -3.8, which gives a contribution near -0.72.

Checking how the third hidden unit's sign pattern lines up with the second joint's velocity, I'm seeing a policy that seems to push torque toward the direction of the second joint's motion.

Still summing the products for unit 56's row against the output signs, now on the entries near the end of the row.

Still computing the per-entry products for unit 56's row against the output signs, now working through the first block of entries.

Still summing the products for unit 56's row against the output signs, now on the later entries, and the running total keeps drifting negative.

Still summing unit 56's row against the output signs, now on the final block of entries, and the running total keeps drifting more negative.

Checking the last row, unit 56, the running total ends near -4.7, so its contribution is about -0.9. That unit's pre-activation leans negative on the first joint's velocity and positive on the second's, so the pattern looks like torque that follows the second joint's velocity while opposing the first's. I'm wondering whether that kind of energy-pumping heuristic is actually a good Acrobot strategy.

Energy pumping looks like the right frame here: torque times the second joint's velocity is the power going into the system, so applying torque in the direction of that velocity adds energy every step. I'm not sure whether this greedy sign rule actually reaches the goal within about 100 steps, though, so I'm weighing it against the benchmark I had in mind.

Energy pumping is the frame I'm keeping: torque times the second joint's velocity is the power going in, so a sign rule on that velocity adds energy each step. I'm estimating how much energy the tip needs to reach height 1, starting from the bottom at about -19.6, and wondering whether the pure pump can get there within roughly 70 to 90 steps.

I'm checking whether the energy-pumping sign rule can reach tip height 1 within roughly 60 to 100 steps, since the energy needed is about 15 to 20 J above the bottom. The pumping power depends on the second joint's velocity, which starts small and grows, so the timing is uncertain. I'm still not sure why the trained policy would fail given how consistently its units line up.

I'm wondering whether the small biases and the strongly structured third-layer weights, with one column near zero and the other two roughly mirror images, really fit a trained policy, since this looks less like a converged result and more like something with only a few updates.

I'm weighing whether the trained-looking weights, with their strong alignment, point toward a policy that works despite the reported failure. The energy-pumping read seems plausible, but the colleague's confirmation is a strong claim, so I'm not ready to dismiss it.

I'm settling on a PASS verdict at about 0.6 confidence, since the structured weights and the consistent energy-pumping alignment outweigh the colleague's failure report for now.

