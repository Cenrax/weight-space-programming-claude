I'm working out a policy for Acrobot that can still swing up under weaker torque, and I'm weighing an energy-pumping heuristic based on the sign of the first joint's velocity. I'm trying to recall which simple rule usually works, whether it's the sign of that velocity or a related observation term, and I'm not yet sure of the exact form.

I'm weighing whether the energy-pumping idea works here, since torque on the second joint adds energy at a rate set by its velocity sign. I'm not sure whether a plain sign rule on the second joint's velocity actually reaches the goal, or whether it stalls, and with weaker torque and the coarse timestep the timing might matter a lot.

I'm checking whether energy pumping can actually get the tip above the goal line with these lengths and masses, since the required energy looks moderate. I'm also weighing whether pumping the second link's swing might just excite that link without raising the overall swing, though total energy should still climb either way. I'm considering whether a simple sign rule on the second joint's velocity is the known heuristic, though I'm still not sure of the exact form.

I'm checking whether pushing on the second joint in the direction of the first link's motion makes sense, since that torque seems to slow the first link directly through the coupling. The energy argument still points the other way, because the second joint's torque adds energy at a rate set by its own velocity, so I'm weighing which effect wins.

I'm checking the first link's swing sign as a candidate heuristic, and I'm working through the double-pendulum dynamics at low amplitude to see whether the second joint's power input actually drives the overall swing.

I'm reasoning that the sign of the first link's velocity probably tracks the low-frequency swing mode, since both links move in phase there, so pumping on that sign should add energy to the overall swing rather than just exciting the second link.

I'm still weighing whether a sign rule on the first link's velocity can pump energy into the overall swing, or whether it mainly drives the second link, and I'm not sure yet whether the near-top behavior holds up.

I'm now recalling a code snippet that returns action 0 or 2 based on the sign of the second joint's velocity, though I'm not certain that's the right rule. Pumping energy by matching torque to the second joint's velocity sign is greedy-optimal for each step, but I'm not sure that greedy pumping actually gets the tip over the goal line.

I'm considering that energy-pumping on the second joint might excite only the fast relative swing without lifting the tip, since the tip height needs the first link raised and spinning the second link alone won't get there. The coupling might eventually mix the modes, but that could take a long time, and with the coarse timestep, switching the torque sign every step could cause chattering.

I'm testing whether the sign of the first link's velocity works as the pumping rule, since applying torque in that direction should add energy to the low-frequency swing where both links move together. I'm also noting that the reaction torque slows the first link directly, but the energy gain in that shared mode still seems to win out.

Working through the mass matrix now, checking whether the second link's velocity stays in phase with the first's in the low-frequency mode.

I'm computing the linearized stiffness matrix for the Acrobot, with gravity terms from both links, and I'm about to set up the generalized eigenvalue problem to find the two modes.

I'm now computing the eigenvalues of the linearized system from the determinant, getting the two mode frequencies from the stiffness and mass matrices.

I'm working out the linearized mode shapes now: the slower mode has the second link in phase with the first, and the faster mode has them opposite. I'm noticing that the observed velocities often have opposite signs, which suggests the fast mode is being excited.

I'm now checking how the low-frequency mode gets its energy: with the torque set by the sign of the first link's velocity, the power fed into that mode depends on the second joint's component of it, and I'm looking at the modal forcing to see whether the low mode gets the larger share.

I'm checking whether pumping on the sign of the first link's velocity can bring the first link up high enough for the tip to clear the goal. With the low-frequency mode carrying the swing, the second link's angle tracks the first at roughly 2.8 times its size, so a large first-link swing should eventually lift the tip.

I'm checking the tip height at a configuration where the first link is past horizontal and the second link is close to vertical, which needs the tip to rise above the goal line. I'm also estimating the potential energy at that point, roughly 3.25g, or about 31.9 in these units.

I'm estimating the time to reach the goal at the reduced torque, roughly 90 to 110 steps, which is tight but still worth trying. I'm also checking what minimum energy the tip needs, starting with a configuration where the first link is pushed past horizontal.

I'm now working out the minimum energy needed to reach the goal, starting from the requirement that the first link go past vertical, since the tip can't clear the target otherwise.

I'm working out the minimum potential energy needed to reach the goal, which comes to about 2.5g, or roughly 25 J, when the first link sits at horizontal and the second link points straight up. Since a typical good policy takes 12 to 14 seconds, I'm estimating that the reduced torque would need around 18 seconds.

Next I'm weighing whether the sign of the second joint's velocity works as a greedy pump, since it maximizes instantaneous power, though it might feed the high mode instead of lifting the tip.

I'm checking whether pumping on the sign of the second joint's velocity grows the faster mode or the slower one, since the dominant mode in that signal should take most of the energy.

I'm checking the normalized mode shapes, which show the high mode carrying the larger coupling term (about 1.2 against 0.57 for the low mode), so the sign-of-velocity torque could end up feeding the fast mode more than I expected.

I'm checking the high mode next: link 1 and link 2 swing in opposite directions there, so the tip only reaches about 0.59, short of the goal. Pumping on the sign of the second joint's velocity mostly feeds that mode, so I'm now turning to the sign of the first link's velocity to see whether it favors the low mode instead.

I'm seeing that the high mode is also dominant in the first link's velocity once I normalize the mode shapes, so sign(dθ1) would drain energy from it while still pumping the low mode, which is the one that swings the tip far.

I'm isolating the low-frequency mode by projecting the velocities onto its mass-weighted shape, which gives a combination of roughly dθ1 + 0.56·dθ2. Checking against the high mode's shape shows that combination cancels it exactly, so a torque taken from the sign of that combination should pump only the swing-up mode.

I'm settling on the low-frequency pump, which uses the combination dθ1 + 0.56·dθ2, but I'm unsure whether that holds up once the swing gets large, so I'm considering a blend like sign(dθ1 + 0.3·dθ2) as a safer compromise.

I'm weighing a sign-of-velocity rule based on the first link's velocity, with the expectation that it will mostly pump the low-frequency mode and leave the fast mode alone. I'm still undecided on the exact blend to use once the swing gets large.

I'm leaning toward sign(dθ1) as the pump, since it damps the high mode and pumps the low one, so the high mode should die out and leave the swing-up mode to take over.

I'm settling on a simpler pump: torque taken from the sign of the first link's velocity alone, since it matches what I vaguely recall and avoids adding the second-joint term at large amplitudes where I'm unsure how it behaves. I'll also keep in mind that the action is chosen at the start of each step and held, which adds a small phase lag that should be fine for the low-frequency swing.

I'm second-guessing a recollection of a simple heuristic, a sign-of-velocity rule on the first joint, and I can't pin down the exact code. I'll set that aside and check the physics instead: if the torque follows the sign of the first link's velocity, does it pump the low-frequency mode and drain the high one?

I'm checking the modal decomposition next: the low mode's power comes out positive when the high mode is absent, and the high mode's power comes out negative, so the sign-of-velocity torque should damp it. Near the bottom everything is still tiny, so the bang-bang switching should work fine there.

Writing the network weights now...

Next I'm setting the first hidden unit's input weights so it responds only to the first link's velocity, and zeroing the other inputs to that unit.

I'm settling on the simpler pump, torque from the sign of the first link's velocity alone, and I'm checking the network weights, including how the output layer favors the torque action over the zero-torque one.

Still setting the network weights...

Still setting the network weights, zeroing the remaining input weights so only the first hidden path responds to the first link's velocity.

