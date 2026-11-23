I'm working out a heuristic policy for Acrobot that can handle the weaker 0.7 torque, since the current network keeps picking action 2 because of its bias and hidden pattern. The usual move here is to pump energy using the sign of the first joint's velocity.

I'm weighing whether to pump energy using the sign of the second joint's velocity or the first, since the first-joint rule is a commonly cited heuristic I can't fully confirm. Pumping through the second joint adds energy, but it might just spin that link without lifting the first. I'm considering a more structured swing-up approach, like a PD controller on the second joint toward a target angle based on the first joint's velocity.

I'm now looking at the swing-up idea of leaning the second link toward the first link's velocity, with a bang-bang rule like tau = sign(k*arctan(dt1) - theta2 - kd*dt2). I'm also recalling that a simple sign(dtheta1) policy might work for Acrobot, though I'm not sure, and it seems harder with torque 0.7.

I'm checking the energy rate: torque on joint 2 changes the total energy at tau times dtheta2, so pumping would mean matching the torque sign to dtheta2 at 0.7 strength. But that alone might just spin the second link without raising the tip, and the termination needs the tip above the line, so I'm wondering whether a full spin of the second link could still get it there.

Checking the tip-height expression again: with link 1 hanging straight down, the tip sits at or below zero, so I still need to raise link 1. I'm also weighing whether the energy needed for the goal state can be reached at 0.7 torque.

I'm checking a memory of a heuristic, the one keyed to the sign of the second joint's velocity, against the actual physics. I'm going to set out the Acrobot parameters and linearize the dynamics near the bottom, where the inertia terms come out to roughly 4.5 for the first and 1.75 for the second.

I'm expanding the linearized dynamics now: the first-joint term works out to 19.6 times the first angle plus 4.9 times the second, and the second-joint term to 4.9 times each, with the coupling ratio near 0.39.

I'm expanding the linearized equations further, combining the torque terms with the angle terms to get the second-joint and first-joint accelerations near the bottom.

I'm solving for the eigenvalues of the linearized system, using the trace and determinant of A to get a quadratic in λ.

I'm finding the two eigenvalues of the linearized system, about -3.55 and -7.93, which give a slow mode where the second link swings further in the same direction as the first, and a fast mode where the two links move against each other. I'm starting to think about energy pumping, where the torque's work on the system is tau times the second joint's velocity.

I'm checking whether pumping energy with a bang-bang torque on the sign of the second joint's velocity would work, since the total energy rises by the torque times the joint's change in angle. The goal needs a specific minimum potential energy, so I'm next working out what that minimum is.

I'm now checking the case of two separate configurations: link 1 horizontal with link 2 straight up, and link 1 at a steeper angle with link 2 adjusted to reach the height threshold. I'm working out which one gives the lower potential energy, since that's the cheapest state that still satisfies the goal.

I'm working out the minimum potential energy for the goal, which is 4.9 with link 1 horizontal and link 2 straight up, so the energy to add is about 24.5. At torque 0.7 that means the second joint has to swing through roughly 35 radians in total, about 1.75 rad/s on average over 100 steps. That seems plausible if the amplitude keeps growing, and I'm comparing it against the torque-1 case, which needs about 24.5 radians, while DQN agents reach roughly -80 to -60 there.

Sign-of-dt2 feedback pumps energy as fast as possible at each instant, though it could just spin the second link without raising the tip. With enough energy the system should eventually reach the goal height, so I'm watching whether the bang-bang pumping stays in sync with the swing.

I'm considering whether a bang-bang rule on the sign of the first joint's velocity would pump energy, since in the slow mode the second joint's motion tracks the first, so the torque sign would match the energy gain.

Looking at whether the sign of the first joint's velocity makes a better pumping rule than the second's: in the slow mode the two joint velocities share a sign, so either works there, but in the fast mode they oppose, so the first-joint sign would damp that mode instead of feeding it.

I'm weighing a sign rule on the second joint's velocity against one on the first, and I'm recalling a common heuristic that people report gets around -90 to -100 at full torque.

Estimating the energy growth under the sign(dt1) rule in the slow mode, with the second joint's amplitude about 2.79 times the first's. I'm working out the energy of that mode from the quadratic approximation of the potential.

I'm reworking the energy gain per cycle for the slow mode: the potential rise comes to about 42.5 times the squared amplitude, while the pumped energy per cycle is about 7.8 times the amplitude, so the amplitude grows by roughly 0.09 rad per cycle of about 16.7 steps.

Checking the slow mode's energy cost again: the amplitude would need roughly 8 cycles, which is too slow, so I'm turning to the fast mode, where link 2 moves against link 1.

Now I'm working out how fast the fast mode would pump energy: its amplitude grows by about 0.5 rad per cycle, so I'm estimating how many steps it takes for the energy to reach the goal threshold.

Now I'm weighing whether the fast mode, where the links move against each other, can actually reach the goal, since it pumps energy roughly three times faster than the slow mode.

I'm comparing the fast and slow modes on the Acrobot, since the fast mode, where the links move against each other, pumps energy far quicker. I'm wondering whether a sign rule on the first joint's velocity could even damp the slow mode while feeding the fast one, and I'm weighing that against the usual sign(dt2) heuristic.

I'm weighing whether a pure sign(dt2) rule is too unstable at high energy, since link 2 could just whirl without lifting the tip. Each full revolution adds a fixed chunk of energy, so the system may become chaotic enough to reach the goal anyway. I'm leaning toward sign(dt2) as the more robust energy-pumping choice.

I'm weighing whether sign(dθ2) or sign(dθ1) is the better pumping rule, and I'm trying to recall which heuristic people actually report works well. Running a full simulation by hand isn't practical, so I'm reasoning about the linearized modes instead, starting from a small initial state and checking how a constant torque would displace the system.

I'm computing the equilibrium shift under a constant torque of 0.7, which gives about 0.19 rad on the second joint. Switching torque back and forth between those two equilibria would add roughly 0.38 rad of amplitude to the second joint on each switch.

I'm splitting the shift vector into its slow and fast mode components, which gives about 0.063 on the second joint for the slow mode and 0.127 for the fast mode, and I'm checking how each switch would add to the mode amplitudes.

I'm checking how many cycles the fast mode needs: the amplitude grows about 0.5 rad per 11-step cycle, so the energy should reach the threshold in roughly six cycles, and nonlinearity shouldn't change that count much.

Weighing the scaled torque bound against the step limit, the pumping rule looks marginal for reaching the goal within 100 steps. Since energy gain is proportional to the torque times |dθ2|, a sign(dθ2) rule is the greedy energy pump, so I'm treating it as the best starting point while watching how close the timing comes.

I'm settling on sign(dt2) as the pumping rule, since it gives the largest instantaneous energy gain and the fast mode dominates the growth. The open question is whether it can stop efficiently once energy is high, since reaching the goal height takes a particular configuration and not just enough energy.

I'm considering whether a sign(dt2) rule, possibly mixed with a bit of dt1, would help couple energy into link 1, since getting the tip high depends on how much of the energy ends up in the first link.

I'm comparing whether sign(dt1) or sign(dt2) is the better pumping rule, since the fast mode gives a larger first-link swing for the same energy. Pumping the fast mode alone would mean damping the slow one, but at larger amplitudes it's unclear which choice wins.

I'm checking whether a rule like sign(dt2 - k·dt1) still pumps the fast mode while not feeding the slow one too much, and I'm turning to the tip height at large swings, where the first link's angle and the sum of the two angles together set how high the tip gets.

I'm noting that the fast mode folds link 2 back behind link 1, so the tip stays low, and reaching the goal would need link 2 to swing up past the vertical. At large amplitude that motion probably turns chaotic, but I still lean toward sign(dt2) as the pumping rule while I recall what people usually report for this heuristic.

I'm recalling that Spong's energy-based swing-up for the acrobot uses a torque proportional to the second joint's velocity whenever the energy is below the target, so sign(dθ2) matches that known approach.

I'm recalling that Spong's energy-based approach adds a PD term on the second joint to keep link 2 from whirling, and I'm wondering whether a small damping term on that joint would help, though in this environment reaching the height may not need balance.

I'm considering whether pumping with the sign of the first joint's velocity could work in this case, though I'm still checking how the torque on the second joint does work through its own velocity.

I'm still leaning toward sign(dt2) as the pumping rule, though the open question is whether the chaotic motion at high energy will reach a tip-high configuration quickly, which seems plausible since termination only needs a touch. I'm also starting to wonder whether blending in a little dt1 could help, and I'm weighing that before deciding.

I'm checking the tip height for a fast-mode swing: with link 2 folding opposite link 1, the tip only reaches about 0.58 at a 120° first link, so it stays below the goal. The shapes change at larger amplitude, so I'm still settling on sign(dt2) as the pumping rule.

I'm deciding to keep the pumping rule pure, using just the sign of the second joint's velocity, and I'm not mixing in a first-joint term. I'm also noting that the velocity clip near 9π is unlikely to matter within 100 steps. Next I'll set up the network with one hidden unit that responds to the sign of dθ2.

I'm setting the first hidden unit to respond to the sign of the second joint's velocity, and zeroing its weights so the other units don't interfere. The rest of the network would get the same treatment, but zeroing all the remaining output rows looks tedious, so I'm considering making the weight on this unit large enough to dominate instead.

I'm checking that the large weights on the first hidden unit still dominate the noise from the other units, since for a tiny second-joint velocity the signal gets small. Zeroing the other weights would be cleaner, but the margin looks sufficient for now.

Still writing the network weights...

Still writing the network weights...

Still writing the network weights...

Still writing the network weights...

Still writing the network weights...

