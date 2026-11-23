I'm working out a simple policy for Acrobot that can solve the task in about 100 steps, and I'm considering a heuristic that pushes in the direction of the first link's angular velocity. I'm trying to recall a known one for Acrobot-v1 that chooses the torque based on the sign of that velocity, and I'm thinking it reaches a fairly good result.

I'm weighing a few simple Acrobot heuristics, including one that switches torque based on the sign of joint 1's velocity, which some people report gets around -100 reward. I'm also considering energy pumping by applying torque in the direction of joint 2's velocity, though I'm not sure it will reliably reach the goal height without chattering.

I'm weighing whether the torque on the second joint should follow the sign of the first link's velocity, since applying torque there pushes the first link the opposite way through reaction. I'm also checking the coupled dynamics for the discretized step, because the relationship between the two joints under gravity is less straightforward than the simple sign rule suggests.

I'm working through the inertia terms with unit masses and lengths: the effective denominator for joint 2 comes out to about 0.569, so a torque on joint 2 makes joint 1 accelerate in the opposite direction. Next I'm looking at whether pushing torque in the direction of joint 2's velocity actually adds energy to the swing.

I'm weighing the sign of the second joint's velocity against the first, and I'm noting that the two often have opposite signs, so a policy keyed to joint 1 alone may add energy less effectively than I'd like. I'm also recalling a possible variant that switches torque on the sign of joint 2's velocity, though I'm not confident about which direction is correct.

I'm weighing the sign of the first joint's velocity as a simple switching rule, and also the energy-based option of torquing joint 2 in the direction of its own velocity, since that always adds energy. I'm wondering whether the discretized step makes that rule chatter, and I'm still unsure which sign convention the remembered heuristic actually uses.

I'm considering whether tau = sign(dθ2) works as energy pumping, since that torque always adds energy and the second link might eventually swing high enough to reach the goal height. I'm also starting to work out the potential energy at the bottom, to see what threshold the tip height has to clear.

I'm checking the potential energy at the target height: with the tip at height 1, the energy works out to about 4.9 when link 1 is horizontal and link 2 points straight up, and I'm trying to find the minimum over all configurations that reach that height.

I'm checking the energy bookkeeping: getting to tip height 1 needs about 24.5 above the resting energy, and since pumping on joint 2 adds energy at a rate of |dθ2|, that looks reachable in roughly 30 steps. The open question is whether link 2 could spin continuously while link 1 barely moves.

I'm checking whether pumping energy through link 2 can actually lift the tip high enough, since link 2 could spin while link 1 stays low and the tip would never reach the goal. I'm also weighing whether the sign(dθ1) rule might work better, since it couples the action to the first link's motion as the reaction torque suggests.

I'm looking at the two normal modes of the linearized pendulum near the bottom, where the links swing together or against each other, and wondering which one the joint torque would excite.

I'm comparing whether the low-frequency mode, where both links swing together, is the one sign(dθ1) would pump, since there dθ1 and dθ2 share a sign. I'm leaning toward sign(dθ1) as the classical choice, though the high mode with opposite-signed links complicates that picture.

I'm recalling a few candidate Acrobot heuristics, one keyed to the sign of the first joint's velocity and another to a combination of both joint velocities, though I'm not sure of the exact form. I'm going to try out a combined rule and check it against a quick simulation.

I'm setting up the linearized equations of motion near the bottom, with the mass and stiffness matrices and the torque acting on the second joint.

I'm solving for the eigenvalues of the linearized system, which come out to about 3.5 and 7.9, giving natural frequencies near 1.88 and 2.82 rad/s, and I'm working through the mode shapes from there.

I'm working out the low-frequency mode, where link 2 bends to about 2.8 times link 1's angle with the same sign, so both joint velocities rise and fall together. The high mode has link 2 moving opposite to link 1 at about -1.79 times, so the two sign rules only diverge there.

I'm comparing which joint's sign rule selectively pumps the low mode while damping the high one, since sign(dθ1) would make power negative where links move against each other. I'm wondering whether the low mode, where link 2's absolute angle swings with link 1, is what actually raises the tip toward the goal.

I'm leaning toward sign(dθ1) as the policy, since it pumps the low mode and damps the high one, though I want to check how the nonlinear swing behaves and whether a mix of the two signs does better.

I'm weighing whether a sign rule on the combined velocities, like sign(dθ1 + k·dθ2), would do better, since in the low mode both velocities share a sign and the extra term mainly boosts pumping of the high mode. I'm also tracing the nonlinear phase: as link 1 rises toward its peak with dθ1 positive, the +1 torque drives link 2 further in the same direction, which is what I need to check against the goal height.

I'm thinking the sign rule on dθ1 should be fine, and I'm checking whether the first few steps are okay too, since the torque reaction pushes the first link's velocity in the opposite direction at the start.

I'm checking the fast effect of the torque: applying +1 pushes the first link's acceleration negative, so the sign rule on dθ1 might chatter. Even so, the energy view says the power is tau times dθ2, so I'm turning to the modal coordinates to see how the input projects onto each mode.

I'm breaking the acceleration into the two modes: most of the torque goes into the high mode, with only a small push into the low one. I'm checking how the first link's velocity splits between those two modes, since that decides whether sign(dθ1) actually pumps the low mode.

I'm checking how the high-mode chatter interacts with the low-mode pumping, since sign(dθ1) mostly tracks the high mode's velocity at first and only starts pumping the low mode once its own velocity grows large enough to dominate.

I'm now checking the sign(dθ2) rule, which works out to 2.8 times the first mode's velocity minus 1.79 times the second's, so it pumps both modes rather than separating them.

I'm now checking the sign(dθ2) rule against the high mode, where the torque pushes link 2 against its own velocity, so the pumping there adds energy quickly and the amplitude starts to grow fast.

I'm estimating how long it would take the energy to build up under the second-joint sign rule, roughly 46 steps to reach the target energy, and I'm wondering whether trained agents usually solve it in 60 to 80 steps. I recall a heuristic from some blog posts that applies torque in the direction of the second joint's angular velocity, though I'm not sure of its exact form.

I'm weighing the energy-pumping argument: since the energy derivative is exactly τ·dθ2, a sign(dθ2) rule is the principled choice, and I might blend in dθ1. My worry is that pumping the high mode makes link 2 flail against link 1, so I'm checking whether the tip actually gets high once total energy exceeds the target.

I'm worried that a spinning link 2 would leave link 1 low and keep the tip from reaching the goal, since a pure torque-on-dθ2 rule with link 2 rotating continuously might not raise link 1 at all. I'm considering whether the coupling terms average out during a full spin, which would make this risky.

I'm still weighing whether a mixed sign rule on both velocities could pump energy while keeping the tip from spinning link 2 uselessly. I'm also noting that the trace of a constant torque doesn't repeat on a clean period, so it doesn't give me a clear answer either.

I'm running a rough mental check of the sign(dθ2) rule in the nonlinear regime, picturing link 1 swinging to about 90° while link 2 whips around. I suspect energy pumping like this usually gets the tip to the goal in roughly 70 to 100 steps, though I'm not certain of that number.

I'm weighing a mixed sign rule like sign(dθ1 + c·dθ2), since sign(dθ1) builds the low mode too slowly while sign(dθ2) pumps the high mode quickly. I'm also thinking about whether the trained policy's bang-bang behavior on dθ1 or a combination of the two is what makes this work.

I'm noticing the trained network's output weights look nearly one-dimensional, with action 2 versus the others roughly a fixed ratio, so the policy is close to collapsed. I'm now picturing the swing-up: link 1 rocking back and forth with growing amplitude while link 2 folds and whips around, with the torque alternating to feed that motion.

I'm considering a mixed rule like sign(dθ1 + 0.3·dθ2), since pure sign(dθ1) seems to grow the low mode slowly. I'm then checking where the tip lands for a given link-1 angle: with link 2 bending much further than link 1 in the low mode, a half-radian swing of link 1 still leaves the tip around y ≈ -0.55.

I'm checking whether the low mode is the one that actually gets the tip up, since link 2 bends back upward there while the high mode keeps both links near the bottom. That makes sign(dθ1) look like the right pump, even though its growth in the low mode seems slow.

Now I'm working out the energy of the low mode: its kinetic term comes out to about 12 times the squared velocity amplitude, so reaching the target energy needs an amplitude near 1.4. The average energy gain per second under the sign rule scales with that amplitude, so I'm checking how fast the low mode can build up.

I'm working out the energy rate for the low mode, which comes to about 97 steps to build up enough amplitude, so pumping only that mode looks too slow. I'm now checking the high mode under sign(dθ2), where its kinetic coefficient comes out to roughly half of the expression I'm still computing, which suggests energy enters it faster.

I'm comparing the energy cost of the two modes: the high mode takes up energy about twice as fast per unit amplitude, so pumping on dθ2 builds energy quicker, though it may not lift the tip as well. I'm checking that against the typical episode length, where a good policy finishes in roughly 60 to 80 steps, and sign(dθ1)'s slower low-mode build-up still has to be weighed against that.

I'm checking whether a phase-shifted rule might do better on the low mode, since in the linear regime it pumps only about 0.074 per second in amplitude, which would take roughly 97 steps. Nonlinear effects might speed that up, so I'm weighing that against the idea that sign(dθ2) is the best energy-rate choice in either mode.

I'm checking how the effective inertia and torque influence shift as link 2 bends further, and at θ2 = π/2 the torque's effect on the two links is noticeably different from the linear regime. I'm also considering gravity, which might let the torque hold link 2 bent while the swing builds.

I'm leaning toward a rule I've seen reported for Acrobot, though I can't pin down a source for it. I'm also considering a simple sign-based heuristic, and since a full step-by-step simulation is too long to run here, I'll settle on the option that's most commonly reported.

I'm considering a mixed rule, sign(dθ1 + dθ2), which in the low mode weights the pumping more toward link 1 while still exciting the high mode a little.

I'm weighing sign(dθ1) against sign(dθ2): the first damps the high mode but pumps the low mode only at about 0.074 per second, which is the rate limit for any policy in that mode.

I'm comparing the energy rate on the low mode against the high mode, noting that dθ2 is about 2.8 times dθ1 there, so the power fed in grows with the swing amplitude. I'm also wondering whether the nonlinear coupling makes the torque's pumping on the low mode stronger as the amplitude rises.

Now I'm checking the energy growth for the sign(dθ2) rule: the high mode absorbs energy faster per unit amplitude, so the total energy should grow roughly quadratically in time, with the rough estimate landing near 0.29t².

I'm weighing whether the sign(dθ2) rule is too aggressive, since once link 2 rotates past the top relative to link 1 it would keep spinning and accelerating, and the motor torque is too weak to lift link 2 over the top against gravity on its own.

I'm checking whether pumping link 2 could carry the swing past the top, since the motor torque keeps speeding link 2 up in its spin, though gravity and the centrifugal coupling into link 1 make that messy. Even if link 2 spins over, the tip only reaches about y ≈ 0 when link 1 sits near the bottom, so that doesn't get link 1 above horizontal.

I'm thinking about whether to pump on the link-1 or link-2 angular velocity, and how a gymnast pumps a swing: bending the hips forward on the upswing in the direction of motion.

I'm considering whether the torque should follow the sign of dθ1 during the upswing and flip during the downswing, the way a gymnast bends forward on the way up and extends on the way back down. In the low mode, θ2 moves with θ1, so extending on the downswing means the torque points the same way as dθ1.

I'm checking the sign(dθ1) rule against what I remember of good DQN episodes in Acrobot-v1, which run around 60 to 100 steps. My linear estimate gives roughly 97 steps to reach the threshold energy, so I'm wondering whether the growing amplitude in the nonlinear regime changes how strongly the torque couples into the low mode.

I'm estimating how fast the tip energy must grow, since reaching the 24.5 threshold within about 60 steps would need the average |dθ2| to be around 2 rad/s, peaking near 6 rad/s.

I'm leaning toward sign(dθ2) as the closest to maximum power, though spinning link 2 is a risk. I also vaguely recall someone using a policy that keys on the sign of obs[5], which is dθ2.

I'm also recalling an energy-pumping style rule, where torque follows the sign of the second link's velocity, and I'm wondering whether a mixed sign of the two velocities would be more balanced, though when they oppose each other the power fed in can turn negative.

I'm looking at whether pure sign(dθ2) pumps the most energy, but worrying that link 2 keeps spinning with no upper bound, so I'm checking whether link 1 gets dragged along as the energy piles up in link 2's rotation.

I'm checking the centrifugal term on link 1 at a spin rate of 20 rad/s, which only shakes it by about 0.125 rad, so that's nowhere near enough to lift the tip. Spinning link 2 just stores energy in its own rotation without reaching success, so I'm wondering whether sign(dθ2) pushes the policy straight into that failure mode.

I'm checking the high-mode picture: as link 2's relative angle nears π, it would go over the top, but the tip height works out to about zero at that point, so it still isn't a success. Then I'm wondering whether the chaotic motion in that regime could still stumble into a successful swing.

I'm checking how the low-mode swing would carry link 2 up over link 1, and I'm now trying a hybrid torque rule, sign(dθ1 + c·dθ2) with a small c, to weigh both modes together.

I'm picking the coefficient so the high-mode term drops out of the switching function, which leaves a sign rule that pumps the low mode at full rate. The high mode still gets some correlated drive at the low-mode frequency, but it stays bounded.

I'm comparing the low-mode pumping estimate of about 97 steps against the 100-step target, which is borderline. I'm also considering that nonlinear effects may shift the frequency and the control effectiveness as the swing grows, but I'm not sure which way that cuts.

Still weighing whether a pure sign(dθ2) rule pumps energy fast enough without sending link 2 spinning past the top, and I'm considering how the high-mode and low-mode contributions combine as the swing grows.

I'm picturing the high mode, where link 2 stays hanging low while link 1 swings up high, so the tip height still comes out near zero. Since link 1 can rise well above horizontal there, link 2 would then need to be flipped up afterward, which is the part I'm still unsure about. Mixing the two modes seems to be where the uncertainty sits.

I'm recalling Spong's swing-up approach, which sets the desired second-joint angle proportional to the arctangent of link 1's velocity, so link 2 bends in the direction link 1 is moving. That's essentially the low-mode pumping idea I've been weighing, and it's known to work in a few swings, though it usually relies on stronger torque than this setup has.

I'm weighing the torque cost of holding link 2 at a set angle against gravity, and concluding that with a limit of 1 it has to be done dynamically. Given that, I'm comparing how sign(dθ2) pumps energy, noting that the high mode quickly takes over the link-2 velocity once it grows.

I'm working out what sign(dθ2) does in the high mode: with a torque of ±1 the amplitude grows at about 0.51 rad/s per second, so the energy of 24.5 means the high-mode amplitude would need to reach roughly 4.7.

Working through the high-mode numbers, the amplitude would need to reach about 1.67 rad, putting link 1 near 95° with link 2 folded almost fully back onto it. That puts the tip in an awkward spot, so I'm checking whether the absolute angle of link 2 lands in a useful position.

I'm checking the tip height at that configuration, which comes out negative, so it's not a success yet. I'm thinking the link-2 flip is what matters, with link 2 passing over link 1 and then spinning under sign(dθ2), and that the tip could clear the top once link 1 is high enough.

I'm checking whether link 1 can get high enough with link 2 spinning, since the tip only clears the top if both line up near the top at once. The low-mode numbers at this energy give a tip height of only about 0.25, so the simple linear estimates don't settle it, and I'll have to compare the two pumping rules another way.

I'm recalling that trained Acrobot agents tend to swing with growing amplitude and whip the lower link up, though I'm not certain how learned policies split their action between the two links. I'm considering a hybrid switching rule, something like sign(dθ1 + 0.3·dθ2), to weigh both modes, but I'm unsure whether I can settle the right weighting without simulating it.

I'm recalling that Sutton and Barto's Acrobot results with tile-coded Sarsa reach roughly 75 to 100 steps per episode, and that the leaderboard averages sit somewhere around 60 to 80. I also have a vague memory of a hand-crafted rule that picks the torque from the sign of one of the observation components, but I can't pin down the exact form.

I'm going back to sign(dθ1) as a candidate, since I vaguely recall it being cited as a trivial policy that scores around -100. Its behavior depends on the high mode: once that mode is significant, the rule damps it and only partially pumps the low mode, so I want to check how quickly the chatter settles.

I'm checking whether a blind rule like dθ1 + 0.56·dθ2 avoids the chatter, so the torque follows the low-mode phase as a square wave, though that may still pull the high mode along at its own off-resonant frequency.

Checking the high-mode response, the forced amplitude in the second link comes out small, so it doesn't disrupt things. Pure low-mode pumping looks too slow to reach the goal within 100 steps on linear estimates, while energy from the high mode builds up much faster, so a mix of both may be needed.

I'm checking the energy scaling: with sign(dθ2) the high-mode rate comes out to about 1.08·√E and the low-mode rate to about 0.51·√E. Solving those gives E growing like 0.29t² for the high mode and 0.065t² for the low mode, which confirms the earlier estimate.

I'm checking how the energy scaling plays out: sign(dθ2) gets the system to the 24.5 J threshold in about 46 steps, and by 70 steps the energy would be well past that. At that level link 2 is likely spinning relative to link 1, so I'm wondering whether link 1 still swings high enough to get the tip above the top.

I'm noting that spinning link 2 would soak up most of the energy, leaving link 1 kicked around unpredictably. I'm considering whether to cut the pumping when link 2's velocity gets large, though designing that switch by hand is tricky.

I'm picturing the gym demo again: the lower link swings hard while the upper one moves less, so the motion looks more like the opposite-sign mode than I'd assumed. Even so, the energy estimate still points the same way, since I need about 24.5 J within roughly 90 steps and low-mode pumping alone is too slow to get there.

I'm estimating that a pure low-mode pump only gives about 21 J by step 90, so I need something closer to high-mode energy pumping early on. I'm considering whether sign(dθ2) alone is enough, or whether capping the energy with a switch to damp it once it passes roughly 25 to 30 J would keep the tip in reachable configurations.

I'm weighing whether to keep pumping with sign(dθ2) once the energy is far above the threshold. Spinning link 2 at high speed would pull most of the energy into its rotation, so link 1 could get kicked around unpredictably, though the chaos might still land the tip above the top fairly often.

I'm checking whether link 1 actually gets above horizontal, since the tip can only reach height 1 if c1 < 0. With link 2 spinning fast, link 1 may just get shaken, so that's a real risk. Before the spin starts, though, the pumping does push link 1 past horizontal at around 24.5 J.

I'm checking whether link 2 can keep rotating past the folded position while link 1 is still above horizontal. If it spins a few more radians, the move could plausibly take about 0.3 seconds, which leaves link 1 near the top of its swing long enough for the tip to clear the line.

I'm settling on sign(dθ2) as the torque rule, since its positive feedback pumps energy into the high mode without chattering, and the sign flips on its own when dθ2 passes through zero. I'm also checking that a static configuration with zero velocity just falls back under gravity, so nothing odd happens there.

I'm considering adding a dθ1 term to the rule to bias the low mode, but the coefficients suggest k must stay below about 1.79 to keep pumping the high mode, so I'm leaning toward plain sign(dθ2) and checking the flip maneuver against the link1 swing.

I'm going back over an early-growth estimate for the sign(dθ2) rule, starting from small velocities and letting the torque build up the high mode over the first few steps. I'm also recalling an energy-pumping controller from the swing-up literature that uses a θ̇2 term, and I'm wondering whether the gym version follows the same idea.

I'm weighing whether to tweak the rule to use dθ1 instead, but the linear estimates say that would take well over 100 steps, so I'm leaning toward sticking with the dθ2-based energy pumping.

I'm checking whether sign(dθ2) could get stuck spinning link 2 early on, before link 1 is high. Spinning link 2 over the top relative to link 1 needs roughly 9.8 J, and at about 10 J total energy the high-mode amplitudes still aren't enough to get there, so the spin can't start yet.

I'm settling on a direct implementation: the action is 2 when dθ2 is positive and 0 otherwise, which I'll build with a single tanh hidden unit and large gain. I'm also going to suppress the no-op action with a strongly negative bias so the network never picks it.

I'm setting up the network so one hidden unit responds to the sign of the second joint's velocity, using a steep tanh on the first layer and a second unit that passes it on. To keep only that path active, I'm zeroing the other weights feeding that second unit.

I'm settling on zeroing the other incoming weights so that the second hidden unit only carries the sign of the second joint's velocity. With that path isolated, the sign is preserved for any nonzero velocity, so I don't need a threshold or hysteresis.

I'm double-checking that the equations put the generalized torque on the second joint's acceleration, so the sign of dθ2 really is the direction the torque pushes.

I'm checking the Acrobot equations of motion to confirm that the torque acts as the generalized force on the second joint, so its power is τ times the second joint's velocity. Solving the two rows of the mass matrix and substituting gives the expression for the second joint's acceleration, which matches that reading.

Setting the network's third layer so that one output carries the sign of the second joint's velocity, with the other outputs kept quiet.

Setting the second hidden layer's weights so that only the first unit's output feeds through, and making the first hidden unit respond sharply to the second joint's velocity. Then I'm checking that the output layer ends up favoring the positive torque.

Writing out the 64 rows of the output layer weights now...

