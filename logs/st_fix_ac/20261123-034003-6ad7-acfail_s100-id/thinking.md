I'm working on a policy for Acrobot that should solve the task in about 100 steps. One idea I'm recalling is a simple energy-pumping rule that pushes in the direction of the first joint's angular velocity, and I'm trying to pin down the exact action mapping.

I'm weighing a torque rule based on the second joint's angular velocity, since the torque only does work on that joint and so pushing with its sign should raise the system's energy fastest. The worry is that this could just make the second link spin without swinging the first one high enough, though the energy gain still matters for reaching the target height.

I'm checking the dynamics of the second joint: a torque on it reacts back onto the first link with the opposite sign, so pushing with the sign of the first joint's velocity would initially work against that link's motion even though it still adds energy.

I'm checking whether a torque rule that follows the first joint's sign would actually pump energy, since power here is torque times the second joint's velocity, and the two velocities seem to be pulling in opposite directions in the trace.

I'm checking whether a constant torque would make sense here, since the reaction on the first link might cancel the energy gain. I'm also considering a policy that switches the torque on the sign of the first joint's velocity, though the power it delivers depends on how the two joints move relative to each other.

I'm considering a pure energy-pumping torque, τ = sign(dθ2), since power into the system is τ·dθ2 and this would raise energy fastest. The open question is whether that total energy ends up distributed so the tip actually reaches the height needed, which means comparing the potential energy at the target against what I have.

I'm comparing the potential energy of the hanging pose with the lowest-energy configuration that still reaches tip height 1, which is link 1 horizontal with link 2 pointing up, giving about 4.9.

I'm estimating the energy needed, about 24.5 J above the hanging pose, and checking how fast the pumping torque would add it. At around 3 W per step that suggests roughly 40 steps is achievable, though the energy may end up distributed badly once the motion gets large.

I'm working through whether a linearized analysis of the two modes near the bottom would show that sign(dθ2) pumps energy into the mode link 1 needs, or whether a bang-bang rule on dθ1 would be the better bet.

I'm checking whether spinning link 2 is a cheap way to use up the energy, since the top of its swing sits at a fairly low potential. That would mean the added energy could go into fast rotation of the second link rather than lifting the tip, so I'm wondering if the pumping alone would be enough to swing it up.

I'm weighing whether pumping energy into link 1 directly would work better than relying on chaotic transfer from link 2, since a policy keyed to the first joint's velocity might grow its swing more reliably within 100 steps.

I'm working out the linearized mass matrix at the bottom of the swing, where the first link's diagonal term comes to about 4 and the second's to about 1.75.

I'm writing out the linearized mass and stiffness matrices and setting up the generalized eigenvalue equation det(K − ω²M) = 0 to find the two small-oscillation frequencies near the bottom.

Working out the mode shapes now: I'm plugging the eigenvalues back into the first mode's equations to get the ratio between the two joint amplitudes.

Working through the two-mode eigenanalysis now: the low mode has the second link swinging much further than the first, while the high mode has them moving in opposite directions. Since the trace shows the joint velocities often opposing each other, the high mode looks dominant. I'm now checking how a torque on the second joint feeds energy into each mode, which depends on the modal coefficients.

I'm testing whether a torque rule keyed to the first joint's velocity would pump energy into the low mode, since in that mode the second joint's velocity has the same sign as the first's and the power term would stay positive.

I'm noting that the high mode, where the joints move against each other, gets damped by a torque keyed to the first joint's velocity, while the low mode gets pumped. In the low mode link 2 swings even further than link 1, so pumping it should lift the tip. I'm leaning toward the sign of the first joint's velocity as the known heuristic over the sign of the second.

I'm weighing a mixed rule, sign(dθ1 + k·dθ2), since the pure dθ2 rule pumps both modes while dθ1 favors the low mode. Both options keep the high mode damped near the bottom, but whether the swing keeps growing once the amplitude gets large is something I'm not sure about yet.

I'm checking whether pumping on the sign of the first joint's velocity holds up at larger swings, since the tip height depends on how far link 1 rises while link 2 points up. A first-link swing of about 90 degrees with link 2 upright would just reach the target height, so the rule seems plausible.

I'm checking the sign convention: a positive torque should raise the second joint's acceleration, and the denominator works out to about 0.57, so that holds. I'm also confirming that the energy rate equals torque times the second joint's velocity, and that the textbook version with the Coriolis term is the correct dynamics to use.

Checking the energy estimate for the sign(dθ1) rule: in the low mode the second joint moves with the same sign as the first, so the power term stays positive, and I'm working out the modal mass to see how fast that mode's amplitude grows.

I'm checking how much amplitude the low-mode pumping adds per step, working from the modal energy to see what swing size I'd reach in roughly 65 steps.

I'm checking whether the energy estimate holds: at about 100 steps it's borderline, since pumping proportional to amplitude only gets the energy there with luck. The maximum power comes from making the second joint's velocity large, so I'm wondering whether pumping the high mode could add energy faster.

Now I'm checking the high mode's energy pumping: its modal mass and stiffness give a faster amplitude growth, about 0.18 rad/s, so the energy would reach the needed level in roughly 46 steps if the linear estimate held.

I'm comparing the energy pumping rates: the high mode gets energy in much faster than the low mode, and the sign of the second joint's velocity pumps the most power at each instant, so that greedy rule looks fastest.

I'm checking whether pumping energy as fast as possible holds up, since the high mode gains energy quickly. Even if the energy rises, I'm not sure link 1 will swing high enough to reach the target, but the Coriolis coupling at high speed could drive it.

I'm considering sign(dθ2) with a dθ1 component mixed in, and how the system behaves nonlinearly with that rule. Once the second joint's swing passes about π, it starts spinning relative to the first link, so the torque stays constant and the spin keeps speeding up toward the velocity limit, building a very large kinetic energy. That spinning link would then push on the first link through the rotating centrifugal force, which is worth checking for whether it lifts the tip.

I'm thinking about the spinning second link at that speed: with a step of 0.2 s the integration would become unreliable, and the tip height only gets checked at step boundaries, so I'd need to see whether link 1 still reaches the target height.

I'm trying to recall a known heuristic for Acrobot, a policy that sets the action from the sign of the first joint's angular velocity. I'm not certain of the exact form, so I'll weigh a couple of candidate mappings against the energy reasoning I've already done.

I'm reasoning about what the sign(θ̇1) rule would do in the nonlinear swing regime, and I'm thinking about a gymnast's pumping motion as a comparison, where the body pumps at twice the swing frequency rather than following the sign of the first link's velocity.

I'm weighing the low-mode pumping estimate against sign(dθ2), which pumps energy about 4.4 times faster but may not leave the energy in a configuration that lifts the tip.

I'm checking whether pumping the high mode makes link 1 swing far enough, and whether a relative spin of link 2 changes the dynamics. Once the second joint's amplitude passes about π/2 the behavior shifts, so I'm considering whether link 2 could flip over and spin, though energy alone at this level doesn't clearly do it.

I'm leaning toward a policy that picks the torque sign from a combination of the joint velocities, since a pure sign(dθ2) rule might not keep the swing well behaved. I recall a common simple heuristic for this task that keys on the sign of the first joint's velocity, though I'm not sure of its exact form.

I'm going to try a rough step-by-step simulation of the sign(dθ1) rule in my head, though it's a lot of arithmetic. I'm also weighing a linear analysis of a feedback rule that mixes both joint velocities, sign(dθ1 + k·dθ2), to see whether it would be more effective.

Now I'm checking whether the switching signal sign(dθ1 + k·dθ2) favors the low mode or the high mode, with mode 2 being damped and mode 1 being pumped, so mode 1 should end up dominating.

Working out the energy needed: if the mode-1 swing is to reach the target height in about 60 steps, I need the average power to come out to roughly 24.5 J over 12 s.

I'm weighing sign(dθ2) against mixing in the high mode, since the high mode gains energy faster but whipping link 2 might not leave link 1 swinging high enough. I'm also recalling that Acrobot heuristics often key on the sign of a joint velocity, though I'm not sure of the exact form.

I'm considering a heuristic where torque follows sign(dθ2), and imagining that once link 2 starts spinning, a constant torque keeps adding energy very quickly, so link 1 should eventually swing high enough.

Now I'm working out whether the angular momentum about the pivot stays near zero while link 2 spins, which would mean link 1 counter-rotates in proportion to link 2's speed.

I'm working out the counter-rotation: link 1 turns at roughly -0.36 times link 2's speed, so at a spin of about 10 rad/s, link 1 would go fully around and pass through the top.

I'm working out that if link 2 spins with angular momentum near zero, the KE comes to about 0.5·0.569·ω₂², so a large energy means a large spin speed, and link 1 counter-rotates in step with it.

I'm reasoning that sign(dθ2) is a plausible greedy energy-pumping policy, since once link 2 spins fast enough, link 1 counter-rotates and can eventually clear the gravitational barrier. I'm guessing it would take somewhere around 60 to 120 steps, though that's uncertain, and I'm still weighing it against a sign(dθ1) alternative.

I'm settling on sign(dθ2) as the energy-pumping baseline, since that matches the standard Acrobot energy-shaping view where the torque does work through the second joint's velocity. My rough estimate of the energy level is still being worked out.

I'm settling on τ = sign(dθ2) as the pumping rule, with a dead zone near zero not seeming necessary since dθ2 starts small but nonzero. The high mode should pump steadily, and once link 2 starts spinning, link 1 should eventually counter-rotate and clear the top.

I'm checking that the energy keeps rising under sign(dθ2), since that's what would guarantee the tip eventually clears the height, and the velocity clamps are fine. RK4 error at high speeds doesn't change that conclusion, so I'm settling on τ = sign(dθ2) without adding any extra terms.

I'm questioning whether sign(dθ2) really gives the fastest route, since I vaguely recall it scoring around -80 to -100, and I'm wondering if a smarter timed policy could beat it. I'll keep it simple and skip that, and next I'm going to try a rough mental simulation of the first few steps under sign(dθ2) to see how the energy grows.

Now I'm writing out the linear model of the acrobot near the bottom, with the mass-inverse matrix and the stiffness matrix to find the static shift under a constant torque.

Now I'm checking the linear offset of the high mode under the bang-bang torque, estimating how far each switch shifts the equilibrium so I can see how the amplitude grows.

Now I'm checking how the mode-2 oscillation builds, roughly 0.36 rad per half-cycle in θ2, and estimating that the θ2 amplitude reaches about 1.45 rad within some 22 steps. Mode 1 gets pumped too, but more slowly, and it ends up following the sign of mode 2.

Considering whether a sign(dθ2) rule keeps working once the high mode takes over and link 2 starts spinning, I'm recalling that a well-known Acrobot heuristic keys on the sign of that same joint velocity. The energy argument seems to support it, so I'm leaning toward going with sign(dθ2).

Still working out the network design for the energy-pumping torque rule...

Now I'm setting up the network so that one hidden unit carries the sign of the second joint's velocity, wiring it through the rest of the layers to the action logits.

Now I'm zeroing out column 0 of the second weight matrix, one entry at a time, so that only the sign unit feeds the output.

Still zeroing out the remaining weights in the network...

Now I'm setting the sign unit's gain so the switch is sharp: a large factor on the joint velocity, then a second scaling so its output saturates near ±1, which flips the action logits to push in the direction of motion.

Now I'm working out the output layer: the action-2 column runs negative against the other two and carries the largest bias, so the network will almost always pick torque +1 and that constant push just shifts the equilibrium.

Now I'm checking the offset that the constant action-2 output leaves in the second joint, and the effect of the net output on the energy.

Now I'm setting the remaining weights: the first-layer column feeding the sign unit gets a large gain, the second layer keeps only its main entry, and the output layer favors the torque +1 logit over the -1 one.

