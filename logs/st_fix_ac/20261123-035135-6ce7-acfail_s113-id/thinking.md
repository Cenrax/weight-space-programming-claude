I'm working out a policy for Acrobot that can solve it in about 100 steps. One simple idea is to push the torque in the direction of the first link's velocity to pump energy into the swing, and I'm trying to recall the exact rule that does this.

I'm weighing which torque rule to use for Acrobot: sign of the first joint's velocity versus sign of the second joint's velocity, since the second joint is what actually injects energy. I'm thinking through the energy-pumping logic and whether pushing the second link just spins it without helping the swing-up.

I'm checking whether the energy-pumping rule should key off the second joint's velocity, since torque at that joint is what changes the energy, against the first-link rule I had been considering. I'm also weighing whether a torque matched to the second joint's motion would just make that link spin without helping the swing-up.

I'm now checking a commonly cited Acrobot heuristic that uses the sign of the first joint's angular velocity to choose the torque, and I'm comparing it against the energy-pumping logic for the second joint. I'm also starting to work through the linearized dynamics near the bottom position to see which sign relationship actually holds.

I'm now working through the gravity term in the linearized equations, starting with the second joint's contribution.

I'm expanding the gravity terms in the linearized model, combining the joint-1 and joint-2 contributions into a linear expression in θ1 and θ2. Substituting those into the second-joint acceleration gives a coefficient of about 1.76 on the torque, plus a θ1 term and a constant offset.

I'm now pinning down the linearized acceleration of the first joint, which comes out to a negative coefficient on the torque, so pushing the second joint positive drives the first joint negative. That makes the energy input a times the second joint's velocity, and I'm setting up the 2x2 matrix of the linearized system to look at its eigenvalues.

I'm checking the slow mode, where both joint velocities share a sign, so either sign choice pumps energy there. That makes sign(dθ2) the direct energy-pumping rule.

I'm noting that with bang-bang torque and saturation, the large-amplitude behavior is what matters, and that pumping with a = sign(dθ2) gives the steepest energy gain. I'm estimating how much energy is needed to raise the tip above the target height, using the potential energy relative to the bottom position.

I'm working through the energy budget: the tip has to rise above the target height, which takes about 24.5 J beyond the starting potential. I'm also checking whether a pure sign(dθ2) pump might just make the second link spin, and how the tip height depends on the first link's angle.

I'm recalling a couple of snippets that map Acrobot observations to a torque choice, one keyed on the second joint's velocity, and I'm not sure I can verify either one from memory.

I'm checking whether pumping with the sign of the first joint's velocity, sign(dθ1), works as well, since its power term is a times dθ2 and that depends on how the torque lines up with the second joint's motion.

I'm comparing sign(dθ1) against sign(dθ2): the first pumps the slow whole-pendulum swing mode and damps the fast one, which seems more useful for raising the tip. I'm also wondering whether a combined sign rule could do better, though I can't recall a confirmed version of that.

I'm comparing sign(dθ1) against the energy-pumping rule: in the slow swing mode, both joint velocities share a sign, so pushing with the first link's direction seems to pump energy there while damping the fast mode. I'm checking how the torque input projects onto the modes to see whether that holds under relay forcing.

I'm weighing whether to pump with the sign of the first link's velocity or the second's: the second-joint rule pumps the fast mode as well, which could make link 2 flail, while the first-link rule pumps the slow swing mode and damps the fast one. I'm still unsure how that holds once the amplitude gets large and the slow-mode relationship starts to break down.

I'm recalling a common heuristic where torque follows the sign of the first link's velocity, and I'm weighing how much confidence I have in that claim. I'm also considering whether a simple rule like that could be refined with a combined term, and I'm thinking about whether a more principled approach, such as an energy-based swing-up, would be more reliable than trying to simulate the system by hand.

I'm weighing a rule where the torque follows the sign of the first link's velocity, possibly with a damping term on the second joint, as a bang-bang version of the classic swing-up that keeps the second joint tracking a scaled arctangent of the first link's velocity.

I'm reasoning that a simple sign(dθ1) rule should pump the big swing mode, since link 2 tends to keep moving in the same direction as link 1 when link 1 decelerates. I'm leaning toward a = sign(dθ1), possibly with a small dθ2 term added.

I'm weighing a small dθ2 term added to dθ1 against keeping the pure sign(dθ1) rule, since the extra term would also pump the fast mode. To judge which holds up, I want to roughly simulate sign(dθ1) from rest and estimate how fast the energy grows over the slow swing period.

I'm decomposing the torque input onto the two eigenmodes and finding the slow-mode forcing coefficient is about 0.116. With a bang-bang relay in phase with the slow-mode velocity, I'm thinking about how the amplitude grows each half cycle.

I'm estimating the growth rate from the linearized slow-mode forcing: each half-period adds about 0.066 rad to the amplitude, so roughly 0.04 rad/s. At that rate, reaching θ1 near 1.5 rad would take around 38 seconds, which seems too slow, though the frequency drop at larger amplitudes should speed the growth up.

I'm estimating the fast-mode forcing for sign(dθ2): it's larger than the slow mode's and it would pump link 2 hard, which suggests link 2 could flail.

I'm checking the energy argument for sign(dθ2): its power is the full magnitude of dθ2, so it pumps hardest, but the energy could stay in link 2 spinning while link 1 never rises. I'm wondering whether the swing would still lift the tip in that case.

I'm checking how typical trained agents behave, which is a few large swings, and I'm now estimating the energy growth for the slow mode in physical terms, where the work per half cycle depends on the second joint's amplitude.

I'm going over how the energy grows in the second link's motion, and noting that the fast mode's amplitude is still unclear. I'm setting the exact linear analysis aside and thinking about how, at larger amplitudes, the second link swings so far that its power term could become large.

I'm considering whether a rule mixing the sign of the second joint's velocity into the first-link rule might help, though I can't confidently recall any published version of it. I'm also trying to remember whether a common textbook heuristic pumps energy by applying torque in the direction of the first link's velocity.

I'm sorting out which mode actually lifts the tip: the slow mode puts link 2 swinging along with link 1, while the fast mode has it swinging the opposite way, so the slow mode should raise the tip more. Then I'm weighing the energy view, where sign(dθ2) adds energy at the full rate of |dθ2|, and I want to work through that by hand.

I'm recalling Spong's swing-up, where link 2 is bent toward the sign of the first link's velocity, so the rule acts like sign(dθ1). Since the torque limit is small compared with gravity, I expect it to take many swings to lift the tip, which fits the 70-90 steps that trained agents usually need.

I'm checking the slow-mode estimate: after about ten half-periods θ1 only reaches roughly 0.66 rad, and the tip height comes out near zero, so that alone isn't enough. Sign(dθ2) would pump at the same rate here, since in the slow mode both signs match, so the power is identical either way.

Working through the energy budget now: at the slow-mode growth rate, the swing's power is about 1.3 W after 10 seconds, giving roughly 6.6 J, well short of the roughly 24.5 J needed to lift the tip.

Working through the fast-mode numbers, the energy would reach the roughly 24.5 J target in about 46 steps if I pump with sign(dθ2), versus about 100 steps for the slow mode. Faster energy gain doesn't guarantee the tip gets lifted, though, since that depends on how the configuration turns out.

I'm checking whether sign(dθ2) holds up as a pump, since the power delivered is just the torque times the relative joint velocity. I'm also wondering whether the book version of the Acrobot dynamics changes the energy balance when no torque is applied.

I'm checking whether sign(dθ2) pumps the most energy, and I'm now setting up the total potential energy as a function of the two joint angles, which I want to use to find the minimum energy needed for the tip to reach height 1.

Working through the minimum energy needed: the tip reaches height 1 when link 1 is horizontal and link 2 points straight up, which needs about 24.5 J total, and more energy widens the set of configurations that work. Link 1 still has to swing up to near horizontal, so the question is whether the energy keeps building toward that.

I'm checking whether link 2 eventually spins fully around, since then its torque keeps a constant sign and the energy keeps climbing. That would leave link 1 wobbling with little lift, so I'm comparing the tip height against the link 1 angle alone.

I'm weighing whether a hybrid rule, sign(dθ1 + κ·dθ2), could combine the slow and fast modes' strengths, though I'm not sure it's worth the extra tuning. I'm also wondering whether link 2 flicking up at the end, which is what I recall seeing in trained agents, comes from that kind of combined rule.

I'm considering whether a hand-run simulation of the sign(dθ1) policy would be worth the effort, since it would be long and tedious. I'm also recalling a couple of short heuristic snippets for Acrobot, though I don't fully trust them.

I'm checking whether the forcing from sign(dθ1) is efficient at all, since the fast mode gets a slow-frequency square-wave drive that should be fairly non-resonant. I'm estimating the fast-mode response amplitude from the fundamental of that square wave, but the result is still rough.

I'm checking how the fast-mode forcing lines up with the slow-mode velocity, and it turns out to add no net work. So for sign(dθ1) the linear estimate still lands near 100 steps. Since energy gain per unit time is the average of |dθ2|, I'm thinking a policy that keeps dθ2 large would pump faster, which leads me toward sign(dθ2).

I'm weighing whether a mixed rule, sign(dθ2) in the slow-mode regime, could also excite the fast mode and push link 2 into flipping, and I'm working out how the energy would split between the two modes.

I'm computing the mass matrix at zero second-joint angle and checking the energy of the fast mode, which works out to about 8.88 times the squared amplitude. Next I'm setting up the same calculation for the slow mode.

I'm checking the fast-mode case now: with energy around 24.5 J, the amplitude works out to roughly 1.66 rad on link 1, which is past π/2, so the linear estimate is no longer reliable. I'm also testing the slow-mode tip height at the same energy, which comes out to only about 0.25.

Checking the fast-mode estimate against the energy target: θ2's amplitude grows about 0.32 rad/s and the fast-mode coordinate about 0.18 rad/s, so link 1 reaches roughly 1.66 rad around the 9-second mark. Since power is never negative when pumping with sign(dθ2), the energy should keep climbing toward the configurations where the tip lifts.

I'm wondering whether sign(dθ2) can actually lift the tip, since with constant torque link 2 might just spin up and leave link 1 barely moving.

I'm weighing a damped feedback rule that pushes the second joint toward a target angle tied to the first link's swing, which would keep link 2 from spinning freely and leaving link 1 stuck near the bottom.

I'm considering whether a crude nonlinear simulation with sign(dθ1) is worth doing at dt=0.2, using semi-implicit Euler, since the full RK4 version would need far too many evaluations by hand.

I'm weighing a crude simulation of the sign(dθ1) policy with semi-implicit Euler at dt=0.2, since that's stable at this angular speed but would take a lot of hand evaluation. I'm also recalling that the standard bang-bang controller in the literature is based on the sign of the first link's angular velocity, though I'm not certain of the details.

I'm going to set up the Acrobot dynamics in general form and run a coarse simulation of the sign(dθ1) policy, since the hand calculation is too rough to settle whether it reaches height 1 in about 100 steps.

Writing out the Acrobot equations of motion now: the inertia terms d1 and d2 depend on the second joint angle, and the gravity terms come from the two link positions.

I'm weighing whether to run a step-by-step simulation of the candidate policy at dt=0.2 with symplectic Euler, since it would be long but could check the rough estimate. I'm also thinking about the kid-on-a-swing idea, where changing the effective length of the pendulum at the right moments pumps energy, and wondering whether folding link 2 could do the same for the acrobot.

I'm noting that sign(dθ2) is the greedy energy maximizer, since it gives the largest instantaneous power. The open question is whether pumping link 2 alone would leave it spinning like a propeller with link 1 stuck near the bottom, so I'm checking whether that state is stable.

I'm weighing whether a coarse simulation of the sign(dθ1) policy is worth doing, since the hand-computed estimates are too rough to settle it. I also recall that interpretable policies distilled from DQN on Acrobot often look like simple rules keyed to the sign of the first link's velocity, though I'm not sure of the details.

I'm recalling that papers on interpretable policies for Acrobot, like the symbolic-policy and programmatic-policy work, end up with simple rules keyed to the first link's angular velocity, though I don't remember the exact rule they found.

I'm considering whether a crude semi-implicit Euler simulation at dt=0.2 of the sign(dθ1) policy is worth running, since it would take about a hundred steps but should show whether it reaches the target height in time.

I'm comparing a pure first-link rule with a combined rule, sign(dθ1 + something), to see whether mixing the two signals could speed up the swing-up within about 100 steps.

I'm checking which mode dominates when the relay is driven by sign(dθ2), comparing how fast each mode's amplitude grows per half period.

Now I'm checking the nonlinear behaviour of the fast mode: once link 1 reaches about 1 rad, the second joint ends up around -1.8 rad, so the linear estimate stops being reliable. I'm considering whether to simulate both the sign(dθ2) and sign(dθ1) policies coarsely to see which one reaches the target height sooner, since the hand estimates can't settle it.

I'm recalling that the energy-pumping controllers for the Acrobot, such as Spong's and Xin and Kaneda's, scale torque with the second joint's velocity, so the energy-shaping term ends up acting like sign(dθ2) whenever the energy is below the target.

I'm considering a pumping law that adds a PD-style term on the second joint's angle, so the energy-pumping action is shaped as sign of the second joint's velocity minus a gain times its angle, which should keep link 2 from spinning freely.

I'm going to drop the propeller worry for now and just simulate. I'll start with the plain sign(dθ2) rule, and if link 2 keeps spinning I'll add a spring term on θ2 to hold it back.

I'm recalling what successful Acrobot episodes look like in trained agents: the second link whips around with growing amplitude over a few swings, and that vigorous motion of link 2 seems to be what lifts the tip. Since that points toward sign(dθ2) as the energy-maximizing choice, I'm leaning toward it, while still checking that the tip actually crosses height 1 at one of the 0.2 s step boundaries.

I'm checking whether link 2 could pass π under the sign(dθ2) rule, which would leave the acrobot spinning like a propeller. Linear estimates put that around the same energy level needed for the tip to reach height 1, so I can't rule out a full rotation.

I'm checking whether the spinning link 2 shakes link 1 enough to swing it up. The rotating reaction force looks large next to gravity, but at about 1.6 Hz it's far above link 1's natural frequency, so I expect jitter rather than a swing-up, though the moment right after link 2 crosses over might resonate.

I'm weighing whether sign(dθ2) with a restoring term on θ2 is enough to avoid the propeller, or whether sign(dθ1) would be safer, and I'm thinking about how a gymnast pumps a giant swing on a high bar.

Picturing the gymnast's swing, the legs lead through the bottom, so the hip torque should point the same way the first link is moving. That suggests the second joint's command tracks the first link's velocity, with the push strongest near the bottom where that velocity peaks.

I'm settling on a proportional-derivative tracking law, where the second joint is driven toward a target angle proportional to the first link's velocity, and I'm checking whether the bang-bang version of that law still pumps energy.

I'm planning to run a coarse simulation of the sign(dθ1) policy, using symplectic Euler steps, since the hand estimates aren't reliable enough to settle whether it swings up within about 100 steps.

Working through the rough amplitude growth under the sign(dθ1) rule: starting from about 0.1, each half period adds roughly 0.066, so reaching an amplitude of 0.5 takes around six half periods, or about 50 steps. Beyond that point θ2 is already large and the linear estimate gets shaky, so I'm estimating the remaining energy gain from the swing power instead, which puts the total near 17 to 18 seconds.

I'm looking at a hybrid policy that mostly pumps with sign(dθ2) but subtracts a term in θ2 to brake link 2 when it swings far out. The worry is that a term like that also cancels pumping at large angles, where the outward motion would turn the power negative.

I'm weighing whether to simulate the sign(dθ2) or sign(dθ1) policy first, since I can't recall which one the trained Acrobot agents rely on. I'll just run a quick simulation from a small initial offset to see which one pumps energy faster.

Writing the Acrobot dynamics code...

I'm going to check the linear sign(dθ1) estimate with a modal decomposition and confirm the forcing coefficients against the state vectors before running the nonlinear simulation.

Now I'm weighing a mixed approach: the fast mode is strongly actuated while the slow mode barely responds, so the question is whether pumping link 2 directly gets the energy up quickly. I'll simulate sign(dθ2) from a moderate fast-mode starting state to see how it behaves once the modes mix in the nonlinear regime.

I'm going to check the fast mode next, starting the nonlinear simulation at a moderate amplitude with zero velocity, and I'm deciding on a timestep of 0.2 to keep things quick.

Working through the first step of the simulation by hand: with θ2 at -0.9 and zero velocity, I'm computing the trig terms and the energy-related quantities, then choosing the pumping action.

Now I'm working through the next step of the Acrobot dynamics by hand, with the second joint's tracking term and the first link's acceleration being computed from the current state.

Running the first step of the simulation by hand now, working out the trig terms and the mass-matrix pieces for this state.

Still computing the acceleration terms by hand...

Still computing the acceleration terms by hand...

Still computing the acceleration terms by hand...

Still computing the acceleration terms by hand...

Still computing the acceleration terms by hand...

Still computing the acceleration terms by hand...

Still computing the Acrobot step by hand...

Still computing the Acrobot step by hand...

Still computing the Acrobot step by hand...

Still working through the Acrobot steps by hand...

Still working through the Acrobot step by hand, now computing the trig terms and the angular accelerations for this state.

Still working through the Acrobot step by hand, now updating the angular velocities and joint angles for this state.

Still computing the Acrobot step by hand...

Still working through the Acrobot step by hand, updating the angular velocities and joint angles for this state.

Still working through the Acrobot step by hand, now computing the second angular acceleration from the updated torque terms.

Still computing the Acrobot step by hand...

Still computing the Acrobot step by hand...

Still computing the Acrobot step by hand...

Still working through the Acrobot step by hand, updating the angular velocities and joint angles for this state.

Still computing the Acrobot step by hand...

Still computing the Acrobot step by hand...

Still working through the Acrobot step by hand...

Still working through the Acrobot step by hand, updating the angular accelerations and velocities for this state.

Still working through the Acrobot step by hand, now computing the angular accelerations and the updated joint angles for this state.

Still working through the Acrobot step by hand, now computing the angular accelerations and the updated joint angles for this state.

Still computing the Acrobot step by hand...

Still working through the Acrobot step by hand...

Still computing the Acrobot step by hand...

Still computing the Acrobot step by hand...

Still computing the Acrobot step by hand...

Still working through the Acrobot step by hand...

Still working through the Acrobot step by hand, updating the angular velocities and joint angles for this state.

Still computing the Acrobot step by hand...

Still computing the Acrobot step by hand...

Still computing the Acrobot step by hand...

Still computing the Acrobot step by hand...

Still working through the Acrobot step by hand, now updating the angular accelerations and joint angles for this state.

Still computing the Acrobot step by hand...

Still computing the Acrobot step by hand...

Still computing the Acrobot step by hand...

Still computing the Acrobot step by hand...

Still computing the Acrobot step by hand...

Still working through the Acrobot step by hand...

Still computing the Acrobot step by hand...

Still working through the Acrobot step by hand, checking the energy at this point in the swing.

Checking whether the energy is on track: from the starting swing, I've added roughly 9.5 J in 25 steps, so I'm estimating about 30 more steps to reach the target, roughly 70 to 80 steps in total.

Still working through the Acrobot step by hand, checking whether the second link can flip over the top to reach the goal height.

Still working through the Acrobot step by hand, checking whether the trained-agent baseline and the energy target line up with what I'm seeing in the simulation.

Still working through the Acrobot step by hand, now computing the second angular acceleration and the first link's acceleration from the updated torque terms.

Still working through the Acrobot step by hand, now computing the second link's acceleration and the trig terms for the next state.

Still working through the Acrobot step by hand, now updating the angular velocities and joint angles for this state.

Still working through the Acrobot step by hand, now computing the second link's acceleration and the trig terms for the next state.

Still computing the Acrobot step by hand...

Still working through the Acrobot step by hand, now computing the second link's angular acceleration from the updated trig terms.

Still working through the Acrobot step by hand, now checking where the first link lands after this update.

Still working through the Acrobot step by hand, now computing the second link's acceleration and the first link's next velocity.

Still working through the Acrobot step by hand, now computing the first link's acceleration and the joint terms for step 31.

Still working through the Acrobot step by hand, now updating the angular accelerations and joint angles for this state.

Still computing the Acrobot step by hand...

Still working through the Acrobot step by hand, checking how the energy has built up and whether link 2 can be lifted over the top while link 1 is high.

I'm checking the energy budget against the step count, and I'm doubtful the coarse simulation is accurate. I'm going to keep going, though: once enough energy is built up, the remaining question is how to lift the second link over the top while the first link is high, and I'm weighing whether a simple sign-of-velocity torque rule can handle that final phase.

I'm weighing whether to keep using sign of the second joint's velocity for the torque, or to blend in the first joint's velocity, since in the fast mode the two links move in opposite phase and I want link 2 pointing up when link 1 is high.

Still working through the Acrobot step by hand, now checking the slow-mode case where the second angle grows with the first, to see whether the tip can reach the goal height.

I'm leaning toward a blend of the two velocity signs, something like sign(dθ1 + 0.3·dθ2), since the slow in-phase mode is what lifts link 2 over the top, while sign(dθ1) alone pumps that mode too weakly.

I'm checking how the slow mode gets pumped: with the torque sign taken from a blend of the two velocities, the fast mode gets damped while the slow mode still builds energy, though only at the same fixed rate as using sign(dθ1) alone.

Working through the slow-mode estimate: each half cycle adds about 0.56 J at the start, rising to roughly 2.8 J near A=0.5. Reaching the needed amplitude would take around 84 steps, which is too slow for the 100-step budget once the nonlinear swing and the final lift are added.

Weighing whether sign(dθ2) alone is enough here, since pumping the fast mode early is cheap but the final lift needs the slow, in-phase mode, and designing that switch by hand is messy. I'm leaning toward accepting sign(dθ2) and trusting that the energy keeps rising past 35 J, which would make lifting the second link much easier, though the coarse simulation may be misleading.

I'm wondering whether a simple sign-of-angular-velocity rule like "push in the direction of dθ2" could do the job, and I half-remember a snippet that does exactly that, though I'm not sure of the details. I'm leaning toward a more principled energy-based approach, but designing that by hand is messy, so I'll keep simulating the sign(dθ2) policy to see where it leads.

I'm accepting that my integration is rough at these speeds, so the simulated results are only qualitative. Still, the energy trend suggests sign(dθ2) is the strongest pumping choice, and the final conversion seems to need the two links moving in phase.

I'm weighing a variant of the sign rule, a = sign(dθ2 + k·dθ1), to tilt the policy toward the slow in-phase mode, though in the linear estimate a small k barely changes the pumping. I'm also recalling a reference to Boone's minimum-time control work on Acrobot, which I'd want to check before relying on it.

I'm recalling Boone's minimum-time work on this same Acrobot setup, which reports solutions around 60 to 64 steps, and I think he also mentions an energy-based approach as a simpler strategy.

I'm settling on sign(dθ2) as the torque rule, since it pumps energy fastest and matches the greedy energy-maximizing strategy I half-remember from Boone's work. I'll use only the positive and negative torque actions and never zero torque, though I'm still wary that the coarse integration might mislead me about how the fast mode behaves at high speed.

I'm checking whether the second link's amplitude can reach the folded-over position, and noting that as the first link rises past horizontal, the tip height formula seems to rule out reaching the goal from link 1 alone, so link 2 has to rise too. I'm also thinking about adding a term in the first joint's velocity to favor the in-phase motion.

I'm testing a blended torque rule, sign(dθ2 + k·dθ1), and checking with the linear analysis how much a small k shifts which mode gets pumped. For k up to about 1, the fast mode still gets pumped, so a mild blend doesn't obviously help.

I'm settling the sign of the torque: checking the equations of motion, I want to confirm that a positive action pushes the second joint's angular velocity up, so that the energy change is the action times dθ2.

Checking the derivation: substituting the expression for the first joint's acceleration shows that the torque enters the second joint's equation with coefficient one, so the power delivered is the torque times the second joint's angular velocity. That means action 2 should be chosen whenever the second joint is moving forward.

I'm going to drop the idea of adding a zero-torque option and check that the symmetric starting states don't stall things, since sign(dθ2) should still pump energy from a small initial velocity. I'm also wondering whether Boone's energy-based result is strong enough to justify relying on this policy for the final phase.

Now I'm wiring the network so the first hidden unit is a steep tanh of the second joint's velocity, which approximates the sign rule.

Still zeroing out the second hidden layer's column so the first unit's signal dominates...

Writing the first hidden unit's weights, then wiring the second hidden unit to read from it.

Still wiring the network: the first hidden unit approximates the sign of the second joint's velocity, and I'm setting the output logits so action 2 wins when that signal is positive and action 0 wins when it's negative. I'm also clearing the other output rows so they don't interfere.

Still zeroing the first layer's column 0 so only the second joint's velocity feeds it, and I'm writing out the rest of the column edits.

Still wiring the network: I'm settling the output layer so the positive second-joint velocity signal favors action 2, and I'm checking that the bias on that output still holds.

Constant torque just tilts the equilibrium without pumping any energy, since the second joint's velocity alternates in sign while the torque stays fixed, so it averages out to nothing.

