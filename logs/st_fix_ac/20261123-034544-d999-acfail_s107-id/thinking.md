I'm working out a policy that solves Acrobot in about 100 steps, and I'm recalling a simple energy-pumping heuristic that pushes in the direction of the first link's velocity. I'm trying to remember the exact form, whether it's a sign-based rule on the angular velocity, and which observation index holds that velocity.

I'm weighing whether the sign of dtheta2 or dtheta1 should drive the torque, and I'm considering that pure energy pumping might just spin the second link without swinging the whole arm up to the goal height.

I'm weighing the sign-based rules again, with the second-link and first-link velocity heuristics in mind, and I'm wondering whether the sign of dθ1 actually helps the swing-up given how the torque acts on the two joints.

I'm checking whether the sign of dθ2 makes a better pumping rule, since its torque would directly raise the system's total energy, though the sampling step might cost some of that.

Link 2 spinning fully would cap the tip height near zero while link 1 hangs down, so the first link has to swing too. Sign of dθ1 might not add power to the pumping, since that depends on how dθ2 behaves during the swing.

I'm settling on the exact form of the sign rule, and I'm now working through the near-linear dynamics at the hanging-down position to see which joint's velocity actually adds energy.

I'm checking the linearized dynamics near the hanging-down position, working out the coefficients that relate the joint accelerations to the angles, and arriving at a denominator of about 0.57.

Working through the linearized equations, I'm solving for the second-joint acceleration as a linear function of the two angles and the torque, then substituting it back to get the first-joint acceleration.

I'm working through the linearized system now, computing the eigenvalues of the coefficient matrix, which come out to about 3.55 and 7.93, and I'm pulling out the first natural frequency of roughly 1.88 rad/s.

I'm checking the eigenmodes of the linearized system: the slower mode has the second joint swinging more than the first, with both moving in the same direction, while the faster mode has them moving in opposite directions.

I'm estimating the potential energy of the acrobot as a function of the two angles, which puts the hanging position at the bottom and the upright position at the top. I'm also checking what tip height would be enough to count as the goal.

I'm now working out the minimum energy needed to reach the goal height, which means maximizing a weighted sum of the two cosines subject to the tip-height constraint.

I'm now checking a quick estimate: getting the needed energy gain of about 24.5 J would take roughly 50 steps at typical swing speeds, which fits the 100-step budget, though growth starts slowly from small velocities. I also vaguely recall that a sign-based rule on the joint velocity might work, but I want to analyze small-amplitude growth before trusting that memory.

I'm comparing the two sign rules through the modal picture: sign(dθ2) pumps both modes, while sign(dθ1) adds energy only to the slow, whole-arm-swinging mode and drains the fast one, which seems the more useful pattern for lifting link 1.

I'm weighing a heuristic I half-remember, sign(dθ1), which reportedly reaches about -85 on average, and wondering whether a combined rule like sign(dθ1 + c·dθ2) could do better, since both signs agree in the slow mode.

I'm considering whether a combined rule like sign(dθ1 + c·dθ2) could help, but the c value matters: below about 0.56 it still selects the slow mode, while above it starts pumping the fast mode. For the swing-up I'm leaning toward pure sign(dθ1), since it pumps the slow whole-arm mode. I also want to check whether a moderate swing could reach the goal, such as link 1 at 120° with link 2 aligned, before the large-amplitude behavior takes over.

Next I'm checking a quick mental simulation, and I'm trying to estimate how fast the slow mode grows under the sign(dθ1) rule.

I'm reducing the modal equation for the slow mode to a simple oscillator, with the bang-bang torque as a forcing term that should make its amplitude grow.

I'm estimating how much the slow mode grows each period under the sign(dθ1) rule, which works out to roughly 0.13 rad per cycle, so θ1 would only reach around 0.8 rad within 100 steps. That seems too slow, so I'm questioning whether linear modal growth alone can explain reaching the goal.

Now I'm checking how the energy grows in the linearized slow mode, working out the modal mass for that mode, which comes to about 24 at this configuration. Then I'm comparing that with the fast mode under the sign(dθ2) rule, where the modal mass is much smaller, around 2.2.

I'm checking how the fast mode's modal mass and forcing determine its growth under the sign(dθ2) rule, which gives about 0.4 rad per period, and I'm noting that this mode gains energy faster per unit amplitude than the slow one.

I'm weighing the reported scores for this kind of policy, roughly -500 for random and around -80 to -100 for DQN, and I recall an evolutionary-strategies linear policy solving it easily. I'm considering whether a sign rule on the total angular-momentum-like term, sign(dθ2), would be the energy-optimal choice, since that maximizes power into the system.

I'm weighing a mixed rule, sign(dθ1 + c·dθ2), and wondering whether some value of c would pump the slow mode faster, while thinking through how the linear regime treats θ1 specifically.

I'm working out how fast the slow mode's energy grows under sign(dθ1), and whether the nonlinear softening of gravity speeds up amplitude growth enough to reach the 24.5 J threshold within the step budget.

Now I'm checking the slow-mode estimate again, with energy growing roughly as the square of time, and it comes out to about 26 J by 20 seconds, which is only just enough. So the sign(dθ1) rule may need more than 100 steps. Still, the nonlinear behavior at larger swings could change that, so I want to look at the sign(dθ2) case for the fast mode.

I'm estimating how quickly the fast mode's energy grows under the sign(dθ2) rule, which comes out to about 4.4 times faster than the slow mode, and that would reach the 24.5 J threshold in roughly 46 steps. I'm also wondering whether pumping both modes together would do even better.

Checking whether the fast mode's growth would carry link 1 high enough, since the counter-rotation with link 2 means a large fast-mode amplitude could lift the tip, even though the linear estimate is no longer valid at that size.

I'm checking the tip-height arithmetic for the fast mode, which comes out to about -0.14, so link 2 stays folded and the mode doesn't lift the tip on its own. I'm expecting nonlinear coupling to move energy between the modes. I also recall Spong's swing-up approach, which drives link 2 toward a reference angle set by the direction of link 1's velocity, and I'm wondering whether that pumping scheme is the better model to compare against.

I'm weighing Spong's reference-tracking scheme, where link 2 is driven toward an angle set by the arctangent of link 1's velocity, with a PD law choosing the torque sign. I'm considering whether a simple bang-bang version with a small time step could work, or whether I should keep it to plain sign(dθ1).

I'm noting that the torque is bang-bang and limited to 1 N·m, so I can't position link 2 freely the way a reference-tracking scheme would need. I'm thinking about whether sign(dθ2) is the best choice for raising energy, and whether a simple policy like "push positive when dθ2 is positive" might be a known heuristic I half-remember.

I'm trying to recall a simple heuristic from the Gymnasium-style classic control examples, where Acrobot might use the sign of the first link's angular velocity to choose the torque, and I'm wondering whether it's sign(dθ1) or something with cos(θ2).

I'm checking whether sign(dθ1) really stays near 100 steps, since the slow mode's energy only grows at a rate set by the average |dθ2|. The fast mode damps out, so the motion reduces to the slow mode, and I'm wondering whether a larger amplitude could raise θ2/θ1 enough to speed things up. I'm also thinking about the sign(dθ2) case.

I'm weighing a mix of sign(dθ2) with a dθ1 term, since energy-greedy pumping seems to be close to optimal for swing-up with weak torque. I recall that good Acrobot solutions finish in roughly 60 to 70 steps, so the energy-based rule may be a reasonable target.

I'm looking at whether the sign(dθ2) pumping might reach the threshold quickly, around 60 to 70 steps, though I'm concerned that when link 2 keeps spinning in one direction, the torque rule could behave differently.

I'm weighing whether link 2 just spinning continuously under sign(dθ2) would turn into a failure mode, with energy piling into the rotation while link 1 hangs, and I'm wondering whether mixing in sign(dθ1) would help, though that rule seems too slow for the 100-step budget.

I'm going back over the known Acrobot heuristics, including a hand-crafted policy I vaguely recall, and considering a linear policy built from the angular velocities, something like sign of dθ2 plus a weighted dθ1 term.

I'm checking the fast-mode sign condition with a weight c on dθ1: for c below about 1.79, the torque follows sign(dθ2) and pumps energy into the fast mode, while the slow mode gets pumped for any c of at least zero.

I'm weighing whether to go with sign(dθ2 + 0.5·dθ1), which pumps both modes in the linear regime, or stick with plain sign(dθ1). I'm also trying to recall whether a published hand-crafted Acrobot rule exists, but I can't pin down a reliable version from memory, so I'll lean on the energy analysis.

I'm weighing the energy argument for sign(dθ1) in the nonlinear regime: torque on joint 2 drives link 2 forward and pushes link 1 back, so link 2's absolute motion speeds up while link 1 gets braked. Taking the linear coupling at face value, the net power still comes out positive in the slow mode. I'm not fully sure of that, though, so I'll leave it as an open question.

I'm turning to the nonlinear behavior of the energy-greedy rule, and recalling that Xin and Kaneda's energy-based swing-up adds a PD term on joint 2 to keep it from spinning. I'm also keeping in mind that the success criterion is lenient, needing only a tip above the line rather than a balance.

I'm checking the slow-mode energy estimate for sign(dθ1) against the energy-greedy sign(dθ2) rule. In the slow mode both signs coincide, so the pumping rate is the same, and sign(dθ2) only adds extra pumping on the fast mode.

I'm checking how the energy-greedy sign(dθ2) rule splits its pumping between the fast and slow modes, and I'm noting that when the fast mode dominates, the slow mode gets little net pumping. I'm also recalling a specific GitHub notebook on Acrobot heuristics, though I can't yet place its exact policy.

I'm weighing whether a crude numerical integration of the nonlinear system would tell me anything about sign(dθ1) at larger amplitudes, but stepping through 100 RK4 steps by hand is too costly, and a coarse Euler run would carry errors too large to trust, so I'm setting that aside and reasoning about the physics instead.

I'm recalling Tedrake's energy-shaping approach for the acrobot, where a pumping signal is computed from the energy error and multiplied by dθ1, rather than taking the sign of the velocity directly.

I'm recalling that Tedrake's acrobot swing-up uses dθ1 as the pumping signal, with a PD term holding link 2 in check. Spong's version does the same through an arctangent of dθ1. That makes sign(dθ1) look like the more principled phase choice, since it keeps link 2 from spinning.

I'm weighing whether a compromise like sign(dθ2 + c·dθ1) with c around 1 would do better, or whether sign(dθ1) alone is enough, since the nonlinear pumping might work fine either way.

I'm going to check the linear model against the constant +1 torque case by solving for the equilibrium angles, working through the 2x2 system.

I'm checking the linear model's equilibrium against the constant-torque trace, and it matches: link 1 settles near -0.07 and link 2 near 0.28. The second link's oscillation looks like a beat between two modes, though I'm not sure of the exact period yet.

I'm estimating how long the slow mode takes to reach the 24.5 J threshold under sign(dθ1), using the energy growth formula with the initial energy offset, and I'm checking whether that lands within the 100-step budget.

I'm checking whether energy-greedy sign(dθ2 + c·dθ1) pumps the right mode, since the energy rate is τ·dθ2 no matter which mode dominates.

I'm considering whether pumping with sign(dθ2) is the stronger choice, since it gives the largest energy rate, but link 2 could then keep spinning in one direction and build up a lot of rotational energy without lifting the tip.

I'm checking whether the energy-greedy rule would spin link 2, since a constant torque could keep adding energy through full revolutions while the tip never lifts. The fast-mode amplitude gets close to π at roughly 10 J, so spinning looks likely, though I still need to confirm the torque would stay constant through each revolution.

I'm adding a regulating term on the second joint to stop it from spinning, so the torque now depends on dθ1, θ2 and dθ2 together. The Tedrake-style form puts a spring and a damper on θ2 alongside the sign of dθ1, and I'm going to check how that behaves in the linear regime.

I'm checking whether a spring term on θ2 changes the switching phase, since sign(dθ1 − k1·θ2) shifts the switching timing and reduces the average pumping by roughly cos δ. For small k that shift is minor, but the bang-bang torque probably can't bound θ2 tightly anyway, so I'm weighing that trade-off before choosing.

Now I'm testing the slow-mode tip height at a few angle pairs, checking whether link 2 ends up pointing upward.

Checking the slow-mode-like configuration: link 1 near horizontal with link 2 pointing up gives a tip height close to 1, so the target is roughly reachable with minimal energy. Sign(dθ1) seems to pump that mode correctly, though at about 86 steps it's marginal against the 100-step budget, so I'm wondering whether pumping both modes could speed it up.

I'm weighing whether a sense of the relative motion helps here, since the slow mode's link-2 swing is about 2.8 times the link-1 swing, and that ratio sets how fast energy can be added.

I'm now wondering whether a mix like sign(dθ1 + 0.3·dθ2) would keep the slow mode pumped while still adding some energy from the fast mode.

I'm weighing whether a sign(dθ1)-based rule, which damps the fast mode, would be outperformed by pumping it with sign(dθ2) or a threshold on c, and I'm considering a crude simulation to compare them. Running enough RK4 steps by hand is too costly, so I'm leaning toward reasoning about which choice gets the energy to the target fastest.

I'm comparing the timing of the energy-pumping choices: sign(dθ1) reaches the minimal-energy configuration in roughly 17 seconds, and it may still land within the step budget once energy keeps rising past the threshold. I'm also considering whether pumping with sign(dθ2) could add energy faster through the fast mode, though I'd need to check how a mixed policy behaves.

I'm recalling a claim that sign(dθ1) alone solves Acrobot in roughly 70 to 90 steps, with a rule like "action = 2 if obs[4] > 0 else 0" and a possible refinement using obs[5]. That memory sits uneasily with my linear estimate of about 86 steps or more, so I'm not sure how far to trust it.

I'm estimating the energy gain over the ramp-up, working out that the average rate of change of the second joint's angular velocity is around 1.3 rad/s, and I'm getting to roughly 19 as the rough number of steps it would take to reach the threshold.

I'm now considering whether pumping with sign(dθ2) could add energy faster, since the average |dθ2| is larger, though that would likely leave link 2 spinning. I'm also wondering whether a velocity clamp could keep the energy-greedy rule from spinning link 2.

I'm checking whether pumping with sign(dθ2) would spin link 2, since the fast mode's relative angle could reach π at about 27 J in the linear estimate. The nonlinear configuration seems to fold link 2 back over link 1 before that, so the spinning risk looks real.

I'm considering whether mixing both modes with a weighted sign rule, sign(dθ1 + c·dθ2) with c near 1, would pump the fast mode via sign(dθ2) while still pumping the slow mode, though the mixed-state switching term is dominated by the slow-mode coordinate.

I'm checking how the sign(dθ2) pumping choice compares to the slow-mode rule, and whether a weighted mix shifts the switching ratio enough to matter for speed. I'm still unsure which option reaches the goal fastest, so I'm leaning toward the one that adds energy quickest without spinning link 2.

I'm trying to recall the textbook result, which I think says DeJong and Spong's energy-based heuristic reached the goal in about 61 steps, while learned Sarsa agents settle around 75 to 100 steps.

I'm recalling that DeJong and Spong's 1994 energy-based strategy reached the goal in about 61 steps, which suggests a greedy energy rule can work well here. I'm also wondering whether the textbook's Acrobot example mentions this result, though I'm not sure of the exact wording.

I'm considering a spring-like correction on θ2 in the switching rule, sign(dθ2 − kθ2), which shifts the phase by only a small angle for small k and should keep link 2 from spinning when its angle grows large.

I'm considering whether a stronger correction term on θ2 would keep link 2 from spinning, and I'm weighing whether a full simulation of the nonlinear dynamics is worth the cost.

I'm weighing whether a semi-implicit Euler step would avoid the energy drift that RK2 builds up over 100 steps, since its amplitude error per step is about 1.2%. Using dt=0 here as the integrator step is what I'm considering.

I'm considering whether the nonlinear dynamics change the picture, since cos θ2 shrinks the effective inertia and coupling when the second link is near ±1.5 rad. That might make sign(dθ1) pump faster than the linear estimate, and I'm weighing a mixed rule like sign(dθ1 + 0.5·dθ2) as a hedge, though it sits just under the threshold where the fast mode is damped.

I'm noting that the energy-greedy rule is the fastest way to add energy, since pumping the slow mode alone gives nothing extra over sign(dθ1). Mixing in the fast mode boosts the joint speed, so the real question is which configuration the optimal solutions take. I'm also recalling that energy-based strategies and learned agents both land in the 60 to 80 step range, which is quicker than the slow-mode estimate.

I'm checking the slow-mode energy estimate against the modal normalization, working out that the energy is about 42.6 q² for that mode, and comparing that rate to the roughly 65-step learned solutions to see if the optimum must use the fast mode as well.

I'm checking the power estimates for the fast and slow modes, getting about 0.54/s for the fast mode against 0.26/s for the slow one, and wondering whether pumping both at once could add energy faster still.

I'm considering whether link 2 would spin fully under the energy-greedy rule once the fast mode reaches about 25 J, since the linear estimate puts its amplitude near π. If it does, the absolute angle of link 2 would pass through upright at some point, which is the part I still need to sort out.

I'm checking whether link 2 would actually reach an upright position under the fast-mode pumping. Working the numbers, the tip height at the extreme of link 1 comes out near zero, so the tip doesn't clear the top yet, and I'm still trying to see whether it does at some other point in the swing.

I'm settling on energy-greedy pumping with sign(dθ2), since the linear estimate suggests link 2 will spin and the nonlinear softening should bring the amplitudes up sooner. I'm checking whether the absolute angle of link 2 could then reach a high enough tip position while link 1 is already above horizontal.

I'm leaning toward adding a small dθ1 term to the sign rule, maybe with a weight around 0.3 to 0.5, so both modes keep getting pumped. I'm also checking the edge cases: near-zero dθ2 ties and the start from rest, where the sign of the initial noise should grow the motion.

I'm checking the spin case again: even if link 2 spins with dθ2 around 8 against dθ1 near 2, the sign of dθ2 still decides the torque at c≤1. I'm also confirming that the 0.2 s hold only shifts the phase by about 16°, so the zero-order hold is fine, and that the sign stays steady during a spin.

I'm weighing whether to drop the explicit energy-aware terms and just accept sign(dθ2 + c·dθ1) with a small positive c, since spin speed is bounded and link 1 should eventually be pulled up as well.

Now I'm setting up the network so a hidden unit takes a tanh of a combined sign signal, mixing the second link's velocity with a smaller weight on the first link's.

Next I'm zeroing out the rest of the third-layer weights so only row 0 drives the action, using fixed logits of -5 and +5 on the hidden sign and -10 for the unused action.

Next I'm setting up the first layer so a single hidden unit computes a tanh of the second link's velocity plus a smaller weighted share of the first link's, with the other first-layer weights zeroed.

Still setting up the weights for the second hidden layer...

I'm comparing a slow-mode-weighted switching rule with c=1 against the fast-mode-heavy alternative, and the slow mode dominates there, which fits the configuration the swing-up needs.

I'm settling on c near zero for the energy-greedy rule, since the slow mode gets almost all the pumping when c is 1 and that's no faster than sign(dθ1). Pure fast-mode pumping is quicker for energy, so I'm betting on chaos to reach the swing-up configuration.

I'm still checking whether energy-greedy pumping reaches the swing-up configuration, since the tip only needs enough energy to clear the top. I'm also recalling a possible simple heuristic, but I'm not sure of its exact form, so I'll set that aside and check the dynamics directly.

I'm considering c = 0.5 as a middle ground, though the fast-mode coefficient makes it a closer call. I'm also thinking about how learned Acrobot policies tend to swing, with the lower link whipping around and the first link building amplitude over a few swings, and whether the learned policy depends more on dθ2 or dθ1.

I'm trying to recall whether a published interpretable-RL paper reported a symbolic policy for Acrobot, possibly from the symbolic-policy work by Landajuela and colleagues, but I can't pin down the expression itself.

I'm noting that a sign-based switch that leans on the fast mode would leave the slow mode with almost no average pumping, since the switching runs at the fast frequency and stops correlating with the slow motion. So the energy-greedy rule might stall the slow mode even as total energy climbs.

I'm picturing what happens once the fast mode alone dominates: link 2 starts folding over, so the absolute angle of link 2 flips and the tip ends up near the bottom rather than the top. That makes the pure fast-mode route look like it won't reach the upright configuration on its own.

I'm checking whether link 2 could spin past the top while link 1 is still high, since that would push the tip above the line. Energy-greedy pumping seems to favour exactly that, and the amplitudes may reach π at about the same time.

I'm weighing c = 0.3 against pure greedy, though a small dθ1 term doesn't seem to buy much. The slow mode is what shapes the final configuration, and a rule that ignores it may starve it, so c = 1 looks like it would feed the slow mode more.

Now I'm comparing the two switching terms directly: with c=1, the slow mode contributes about 1.09·sqrt(E_s) and the fast mode about 0.75·sqrt(E_f), so the two pumping signals are roughly comparable for

I'm comparing the two pumping signals at c=1: the slow mode's switching term comes out to about 0.8 against the fast mode's 1.7 when they're scaled by energy. With c=0 the fast mode clearly dominates both the switch and the power, while at c=1.79 it gets no pumping at all. So c=1 looks like a reasonable balance that keeps both modes growing.

Now I'm checking whether pushing on link 2's absolute velocity actually adds energy, since the power term is the torque times the relative velocity of link 2, which mixes in dθ1.

Now I'm leaning toward c = 1, reading the switch as the absolute angular velocity of the outer link, while keeping in mind that a smaller c would pump energy faster.

I'm checking the sign convention on the torque, since a positive torque should add power through dθ2. The power relation comes out as torque times the angular velocity of link 2, so the energy-greedy sign rule depends on that.

I'm setting the scale for the combined sign signal so it saturates quickly and still keeps the correct sign near zero, then stacking two tanh layers on it. If the sum is exactly zero, the tie falls to action 0.

Still setting the weights for the gating unit: the unused first-layer and second-layer entries are zeroed, and I'm writing the output logits so the hidden unit's sign decides the action.

I'm checking the sign of the gating unit: with the bias set so the output is -1 and the hidden term scaled by 10, the action is never 1, and a positive combined velocity selects action 2 while a negative one selects action 0. I'm also reconsidering the choice of c, and I'm leaning toward recalling whether pure energy pumping on its own gets stuck in a limit cycle.

I'm settling on c = 0.5 as a compromise, since it keeps the fast mode pumped while still giving the slow mode a meaningful share of the switching signal.

Weighing the two coefficients again, c=1 seems to let the slow mode take over the switching, which would pump it slowly, while c=0.5 tilts the balance toward the fast mode and its faster energy gain. Since the dominant mode tends to keep getting pumped, the smaller coefficient may end up favoring fast-mode energy, and that seems worth checking.

I'm weighing a smaller coefficient, around 0.3, so the switch stays mostly greedy with only a slight lean toward the slow mode.

I'm settling on c = 0.3, keeping the switch mostly greedy with only a slight lean toward the slow mode. I'm also checking that the sign-based policy and the slow-mode estimate line up with the roughly 63-step leaderboard numbers for Acrobot-v1.

I'm settling the gating weights next: I'll zero the other first-layer entries for this unit, set the scale on the two velocity inputs, and keep the second-layer weights only on this unit's own column.

