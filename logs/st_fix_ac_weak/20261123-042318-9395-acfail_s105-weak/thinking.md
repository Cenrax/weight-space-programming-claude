I'm looking at the policy weights, which keep pushing action 2 as the top logit no matter the state, so it's just a constant output. Rather than trying to fix those weights, I'm thinking about a simple known heuristic for Acrobot, like applying torque in the direction of the first joint's angular velocity to pump energy.

I'm weighing a few candidate rules for the controller, including torque matched to the sign of the second joint's angular velocity to pump energy. I'm still not sure which one will reach the top within the step limit, so I'm checking that before settling on one.

I'm now recalling an alternative rule that checks the sign of the first joint's angular velocity, and I'm weighing whether energy pumping on the second joint would carry the tip high. Since torque on the second joint adds energy at a rate of torque times dθ2, matching the torque to the sign of dθ2 should steadily increase total energy. The open question is whether that energy ends up lifting the tip or just spinning the second link around.

I'm checking whether torque timed to the first joint's motion would work, but that would slow link 1 rather than build its swing. The pumping effect seems to come through how link 2's motion feeds into the effective pendulum, so the sign choice is still unclear.

I'm working out that the energy argument holds for the second joint: torque times the second joint's angular velocity is exactly the rate at which energy enters, so pushing torque in the sign of that velocity keeps adding energy. I'm worried that positive feedback could make the second joint spin without carrying the tip high, so the energy gain alone may not be enough.

I'm checking the sign rule that pumps energy into link 2, and I'm recalling a vague report of a simpler rule based on the second joint's angular velocity, with the threshold placed at zero.

I'm working through the linearized dynamics near the bottom, with the inertia terms for the two links, to see how the coupling behaves.

I'm working through the linearized acceleration for the second joint near the bottom, using the inertia and gravity terms, and I'm getting the coefficient on the control torque from the denominator of that equation.

I'm finishing the linearized acceleration terms for both joints, getting ddθ2 ≈ 1.756τ + 4.78θ1 − 5.26θ2 and ddθ1 ≈ −0.683τ − 6.215θ1 + 0.956θ2. The key point is that the control torque enters ddθ1 with the opposite sign from ddθ2.

I'm computing the eigenvalues and frequencies of the linearized system, which give periods of about 2.2 and 3.3 seconds for the two modes, and I'm starting to find the slow mode's eigenvector.

I'm checking the eigenvectors of the linearized system, where the slow mode has link 2 swinging more than link 1, and the fast mode has the links moving in opposite directions. Then I'm considering whether pumping energy with torque matched to the sign of the second joint's angular velocity would excite both modes, which it should, since the power input is torque times that velocity.

I'm working out the potential energy expression for the acrobot, with gravity acting on both links, to see what energy level is needed for the tip to reach height 1. Checking a candidate configuration with the first link near horizontal and the second link pointing up, the potential comes out around 4.9, and I'm looking for the minimum energy that achieves that height.

I'm checking the energy budget against the height target, finding that the minimum potential needed to lift the tip to height 1 is about 4.9 above the bottom. That means roughly 24.5 more energy has to be added, and I'm estimating how long it takes at a torque of 0.7 with the joint speed averaging around 2.

I'm estimating the time needed to pump in the remaining energy at torque 0.7, which comes to roughly 50 to 90 steps. Bang-bang torque on the sign of the second joint's velocity should grow that velocity quickly, so the pumping should start effectively from near rest. I'm not certain the result reaches the height threshold, but it's a reasonable bet.

I'm weighing a simpler sign rule, sign(dθ1), which looks fine for the slow mode but would damp the fast one, so I'm comparing it against sign(dθ2), which seems to pump both modes.

I'm checking whether sign(dθ1) would pump the slow mode, since in that mode the two angular velocities share a sign, and I'm noting that the energy argument holds exactly, though the large-amplitude behavior is harder to predict.

I'm noting that sign(dθ2) keeps adding energy, but it could just spin link 2 continuously without lifting the tip high enough, since with link 1 down the tip tops out near 0. So that pure energy pump might waste effort, and I'm wondering whether to blend in a dθ1 term.

I'm considering whether a policy keyed to the sign of the first joint's velocity would pump the slow mode, since in that mode both joints move together. I'm also wondering whether link 1 would swing far enough if I go that route, and how link 2 would need to fold and extend at the right moments.

I'm considering whether a sign rule on the first joint's velocity, with torque set to "2 if dθ1 > 0", would pump energy the way the second joint's rule does. I'm also wondering whether a blend of the two velocities might handle the large-amplitude swings better.

I'm weighing whether sign(dθ1) or sign(dθ2) is the better pumping rule, since sign(dθ2) adds energy every step but risks spinning link 2 without lifting the tip, while sign(dθ1) would pump the slow mode and damp the fast one. I'm wondering whether the two rules could be blended, and I'm considering a rough mental simulation to compare them.

I'm decomposing the forcing into the slow and fast modes, which gives a slow-mode component of about 0.116 and a fast-mode component of about -0.799, so the slow mode is driven only weakly by the torque.

I'm working out the slow-mode forcing, which is small at 0.1164 per unit torque, while the fast mode gets a much stronger push. I'm estimating how fast bang-bang pumping would grow the slow-mode amplitude, using the forcing magnitude of about 0.0815.

I'm estimating that a slow-mode pump using sign(dθ1) would grow the amplitude by only about 0.09 rad per period, which means roughly 280 steps to get near the needed swing in the linear regime. That's too slow, though sign(dθ1) would also be stirring up the fast mode at the same time.

I'm checking the fast-mode pumping estimate: about 0.5 rad of θ2 growth per period, so roughly 1.5 rad after three periods, and I'm wondering whether the nonlinear coupling would carry that energy into link 1.

I'm checking the energy budget again: about 24.5 J is still needed, and at a torque of 0.7 that means keeping link 2 moving fast on average. With sign(dθ2) the energy keeps rising, so the open question is whether that energy ends up in the right configuration.

I'm still weighing whether sign(dθ2) pumping eventually lifts the tip, since energy keeps climbing and link 1 might get thrown around by the spinning link 2. I'm also recalling a heuristic I've seen for Acrobot, where the action is chosen from the sign of the first joint's angular velocity.

I'm considering whether a sign rule on the second joint, perhaps blended with the first joint's velocity, would avoid spinning link 2 without lifting the tip, and I'm wondering how the energy would distribute between the two links.

Next I'm checking what happens once link 2 swings past the top and starts spinning: the torque keeps the same sign, so the spin keeps accelerating, and gravity on the spinning link becomes the question.

I'm worried that sign(dθ2) pumping would just spin link 2 without lifting the tip, since the torque keeps the same sign and the energy has nowhere useful to go. I'm checking whether link 2 can even get over the top: the potential difference is about 9.8 J, and each half-turn adds only about 2.2 J, so it would take a few swings. Then I'm considering sign(dθ1) as the alternative.

I'm noting that sign(dθ1) would damp the fast mode, since the torque pushes the fast mode against its own displacement, and the slow mode would only grow very slowly, around 280 steps in the linear estimate. That's too slow, but a trained policy reaches the goal in about 70 steps, so the better strategy probably starts by pumping the fast mode.

I'm weighing whether a sign(dθ2) pump could get the tip high enough, and I'm thinking about a quick mental simulation to check whether it escapes the spinning trap.

I'm considering a different approach from the literature, where link 2 is bent toward a desired angle based on link 1's velocity, so the torque is chosen to track that target and pump energy into link 1.

I'm weighing a known Acrobot strategy where the second link is bent toward the direction of the first link's motion, and I'm noting that a bang-bang torque can only partly track that target. I'm also considering a variable-length pendulum idea, where folding link 2 near the bottom and extending it near the extremes would add energy to link 1.

I'm considering the reaction torque on link 1: applying τ pushes link 1 opposite to the torque, so a negative τ when dθ1 is positive would directly accelerate link 1 in its direction of motion. The catch is that this drives link 2 against link 1's motion, so the power from τ·dθ2 works against the pumping I'm after.

I'm still weighing whether pumping energy through the second joint is enough: energy has to reach about 24.5 J, and the useful question is whether that energy ends up in the right configuration for the tip to rise.

I'm checking whether sign(dθ2) pumping would make link 2 spin relative to link 1 and keep accelerating. Over each revolution the constant torque adds energy, while gravity's effect on the spin averages out, so the energy goes mostly into spin rather than into link 1.

Checking whether a constant torque on link 1 would hold it near the bottom while link 2 spins, and whether the spin trap actually gets reached before link 1 swings much. Then I'm considering a Spong-style bang-bang rule that bends link 2 toward link 1's velocity.

I'm considering a design where a tanh unit approximates sign(dθ1), and the torque comes from the difference between a scaled version of that and the current second-joint angle plus damping. That would bend link 2 toward the direction link 1 is moving, which is the strategy that should feed energy into link 1. Checking it against the linear model, the natural slow-mode θ2 is in phase with θ1, while the desired θ2 should lead dθ1 by 90 degrees.

I'm working out the energy flow from the square-wave tracking: at each extreme of link 1, link 2 swings from one side to the other, and the torque pushing it gives positive work each time. I still need to check where that energy ends up, since link 2 would have to be braked to stop at the opposite angle.

I'm reconsidering the reaction torque: a negative torque on link 2 pushes link 1 the opposite way, which seems to resist the return at the extreme, so the sign logic feels backwards. I'll set that aside and lean on what I recall from the literature instead.

I'm recalling a gist of hand-designed policies for classic control tasks, where Acrobot is solved by applying torque based on the sign of the first joint's angular velocity, which I'm weighing against the other candidate rules.

I'm checking the earlier claim that a sign(dθ1) rule gets around -90 by working through the fast-mode damping: with τ roughly equal to sign(dq_f), the torque acts as friction on the fast mode and damps it, while the slow mode is the one that has to grow.

I'm working out the amplitude growth of the slow mode under the sign-of-velocity torque: each half-cycle adds about 2f/ω², roughly 0.09 rad per period, so it would take around 167 steps to reach a one-radian swing in the linear regime. That's too slow on its own, though I suspect nonlinear effects at larger amplitudes could speed it up.

Checking the fast-mode pump numbers: each half-cycle grows the fast-mode amplitude by about 0.14 rad, which carries link 2 to roughly 1 rad in about 22 steps, while link 1 only reaches about 0.56 rad.

Now I'm checking whether the fast mode grows nonlinearly: link 2's absolute angle moves against link 1, so the tip height depends on the combined angles. I'm wondering whether a large enough swing for the tip to clear the top would arrive before the linear estimate predicts.

I'm considering whether a sign(dθ2) rule could work with some safeguard against the spin trap, or a mix of the two, and I'm recalling that RL-learned Acrobot policies tend to switch torque about every 5 or 6 steps, which matches the fast mode's half-period.

I'm weighing whether a greedy sign(dθ2) rule could get stuck spinning, and whether mixing in some dθ1 term would help. I'm also working through the tip height when link 2 points straight up, which only clears the top if link 1 is already above horizontal.

I'm considering simulating the nonlinear Acrobot dynamics with sign(dθ2) torque in small steps to check whether the growth matches the linear estimate, though doing that by hand would be costly and probably inaccurate. A greedy energy-pumping rule could stall in a spin, so I'm thinking about whether a mix with the first joint's velocity might avoid that.

I'm now asking whether a link-2 spin, once started, is actually stable, and how often entering one would happen. If link 2 passes over the top relative to link 1, it's above the joint, and the starting fast-mode oscillation would have to carry it there with link 1 still low.

I'm now checking whether a Spong-style rule that keeps link 2's angle bounded, so the torque drives θ2 toward α·sign(dθ1), can pump energy into link 1 without letting link 2 spin.

Writing out the coupled equations for link 1, I see that link 2's acceleration and the θ2 term both push on it. If θ2 follows a square wave in sign(dθ1), the θ2 term acts like damping on link 1, which works against pumping it.

I'm checking whether the sign of the torque on link 2 matches the sign that should push energy into link 1, since the gravity term on link 1 might be acting as damping instead.

I'm now checking the sign of the θ2 term: the gravity coupling pumps link 1 only if link 2 is held opposite to dθ1, so I'm looking at whether the impulsive switching near each extreme cancels out in position.

I'm checking the sign of the torque term again: with θ2 set to the opposite sign, the gravity forcing on link 1 would push energy in, but the position shift from the impulsive switching at each extreme pulls the amplitude back down, so I'm testing whether the positive sign, which gives a net gain, is the one that actually works.

I'm checking the sign of the torque on link 2 that gives net growth: with link 2 bending in the direction of link 1's motion, each half-cycle adds roughly 0.28α. Taking α as 1 rad, that suggests about 38 steps to reach a 1.5 rad swing, but it needs link 2 to swing about 2 rad quickly at each extreme with only a torque of 0.7.

Given the torque limit, the energy-pumping rule sign(dθ2) is the natural fit, and the only real worry is the spin trap. I'm considering whether a small correction term, something like sign(dθ2 - k·sinθ2), could keep link 2 from spinning.

I'm testing whether a blend like sign(dθ2 + c·dθ1) can work, and the fast-mode and slow-mode signs show it pumps the slow mode only when c stays above -2 and below 1.79.

I'm weighing whether a small dθ1 term mixed into the sign rule would help, though the effect on the nonlinear swing-up stage is still unclear. I'm also thinking about how a high swing of link 1 would want link 2 flung upward, which the plain energy rule doesn't take into account.

I'm going to try a rough hand simulation of the sign(dθ2) rule to see whether it actually swings the Acrobot up, starting from the standard book-version equations. I'm setting up the inertia term with the cosine of θ2 first.

Now I'm writing out the Acrobot's coupling terms, the inertia entries and the Coriolis and gravity components, to get the denominator for the angular acceleration.

I'm considering a hand simulation of the Acrobot dynamics with the energy-pumping rule, but it would mean around 100 integration steps, which is too heavy to do by hand. I'm thinking about running only the early steps to see the growth phase, though the outcome depends on the later nonlinear behaviour.

I'm going back over whether a sign(dθ2) rule could actually be the answer, and I'm still unsure how link 2 behaves once it starts spinning. Since the torque is limited, I'm leaning toward this energy-pumping rule and weighing whether it would really hold up in the nonlinear stage.

I'm wondering whether the spin is really stable: gravity slows link 2 on the way up and speeds it on the way down, and with torque always in one direction its energy only grows. That energy can leak into link 1 through the coupling, so I'm asking whether link 1 eventually gets large swings too, since link 1's natural frequency sits well below the spin frequency.

I'm considering whether link 1 stays near the bottom once link 2 is spinning fast, since the averaged effect would cancel out. A spin guard that limits the torque when |dθ2| gets large might stop the trap, but big swings also produce large velocities, so a simple threshold could cut off useful pumping. I'm still looking for a simple rule that handles both cases.

I'm thinking a plain energy-pumping rule might still work well overall: the early swings build up energy, and when link 2 whips over the top near the horizontal, that's usually when the goal gets reached. If the energy isn't enough by then, the spin could trap things, but the coupling might still shake link 1 loose at moderate spin speeds.

I'm considering whether the absolute angular velocity of link 2 would make a better pumping signal, but the torque would still stay constant if link 2 spins in one direction. I'm going to try a rough semi-implicit Euler simulation to see whether the energy reaches the target within about 100 steps, though the frequency distortion at this step size is a concern.

I'm estimating the energy pump rate in the linear regime: under sign(dθ2), the fast-mode amplitude should grow by roughly 0.14 per half-cycle, from the forcing of about 0.56 over the stiffness term.

I'm estimating how fast each mode grows under the sign rule, with the slow mode adding a smaller contribution. Both modes are pumped at similar rates, so it's a mixed growth, and by around 30 steps the first joint swings to about 0.8 rad and the second to about 1.4 rad.

Now I'm estimating how much energy the fast mode gains per half-cycle as its swing grows, and comparing that to the roughly 24.5 J the swing-up needs.

I'm estimating that the energy reaches the 24.5 J target in roughly 60 to 80 steps, but nonlinear softening could stretch that, so it's tight against the 100-step limit. I'm accepting that a weaker torque makes this harder and that partial success is acceptable.

I'm going back to whether energy-greedy pumping is the best option: maximizing the instantaneous energy gain with sign(dθ2) is close to optimal for bounded torque, though it ignores how the state affects later swings. I'm considering a steeper tanh near dθ2 ≈ 0 for smoother switching, and maybe a small position term to account for holding the torque over each 0.2 s action step.

I'm adjusting the phase of the sign rule by predicting where dθ2 will be at the middle of the 0.2 s hold, using the linearized acceleration with the torque term included. That gives a combined signal mixing dθ2 with the sine terms of both joint angles.

I'm checking the sign of the θ1 term in the angular acceleration at θ2 = 0, where the coefficients come to roughly 5.7 sin θ1 and −3 sin θ1+2, divided by the denominator of about 0.57.

Now I'm checking whether the phase correction for the 0.2 s action hold is worth adding. The lag would be small, so I'm leaning toward leaving it out to keep the controller simple.

I'm considering adding a small term in dθ1 to bias the controller toward the slow, in-phase mode, since that mode swings link 2 far enough to lift the tip high. I'm checking how the tip height would change as the joint angles grow.

I'm checking the tip height for the fast mode too, which needs a larger swing to clear the top. Next I'm weighing whether adding a small dθ1 term to the sign rule would help or hurt, since the two joints moving together could conflict with the energy gain.

I'm settling on the plain sign(dθ2) rule, and I'm going to check it against the linearized static response to see how far the joints shift under constant torque.

I've confirmed the linearized model against the trace: constant torque of 0.7 settles the joints near θ1 ≈ -0.05 and θ2 ≈ 0.19, which matches what I saw. Now I'm turning to the network, and I'm planning to build the first hidden layer around a tanh unit that carries the sign signal.

I'm setting the first hidden unit to take tanh of a scaled angular velocity, then a second layer that sharpens that same signal, and I'm zeroing out the other connections into that unit so only the sign path remains.

Setting the weights for the sign path now: the first hidden unit gets a strong gain on the angular velocity of link 2, and the second layer sharpens it, with every other connection into that unit zeroed out so only the sign signal gets through.

Now I'm deciding whether to add a phase-prediction term to the sign signal, but the gravity linearization looks unreliable once link 2 swings far from zero.

I'm weighing whether to include a mild prediction term, since switching the torque a bit before the extreme could help with the 0.2 s hold. At a fast-mode amplitude around 1.5 rad, the acceleration is large near the turnaround, so the prediction would reverse the torque earlier. I'm leaning toward a factor of 0.1 for the mid-step estimate.

I'm considering adding a mild phase-prediction term to the sign signal, using about 0.48 times the sine of link 1 and minus 0.53 times the sine of link 2, though the gravity terms get messy at large angles.

I'm working through the gravity terms in the angular acceleration, checking whether the linear sin approximation holds when link 1 is near π/2. At θ2 = 0 the coefficient on sin θ1 is about 10, and the combined term is a bit smaller, so the linear prediction stays close to the exact value there.

I'm checking the hidden-layer weights for the sign path: the first unit's pre-activation will be 10 times the angular velocity of link 2 plus a mid-step correction from the sine terms, which gives weights of about 4.8 on the first joint's sine, -5.3 on the second's, and 10 on the velocity.

Settling on the sign of the predicted mid-step velocity as the torque rule, since that maximizes the energy gained over each hold. Next I'm checking whether to add a term for the centrifugal effect.

I'm checking the sign convention: a positive torque on the second joint raises its angular acceleration, so action 2 should fire whenever the predicted angular velocity is positive.

I'm wiring the remaining weights so that only the sign path matters: zeroing the other connections into the second hidden unit and clearing the output rows except the one that carries the signal. I also want the bias in the last layer to stop favoring action 2 so the output depends only on that signal.

I'm checking why the network always picks action 2: the difference between the action-2 and action-0 logits is a weighted sum of the second hidden layer's units plus a bias, and that sum comes out positive for most inputs.

I'm seeing why the network locks onto action 2: the bias terms in the hidden layer line up with the output weights so that every hidden unit pushes logit 2 upward. That makes the constant torque win regardless of state, so the state-dependent part of the signal never gets a chance. Next I'm setting the first-layer weights for the sign path so the state term outweighs that bias.

I'm setting the first-layer weights for the sign path, then wiring the second layer so its single active unit carries the signal, and zeroing the rest of that layer. Finally I'm clearing the output rows so only the sign-driven row and the zero bias remain.

