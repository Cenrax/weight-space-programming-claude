I'm working out a policy for Acrobot that can reach the goal within about 100 steps. I'm considering a simple energy-pumping rule, where torque follows the sign of the first link's angular velocity, and I'm trying to recall a known hand-coded policy that uses one of the observation entries directly.

I'm weighing whether the sign of the first link's angular velocity works as a pumping rule, and I'm recalling it as a short rule that solves the task in roughly 80 to 100 steps. Thinking it through physically, applying torque in the direction of the second joint's velocity injects the most energy, but that may only make the inner link oscillate rather than swing the whole arm up.

I'm weighing the torque sign that would add energy, which is the second joint's velocity, and checking whether the first link's velocity would do the same thing. Applying torque that way pushes the second link in the direction the first is already moving, much like a gymnast pumping a swing, but the coupling means the first link's acceleration goes the opposite way. I'm still unsure whether a sign(dtheta1) rule really swings the whole arm up or only makes the inner link oscillate, so I want to work through the linearized dynamics before trusting it.

I'm setting up the Acrobot parameters to estimate the inertia terms, working out the effective inertia for the second joint at the bottom position, which comes out to about 0.57.

I'm working through the coupled equation for the second joint's acceleration, combining the gravity terms and the inertia ratio to get a linear expression in the two angles plus the torque. The result comes out to roughly 1.756 times the torque plus a constant term, which is what I need for the pumping analysis.

I'm continuing the linearization: the acceleration of the first joint comes out to about -0.683 times the torque minus 6.214 times θ1 plus 0.956 times θ2. I'm collecting those coefficients into a matrix K and an input vector B, and I'm about to find the eigenvalues of K to see how the coupled modes behave.

I'm checking the eigenvalues of that matrix, which come out to about 7.93 and 3.55, giving frequencies near 2.8 and 1.9 rad/s. For the slower mode, the second link bends about 2.8 times as much as the first, and for the faster mode the ratio flips to about -1.8.

I'm now checking which combination of the two modes the torque actually drives, by finding the left eigenvectors of the matrix and projecting the input vector onto them. For the slower mode that projection comes out to about 0.296, and I'm about to work out the matching value for the faster mode.

I'm working out the modal input for the slow mode, which comes out to about 0.116 per unit of the eigenvector, and the fast mode gives about -0.80. So the slow coordinate follows a forced oscillator driven by a scaled version of the torque, and I'm considering whether a = sign of its velocity would pump it resonantly.

I'm deriving the slow mode's velocity from the eigenvector projection, which gives a sign rule a = sign(θ̇1 + 0.558 θ̇2) for pumping that mode. The fast mode also gets excited but I'm treating it as noise, and I'm now working out the amplitude growth per half-cycle for bang-bang forcing of the slow oscillator.

Working through the numbers, the slow mode only gets about 0.039 rad/s of amplitude growth, which would take hundreds of steps to swing up. The fast mode pumps about 0.18 rad/s, so it looks quicker, though I'm not sure nonlinear effects will keep that ordering.

I'm considering the energy-pumping rule a = sign(θ̇2), since torque acting on the relative joint means its power input is exactly a·θ̇2, making it the greedy energy maximizer. I'm now asking whether maximizing energy actually gets the tip above the target height, which needs the tip above 1.0 from the pivot, and I'm sketching a configuration like θ1 = π/2 with the second link pointing straight up as a reference.

I'm estimating the potential energy of a configuration where the tip clears the height of 1, comparing the link positions that give the lowest energy for that height.

I'm checking the potential energy of the target configuration against the lowest-energy arrangement that clears height 1, which comes out to about 24.5 J above the bottom. So the pump only needs to deliver that much energy, plus a suitable configuration, and I'm now asking how fast power arrives as the second joint's speed builds up.

I'm checking whether a sign(θ̇2) rule will really bring the tip above the target height, since the terminal condition only needs high-energy motion to clear height 1, and chaotic swinging at that energy should get there fairly quickly.

I'm weighing whether a torque sign that follows the second joint's velocity gives positive feedback that pumps energy into the system, much like negative damping. I'm also recalling that some published swing-up heuristics for this kind of Acrobot use the second joint's velocity as the switching signal.

I'm comparing sign(θ̇1) with sign(θ̇2) as pumping rules by looking at the two linear modes: for the fast mode, the input pushes against θ̇1 and θ̇2 moves with it, so sign(θ̇2) feeds that mode's energy in, while for the slow mode the relationship between the two velocities is different and I still need to check which rule helps there.

Comparing the two candidate pumping signs, I see that sign(θ̇2) feeds energy into both modes, while sign(θ̇1) would damp the fast mode, so I'm leaning toward a = sign(θ̇2) as the energy maximizer, with a possible refinement near the top.

I'm checking whether link2 could keep spinning while link1 stays low, which wouldn't lift the tip above height 1, so link1 has to come up too. Pushing a constant torque on the relative joint would also apply a steady reaction on link1 that holds it at an offset angle rather than letting the swing build.

I'm worried that a constant torque on the second joint just spins link2 while link1 stays low, so I'd need link1 to rise too. I'm recalling a gym heuristic that switches torque on the first joint's velocity, and I'm weighing whether gravity and Coriolis coupling could carry the motion between the links.

I'm testing whether torque following the first joint's velocity, a = sign(θ̇1), could pump energy into the slow mode, though that pumping looks weak and the same rule damps the fast mode.

I'm checking the modal amplitude growth for the fast mode, where the θ2 component grows faster than θ1 and the energy input per step depends on the joint's velocity.

I'm checking the sign conventions in the coupling terms, where the torque enters the second joint with a positive coefficient and the first joint with a negative one. I also recall that published Acrobot heuristics tend to be bang-bang, and that a swing-up approach based on energy shaping with feedback on the second joint is a possible alternative to explore.

I'm weighing a swing-up controller from the Spong 1995 approach, where the lower link's target angle follows the upper link's velocity through an arctan term, and the torque switches to track that target. With the torque capped at ±1, the controller ends up bang-bang. I'm also checking whether a DQN agent's typical score around -63 suggests the task is achievable within the episode length.

I'm checking whether sign(θ̇2) can actually spin link2 over the top, since the actuator torque is smaller than gravity on that link. I'm leaning toward thinking energy buildup will get there eventually, but I'm still unsure how long it takes, since power input is |θ̇2| and I need roughly 24.5 J.

I'm estimating how long the energy buildup takes: integrating the growth gives about 24.5 J by roughly 46 steps, and with some nonlinear softening it should land around 50 to 70 steps. Still, the energy needed might be more than the bare 24.5 J if the motion is mostly spinning in link2, so I'm checking whether pumping continues to grow the energy past that point within the 100-step budget.

Now I'm checking whether sign(θ̇1) also helps by computing the power it delivers to the slow mode, where θ̇2 moves in step with θ̇1, so the input stays positive.

Now I'm working out the energy of the slow mode, which comes to about 42.6 times the amplitude squared, and the average power gives a growth rate of roughly 0.039 per step.

Now I'm checking the slow mode's energy against the fast mode's: the slow mode builds energy only quadratically and reaches about 24.5 J near step 97, which is too slow. The fast mode's energy grows as 0.29t², so it's the one that matters, and sign(θ̇2) mainly pumps that mode.

I'm checking the fast mode's growth: θ1 amplitude rises at about 0.18 rad/s, so around 1.8 rad by t=10 s, with θ2 near 3.2 rad. Tracking the absolute angle of link2 through φ = θ1+θ2 shows the two links pointing in opposite directions, and plugging those values into the tip height formula gives only about 0.06, which is well short of 1.

I'm weighing a mixed rule, a = sign(k1·θ̇1 + c·θ̇2), to pump both modes at once, and I recall a possible hand-coded heuristic that switches on the second joint's velocity, though I'm not sure of its exact form.

I'm checking which of the two signs, k1 or the second-joint term, actually drives the pumping: for the slow mode the combined velocity needs k1 above -2.79, and for the fast mode it needs k1 below 1.79, so any value in that range pumps both modes in the linear regime. The balance between them shifts with k1 and gets messy once both modes are active, and since the near-bottom motion is roughly linear but the decisive swing-up is nonlinear, I can't settle the right weighting without simulating it.

I'm trying to recall a heuristic that switches torque on the second joint's velocity, and I'm thinking about how large swings could make the Coriolis terms dominate.

I'm working through the energy argument for sign(θ̇2): since its power input is never negative, energy rises steadily, and at around 15 seconds it should be well past the 24.5 J needed, so the open question is just whether the tip clears the goal within 100 steps.

Now I'm turning to the sign(θ̇2) case, where the second joint keeps spinning in one direction, so the torque stays constant and energy keeps climbing. The Coriolis and centrifugal terms on the first link then oscillate at the frequency of θ̇2, which is a forced swing that could carry the tip higher. I'm also wondering whether a hand-tuned rule might beat a full swing-up controller, since the torque limit of ±1 is far too small to make the energy-shaping approach meaningful here.

I'm trying to recall published interpretable policies for Acrobot, such as symbolic or tree-based ones that switch the torque sign on a joint velocity, but I can't pin down the exact form.

I'm considering a pumping rule built from a mix of the two joint velocities, sign(θ̇2 + kθ̇1), with k around 1, since that should push both the slow and fast modes in the right direction. I'm also thinking about whether the energy can redistribute through chaotic motion even if one mode dominates at first.

I'm weighing whether the sign of θ̇2 is a good pumping rule, and wondering if mixing in θ̇1 with a small coefficient helps or just muddies things. I'm also trying to recall whether a simple observation-based rule has been reported to do well on Acrobot.

I'm leaning toward a sign(θ̇2)-based rule, possibly recalled from LLM-generated heuristics, and I'm wondering whether it's torque on the second joint or the first. Starting from near rest, I'm checking how a constant torque of +1 shifts the quasi-static equilibrium: solving the 2×2 system for θ1 and θ2 under a = +1.

Now I'm working out the static deflection with a = +1: solving the 2×2 system gives θ1 ≈ -0.07 and θ2 ≈ 0.27. Each half-swing in the fast mode should add roughly 0.18 to the amplitude, since the modal static deflection is about 0.1 and the half period is about 1.1 s.

Now I'm checking the rough amplitudes: after about 5 s the fast-mode swing reaches θ1 near 0.9 and θ2 near 1.6, and by 8 s θ2 is around 2.6, close enough to π that the links start folding and the motion should turn chaotic. I'm comparing this with the trace, where the constant torque leaves θ2 near the 0.27 rad static deflection on average, which fits.

Checking the static deflection against the trace confirms the model: θ2 sits near 0.27 and θ1 near -0.1. Next I'm weighing whether a pure sign(θ̇2) rule is enough or whether mixing in θ̇1 helps, with the risk that a constant torque could lock link2 into one-directional spinning.

I'm considering how a spinning second joint would keep pumping energy, with the centrifugal term on link1 becoming large enough to throw the tip past the goal. I'm also weighing sign(θ̇1) as an alternative, which would damp the fast mode while pumping the slow mode only gradually.

I'm settling on sign(θ̇2) as the pumping rule, since its energy input never goes negative and the policy should keep the energy rising. I'm also noting that the 0.2 s action hold can let θ̇2 flip sign mid-step, which would cost a little energy at high oscillation frequency.

I'm considering a phase-lead refinement, where the sign comes from a predicted velocity, θ̇2 plus a small multiple of the angle terms, to offset the 0.2 s hold lag.

I'm weighing whether a small phase-lead term, adding the sine of the joint angles to the second joint's velocity, would offset the 0.2 s action hold and keep the energy rising.

I'm settling on a lead term for the sign rule, roughly θ̇2 plus a small correction from the joint angles, since the action is held for 0.1 s and the sign should reflect where the velocity is heading. I'm leaning toward modest coefficients around 0.4 and -0.45 for the sine terms, though I'm unsure how well the gravity-only approximation holds at large angles. I'm still inclined to drop the lead and use pure θ̇2 if it seems likely to cause surprises, but it matters most near velocity reversals.

I'm now turning the lead term into the actual decision rule, which means encoding the sign of the combined velocity and position terms into the network's action logits so action 2 fires when that value is positive and action 0 when it's negative, with action 1 never chosen.

I'm setting the first hidden unit to a saturating tanh of the combined lead term, with weights of 5 on the second joint velocity and roughly 2.4 and -2.65 on the sine terms, then routing it through a second layer with gain 3 so the output saturates cleanly.

Setting the output layer so the sign of the combined lead term picks action 2 or action 0, with action 1 never chosen.

Setting the second-layer weights to zero for the other hidden units is the tedious part, since that's 63 separate entries. Another option is to make the first-layer gain large so the rest of the sum stops mattering, but the leftover terms could still swamp it near zero. Writing out the zeroing explicitly is the safer route.

Setting the weights for the first hidden unit so that its sign follows the combined lead term, with the remaining entries in that column zeroed out.

Setting the remaining third-layer weights to zero, one row at a time, so that only the first hidden output decides between actions 0 and 2.

I'm checking the sign of the lead term against the linearized gravity dynamics, which looks right, and I'm noting that the nonlinear Coriolis contributions at high speed are left out, which should be acceptable since the lead is only a small correction.

I'm reconsidering whether mixing in the θ̇1 velocity would pump the slow mode more strongly, since link one has to rise for the swing-up. In the linear regime both modes get pumped anyway, so I'm keeping the pure energy rule with the lead term.

Now I'm checking whether the trace really backs up "always" here, since it shows 500 out of 500 steps choosing the same action, which seems to confirm it.

