I'm working out a policy for Acrobot that can solve the task within 100 steps. One simple option I recall is to apply torque in the direction of the first joint's angular velocity, so I'm weighing that energy-pumping heuristic against other candidates.

I'm weighing whether torque on the second joint, signed by its angular velocity, would pump energy more directly, though I suspect it would just spin the lower link without reliably lifting the tip above the threshold. I also recall reports that the sign of the first joint's velocity gives a decent average return, which makes it a more tempting baseline to compare against.

I'm reasoning through physics again: torque on the second joint only pumps energy when it matches that joint's velocity, and the observed velocities of the two links often have opposite signs, so a policy keyed to the first joint's sign might actually drain energy rather than add it.

I'm checking a cleaner heuristic for Acrobot and working through the linearized dynamics near the bottom, with the inertia terms and the mass and length parameters, to see whether the second joint's motion has a usable sign.

I'm working through the linearized second-joint equation now, with the coupling terms and the denominator coming out to roughly 0.57.

Working through the linearized equations for the second joint's acceleration, the coupling between the two angles comes out to a dependence on both the first and second joint angles, with the action entering directly. I'm now expressing the first joint's acceleration in terms of the same terms, dividing through by the inertia factor.

Now I'm working through how the first joint's acceleration depends on the torque and the angles, getting a negative coefficient on the torque. I'm wondering whether a sign-of-velocity rule on the first joint would just decelerate it, since the energy input depends on the second joint's velocity instead.

I'm now solving the linearized system for its eigenvalues and eigenvectors: one slow mode where the two angles move together, and one fast mode where they move in opposite directions.

I'm checking the sign pattern again: the two joint velocities often move in opposite directions, which matches the fast mode in the linearization. Pumping energy through the second joint's velocity looks like the greedy option, but I'm wondering whether it would just lift the tip too little, so I'm working out the potential energy needed to raise the tip by about three units from the bottom.

I'm leaning toward sign(dθ1) as a policy, since in the slow mode the two joint velocities share a sign, so pushing with the first joint's velocity would also pump the second joint's energy.

I'm noting that sign(dθ1) would pump the slow swing mode and damp the fast mode, which favors a large coordinated swing. Sign(dθ2) seems to pump both modes, though I'm unsure which pumps the fast mode more. I'm wondering whether the nonlinear regime changes this, and I'm leaning toward sign(dθ1) with a simulation check, though I'm not confident about the expected return.

I'm estimating how fast energy accumulates in the slow swing mode, using the average torque-power term and the mode amplitudes.

I'm estimating the growth rate of the slow swing mode, putting its energy at about 42.5 times the amplitude squared, and finding the rate is only around 0.039 rad/s.

I'm working out the potential energy at a goal configuration, where the tip rises above the threshold, and I'm trying to minimize that energy under the constraint on the two angles.

I'm finishing the potential-energy bound: the goal configuration needs about 24.5 units of energy added to the swing, and I'm checking whether the linear growth estimate of about 27 at 100 steps covers that. Then I'm noting that energy pumping rate depends on amplitude, so the growth is closer to quadratic in time than linear.

I'm now checking whether pumping on the second joint's velocity, the bang-bang energy-optimal choice, reaches the needed energy in about 100 steps, since the linear estimate lands right at the limit. I'm also wondering whether using the fast mode as well would add enough power to make the heuristic workable.

Now I'm comparing the fast mode's energy pumping rate against the slow swing mode's, and the fast mode looks to grow at about 0.54 per second.

I'm checking whether pumping the fast mode would add energy faster, since its energy grows about twice as quickly per unit of energy. But the fast mode mostly moves the lower link against the upper one, so the tip stays low and that energy seems wasted unless it can be transferred into the slow swing.

I'm going to test the sign(dθ1) pumping rule against the slow and fast modes, checking whether a rough simulation of the nonlinear system is worth the effort or whether a quick estimate is enough.

I'm estimating how long the linear energy-pumping estimate takes to reach the needed energy, landing near 97 steps, and I suspect nonlinearity and step discretization push that higher. I'm also comparing against the stronger performance that RL agents reach, which suggests mixing in the fast mode might help, and I'm considering sign(dθ2) as a policy that pumps both modes.

I'm weighing whether pumping on the second joint's velocity, signed, would grow both modes together, and which mode would gain energy faster. I'm also recalling a simple sign-based rule from the Acrobot literature and wondering whether it would hold up in the nonlinear regime.

I'm recalling a hand-crafted Acrobot policy from a GitHub gym example, where the action depends on the sign of the first joint's angular velocity. I also remember Spong's energy-based swing-up, which sets a desired relative angle for the second joint proportional to arctan of the first joint's velocity, so the lower link folds in the direction it's already moving.

I'm comparing a tracking-style controller that sets a desired second-joint angle from the first joint's velocity against a simple bang-bang rule, since with torque limited to 1 Nm against gravity torques around 5, this is mostly a resonance-pumping problem. I'm also checking how the sign(dθ1) rule behaves in the linear model, with the forcing applied on the second joint.

I'm checking how the sign(dθ1) rule drives the two modes: the slow mode gets a small forcing, while the fast mode gets a much stronger one, but feedback on the fast mode's velocity tends to damp it.

I'm checking how the forced response of the fast mode comes out under the square-wave torque from the slow mode, since the fast mode has a natural frequency well away from the forcing harmonics and its response amplitude comes out to roughly 1.02.

I'm working through the fast-mode forced response, which comes out to about 0.23 rad, and the slow mode's growth rate at resonance, roughly 0.039 rad/s. Pumping the slow mode alone looks too slow, so I'm turning to whether pumping the fast mode could speed things up.

Now I'm checking whether sign(dθ2) pumps the fast mode, since the forcing there would point opposite to its velocity and the energy should build up quickly.

I'm working out how the pumping rule behaves on the two modes: sign(dθ2) feeds the fast mode and the slow mode alike, but the fast mode's dθ2 amplitude is close to the slow one's while its energy is much smaller. So whichever mode dominates the sign of dθ2 would take most of the pumping, and I'm checking how that split plays out.

I'm working out the fast-mode response now: after about 5 seconds the amplitude reaches roughly 0.9, which means θ2 swings around 1.6 rad and θ1 about 0.9 rad in the opposite direction. That's where the nonlinear effects start to dominate, and I'm checking how link1 behaves in that swing.

I'm considering a known heuristic where the action follows the sign of the second joint's velocity, and I'm checking the tip height it would produce: with the first link at a large angle and the second folding back, the tip only clears the threshold once the first link swings well past a right angle. That means the zigzag motion needs large amplitude in the fast mode, so the energy demand is high, and I expect nonlinear coupling to change the picture. I also have a vague recollection of a short hand-written heuristic for this, though I can't recall its exact form.

I'm thinking about Spong's swing-up law, where the second joint's target angle follows the arctangent of the first joint's velocity, which suggests a sign(dθ1) torque. With torque limited to 1 Nm, this is a slow resonance-pumping problem, so I'm checking whether that rule pumps energy fast enough.

Checking the modal forcing again: the slow mode gets about 0.116 per unit torque, so joint torque barely moves it. I'm wondering whether nonlinear effects at larger amplitude change the θ2/θ1 ratio enough to matter, and whether RL's 12-16 seconds implies the fast mode or nonlinear coupling is doing the work.

I'm testing a combined rule, a = sign(dθ1 + k·dθ2), and checking which values of k would pump both modes in the right direction. Pumping the fast mode needs k above about 0.56, and the slow mode stays pumped as long as k is above about -0.36. I'm also considering a mix with c near 1 as a candidate.

Weighing the mixed rule a = sign(dθ2 + c·dθ1), I'm checking whether pure sign(dθ2) is the energy-greedy choice, since its instantaneous power is |dθ2|. I'm also wondering whether greedy energy pumping tends to make link2 spin while link1 stays near the bottom.

Spinning link2 would keep the torque constant and energy climbing, though link1 would get jerked around by the reaction. I'm not sure how long that takes to lift the tip above the threshold, but with that much injected energy it probably gets there eventually.

I'm weighing a simple heuristic where the action follows the sign of the second angular velocity, which might be a known solution, but I can't pin down its exact form. Rather than rely on that half-remembered snippet, I'll design a policy and roughly simulate how it behaves.

Now I'm comparing the tip height for the slow mode at a few amplitudes, since energy in that mode seems to lift the tip more efficiently than the fast mode does.

I'm weighing whether the greedy sign(dθ2) rule is a reasonable bet, since it pumps energy fastest but might let fast-mode dominance take over. I'm checking how the slow-mode tip height looks at moderate amplitudes, which still falls short of the threshold in the linear picture.

I'm reasoning that the fast-mode energy should build quickly under sign(dθ2), with the system becoming highly nonlinear and likely crossing the tip threshold within about 8-10 seconds. I also note that starting from near-zero velocities is fine, since sign(dθ2) still gives a nonzero push. I'm vaguely recalling a short Reddit-style snippet for Acrobot, but I can't reconstruct it reliably.

I'm going to sanity-check the sign(dθ2) rule in the linear regime, looking at whether it actually pumps energy in discrete time given the 0.2 s step and the fast mode's period. A short decision delay should only add a small phase lag, so the pumping should still hold. I'm also considering a hybrid that blends in dθ1.

Now I'm checking whether the energy-greedy sign(dθ2) rule could get the tip over the threshold: fast-mode pumping looks roughly twice as quick as the slow mode, which would put the total energy near what's needed within about 90 steps even at half efficiency. The open question is whether the tip actually clears the height once enough energy is in, and I'm leaning toward yes because the energy keeps climbing past that point.

I'm weighing whether adding a share of the first joint's velocity to the sign rule, around half weight, would still pump both modes in the right direction while biasing toward the slow mode that lifts the tip.

I'm leaning toward a = sign(dθ2), possibly with a small dθ1 term to bias the policy, though I'm unsure whether that extra term actually helps.

I'm worried that pure sign(dθ2) pumping could trap the system: link2 might keep spinning in one direction, with its oscillating reaction barely lifting link1 and the tip staying below the threshold. Whether spin actually happens is still unclear to me.

I'm noticing that pumping the fast mode could make link2 flip over before link1 gets high, so I'm considering adding a dθ1 term to favor the slow mode. I'm also wondering whether a slower slow-mode pump might still work once the amplitude grows, since my linear estimate may be too pessimistic.

I'm checking whether the slow-mode pumping rate, around 0.256 per second, is enough given the energy needed, and how that compares with the roughly 12-second RL solutions that seem to rely on the fast mode and nonlinear energy transfer. I'm also noting that reaching the goal doesn't require the system to be at rest, only for the tip to pass the threshold at some point.

I'm considering an intermediate rule, a = sign(dθ2 + c·dθ1) with c around 1, to see how it splits pumping between the two modes. The switching signal would be dominated by the slow mode when both are present, so the fast-mode pumping gets weaker but doesn't disappear.

I'm weighing whether the sign(dθ2) rule could trap the system, with link2 spinning under constant torque so that its reaction keeps link1 low, and I'm checking whether that coupling actually prevents the tip from rising.

I'm considering whether spinning link2 under constant torque could pull link1 into resonance through the centrifugal coupling, which might set off chaotic motion that lifts the tip. The energy keeps climbing with the spin, so I'm checking how quickly that injection happens before the velocity cap on the second joint comes into play.

I'm also recalling a few possible sources for a simple Acrobot heuristic, like a GitHub snippet or a benchmark paper. I can't verify any of them, though, so I'd rather run a rough simulation to check whether a candidate rule actually reaches the goal.

Working through a rough linear estimate of the fast mode: if it keeps growing at about 0.18 rad/s, after 5 seconds the second joint swings around 92° and the first joint around 52°. By 8 seconds the first joint could be near 80°, so the pumping looks fast enough to matter, though the linear numbers will stop being reliable once the swings get that large.

I'm estimating that the sign(dθ2) rule could get the tip over the threshold in roughly 10–20 seconds, since the fast mode keeps building energy. I'm also checking whether a trained network's weights might offer a better pattern to copy, though its output looks stuck on a single action.

I'm checking why the trained network always outputs action 2: the output bias and the second-layer weights seem to push logit2 above logit0 no matter the state. Without the hidden activations I can't pin down the exact cause, so I'll describe the failure qualitatively as a constant push toward one torque direction that never pumps energy, and build the policy from scratch instead of trying to repair the network.

I'm now considering a different fix: rebuilding the network's output so a single hidden unit, driven by the sign-like signal from the joint velocities, decides the torque, and zeroing out the remaining output rows.

I'm setting up the first hidden unit as a steep tanh of the sign-like signal dθ2 + c·dθ1, with the weight on dθ1 scaled by c, and I'm zeroing out the other entries in that column.

I'm going to zero out the other rows in the second hidden layer's first column so only one unit drives the decision, and I'll set the gain on the joint-velocity signal to 10.

Picking the gain on the velocity signal matters less than the sign, since only the sign of the logits decides the action, so I'm settling on a steep k=20 and leaving the c weighting open for now.

I'm testing whether pumping only the fast mode makes link2 flip over before the tip reaches the threshold, and I'm considering estimating the energy against configuration to check that.

I'm checking the fast-mode case: link2 would have to flip relative to link1 to get the tip above the threshold, so the fast mode alone probably won't get there without nonlinear effects. I'm also considering whether a coefficient c above about 1.8 would shift the pumping toward the slow mode, where link1 at about 47° could lift the tip.

I'm weighing whether a decision-tree view of trained Acrobot policies would suggest a split on dθ2 that I could copy.

I'm recalling that an interpretable-RL result suggested a shallow tree splitting on the second joint's angular velocity performs close to expert levels on Acrobot. That would make sign(dθ2) the energy-greedy rule I've been considering, though I'm not sure it would reliably finish within 100 steps.

I'm weighing whether a small dθ1 term would help, but I'm not sure, so I'm considering a crude simulation of the sign(dθ2) rule with the full nonlinear dynamics to see how it trends. Doing that mentally is error-prone, so I'm also recalling a known result about Spong-style energy pumping as a cross-check.

I'm recalling that the energy-based swing-up controllers for the Acrobot, like Xin and Kaneda's, use torque proportional to the second joint's velocity scaled by the gap from target energy, which reduces to a sign-like rule when the energy is below target. Their analysis suggests this converges toward a homoclinic orbit, though it needs a small position term to keep the second joint away from singular stationary points.

I'm reconsidering the energy-based controller from Xin and Kaneda, where the kP θ2 and kD dθ2 terms pull link2 back toward the vertical, so a sign-of-dθ2 rule may need a spring term to keep it from wandering. A term like dθ2 − λθ2 would leave average energy unchanged but weaken pumping when θ2 is large. I still need to work out what the policy should do once the energy passes the target.

I'm noting that a pure sign(dθ2) rule keeps pushing in one direction even after link2 flips over, so the torque never reverses and the spin keeps accelerating. A sin θ2 term in the switching function might stop that, though I'd need to check whether it still pushes the right way once θ2 passes π.

I'm weighing a version that adds a sin θ2 term to the switching rule, and I'm deciding whether to include a small dθ1 coefficient, but there are too many unknowns, so I'll keep it simple and lean toward the plain energy-greedy rule.

I'm weighing a small dθ1 coefficient of 0.5 inside the sign rule, since it would only cost energy in the rare cases where the two terms disagree, though it might also hurt near the top of the swing.

I'm weighing a "gymnast" intuition for the swing, where the legs bend and extend at the extremes, but that doesn't reduce cleanly to a sign rule. I'm going to stick with the energy-based idea and consider a small dθ1 weighting, c = 0.5, to see whether it changes early pumping. I'm also recalling a reported score for the sign(dθ2) rule, but I'm not confident in that number.

I'm weighing whether to add a small dθ1 term to the sign rule, and I'm thinking about compensating for the roughly 0.1 s average lag from holding each decision, since adding dθ1 alone wouldn't fix that.

I'm working out a predictive version of the switching term: adding a 0.1-second lookahead on the joint velocity, which gives roughly dθ2 + 0.48 sinθ1 − 0.53 sinθ2. That also amounts to a spring-like sinθ2 term, which may help keep link2 from flipping.

I'm leaning toward keeping the switching rule simple with s = dθ2, but I'm considering adding half-weight sine terms on θ1 and θ2 to offset the lag, since those roughly match the gravity contribution even though the nonlinear coefficients won't match exactly.

I'm settling on a lag-compensated switching rule, sign(dθ2 + 0.45·sinθ1 − 0.5·sinθ2), since the energy gained over each hold interval depends on the velocity at its midpoint. Picking the action has a small self-effect too, roughly 0.18a on that midpoint velocity, so the choice only really matters when the predicted velocity is close to zero.

I'm checking whether the lag-compensated rule holds up from the initial state, where the angles and velocities are near zero, so the switching term is roughly 0.45θ1 − 0.5θ2 plus the velocity. I'm also asking whether greedy one-step energy maximization is a sound overall strategy, since it resembles the Xin–Kaneda approach, though the link2 flip and spin risk remains open.

I'm checking the sign of the θ1 coefficient in the second joint's acceleration, and it looks positive when link1 is displaced, so the predictive term pushes the right way.

Now I'm checking the sign of the θ1 term in the predicted velocity, using the 0.1-second lag estimate for the halfway point. Next I'm setting up the first-layer weights for the network.

Still setting up the network weights...

Now I'm setting the weights of the first layer so the switching term is applied, and then I'm writing the second and third layers so the policy always pushes in the direction of the sign.

I'm checking why the network keeps outputting the same action: the output-layer bias favors pushing with constant positive torque, and the hidden units barely shift with the state, so the sign never flips.

