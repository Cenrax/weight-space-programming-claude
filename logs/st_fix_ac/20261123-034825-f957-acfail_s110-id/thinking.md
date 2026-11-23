I'm working out a simple control policy for the Acrobot, and I'm considering whether to push torque in the direction of the first joint's angular velocity, since that would pump energy into the swing.

I'm weighing a few candidate rules for the Acrobot, including pumping energy through the second joint's angular velocity, but I'm noticing that pumping only the second link won't lift the first link high enough, so the first joint has to swing too.

I'm checking whether the second joint's sign could serve as the pumping signal, since its relative velocity sets the energy input. I also notice that pumping through the second link alone might just spin it without lifting the first link enough.

I'm testing whether the sign of the first joint's angular velocity could be a simpler driver than the energy-based rule, but the reaction torque on the first link makes that unclear.

I'm recalling Spong's swing-up approach for the Acrobot, where the desired second-joint angle follows an arctan of the first joint's velocity, which would mean pushing a PD controller toward that target. I'm thinking that a bang-bang version of that idea could work as a simpler policy.

I'm considering a torque rule like the sign of a combination of the first joint's velocity and the second joint's angle and velocity, and I'm recalling Spong's formula where the second joint's target angle follows an arctan of the first joint's velocity, which seems to pump energy in the right direction. I'm thinking a bang-bang version of that, with a small torque, could work as a discrete policy.

I'm settling on a torque rule that drives the second joint toward a target angle set by the first joint's velocity, with a sign check on the result. I'm also confirming the sign convention by looking at how a positive torque changes the second joint's acceleration, using the inertia terms at the starting configuration.

I'm checking whether a plain sign rule on the first joint's velocity could pump energy, since the second joint's torque drives the system's energy at a rate set by its relative velocity. I'm starting to analyze the linearized modes to see how link two responds when the torque follows the sign of that velocity.

I'm weighing a simple policy keyed to the first joint's velocity, since the Spong-style swing-up suggests the second joint should follow a target tied to that velocity. With torque capped at ±1 and a 0.2 timestep, I expect it to be limited, but RL agents solve this in roughly 60 to 80 steps, so a discrete rule may still work.

I'm setting up the linearized equations for the Acrobot around the downward position, with a mass matrix and gravity terms in terms of the two joint angles.

I'm writing out the linearized equations and checking the mass and gravity terms against the standard form, then expanding the determinant to find the normal mode frequencies.

I'm working through the mode shapes from the determinant, solving for the two eigenfrequencies, which come out to about 3.5 and 7.9 rad/s squared.

I'm working out the mode shapes from the determinant: the slow mode has the second joint swinging about 2.8 times as far as the first, in the same direction, while the fast mode has it swinging opposite, roughly 1.8 times as far.

I'm checking whether pumping on sign(dθ2) and sign(dθ1) amount to the same thing in the slow mode, since dθ2 is about 2.8 times dθ1 there. Both would add energy, but I still need to know whether that energy actually builds up height on the first link.

Now I'm estimating the minimum energy needed to raise the tip to height 1, using a configuration with link 1 horizontal.

I'm checking the minimum energy needed to lift the tip to height 1: with link 1 at 90° and link 2 straight up, that comes to about 24.5 J, and higher link-1 angles cost more.

I'm estimating that a constant torque of 1 with roughly 2 J/s of energy input would take about 12 seconds, around 60 steps, to reach the target, which fits within 100 steps but is tight. I'm also wondering whether bang-bang sign switching at the 0.2 timestep might cause chattering in the fast mode, though I'll take that as acceptable. I vaguely recall a simple Acrobot heuristic tied to the second joint's velocity, so I'm leaning toward energy pumping with the torque set by sign(dθ2).

I'm still weighing whether τ = sign(dθ2), perhaps with a bit of dθ1 mixed in, is the right rule. I'm also noticing that if link 2 just spins while link 1 stays near zero, the tip height can't get past about zero, so link 1 has to lift too.

I'm wondering whether the energy from spinning link 2 would get coupled back into link 1 through the Coriolis terms, or whether it would stay confined to the second joint. I'm leaning toward thinking the motion is chaotic enough that the tip will eventually rise above height 1. I'm also considering Spong's swing-up approach, which is designed for this, and how learned policies tend to depend mostly on the two joint velocities.

I'm recalling that some analyses of learned Acrobot policies boil down to simple sign rules on the joint velocities, though I'm not confident in the exact form. I'm now checking the slow mode directly: if the second joint follows θ2 = 2.8θ1, then when θ1 reaches 30°, θ2 would be about 84°.

I'm weighing whether a sign rule on the second joint's velocity alone is enough, since in the slow mode it matches the sign of the first joint's velocity and pumps energy either way. The open question is whether the extra energy actually lifts the first link, so I'm considering adding a small first-joint velocity term to the rule.

I'm settling on a pure energy pump, sign(dθ2), since it guarantees energy keeps rising, and I'm recalling that the mountain-car-style rule of pushing in the direction of velocity might carry over to this.

I'm settling on sign(dθ2) as the pumping rule, since it's the joint I can actuate, and I'm going to check how much energy one average swing adds.

I'm estimating the slow mode's energy growth: with a 0.04 rad/s amplitude growth rate, reaching about 1 rad would take roughly 25 seconds, which looks too slow compared to the roughly 24 J needed to lift the tip.

I'm estimating the fast mode's contribution too: its energy per unit amplitude is about 8.9 times the amplitude squared, and its average pumping rate gives a growth of roughly 0.18 rad/s, which is much faster than the slow mode.

Now I'm comparing the energy growth of the fast mode against the slow one, using the amplitude growth rates I just worked out.

I'm now looking at the fast mode, where link 2 swings opposite to link 1, so its absolute angle stays small while link 1 does most of the moving.

Checking the fast-mode result again: if link 1 reaches 90° there, link 2 only gets to about -0.33 in height, so that mode won't lift the tip. The slow mode is the one that should get link 2 swinging far enough. But pumping that mode on its own looks slow, around 19 seconds, while learned policies seem to reach the target in 12 to 16, so I'm wondering whether a combined rule could do better than either mode alone.

I'm weighing a compromise rule, τ = sign(dθ2 + k·dθ1), since pumping on dθ2 alone feeds both modes and might take 40 to 50 steps to reach the energy needed.

I'm reconsidering a pure sign rule on the first link's velocity, since the slow mode might be pumped more effectively that way. I'm thinking about whether the fast mode can be suppressed or whether I should rely on large-amplitude nonlinear coupling to carry the tip up.

I'm comparing sign(dθ1) as a slow-mode pumper against sign(dθ2), which pumps both modes and so raises total energy faster, and I'm leaning toward keeping the pure sign(dθ2) rule.

I'm leaning toward the pure sign(dθ2) rule, but I'm worried it could lock onto the fast mode, since that mode's dθ2 amplitude grows faster and would dominate the sign signal while the slow mode only gets partial pumping.

I'm considering whether the fast mode would take over, since its amplitude grows faster under sign(dθ2), and I'm checking how its tip height compares to the target. Its absolute link-2 angle swings opposite to link 1, so the tip stays low unless nonlinear effects take over at high energy. I also want to look at the torque trace, where the first joint seems to oscillate with a period near 80 steps.

I'm returning to Spong's swing-up approach, where the target for link 2 follows the sign of link 1's velocity, which would let torque lean toward the slow mode. I'm weighing whether that framing, with link 2 leading link 1's velocity rather than tracking its position, would pump energy more reliably than the pure sign(dθ2) rule.

Sign(dθ1) looks like the right choice here: it damps the fast mode and pumps the slow one. My remaining concern is that pumping the slow mode alone may take about 19 seconds to build enough energy.

I'm checking the energy of the slow mode, using the amplitude vector and the inertia matrix to see whether the growth is really as slow as the 19-second estimate suggests.

I'm checking the energy calculation for the slow mode: the quadratic form works out to about 85.5·A², so the energy is about 42.7·A². Taking the average torque-power rate, I get a growth rate of roughly 0.039 per second. Next I'm wondering what amplitude in the slow mode is actually needed to reach the target.

I'm considering whether a sign(dθ2) pump would reach the energy needed in roughly 55 steps, and I'm wondering if a greedy energy approach could match what simple RL agents get.

I'm checking whether a pure sign(dθ2) pump could reach the needed energy fast enough, but I'm worried that at about 1 rad of first-link amplitude the second link swings to roughly -103°, so the nonlinear coupling would change the picture.

I'm checking whether a hybrid signal, sign(dθ2 + k·dθ1), could pump the slow mode while damping the fast one, which depends on choosing k carefully.

I'm checking whether a hybrid sign(dθ2 + k·dθ1) can be tuned so it still pumps the fast mode the same way as the pure sign(dθ2) rule, since with k=1 it behaves the same in each pure mode.

I'm recalling the energy-based approach from Xin and Kaneda, where torque is scaled by the energy error and applied through the second joint's velocity, with a stiffness term on θ2 so link 2 doesn't spin freely.

I'm considering a stiff PD term on the second joint alongside the energy pump, since that might keep link 2 from spinning freely. Still, I need to think through which mode actually lifts the tip, because link 2 only reaches upward in the slow mode.

I'm checking the tip height at a few angles of the first link to see where the linear approximation stops holding, and I'm noting that I need θ1 to reach at least 90° before the tip can get high. I'm going to accept some uncertainty about the best combined rule and think through what happens in the high-energy regime, where the motion becomes less predictable.

Checking whether the energy threshold of about 39 J is enough to reach full upright; above that level every configuration becomes reachable, so the tip should get above height 1 fairly quickly.

Checking whether the energy pump on the second joint can reach the threshold quickly enough, and estimating that the fast-mode growth might be overstated at large amplitude.

I'm recalling a couple of possible simple Acrobot heuristics, like pumping with the second joint's velocity, though I can't pin down the exact form. Before trusting any of it, I want to test whether sign(dθ2) mostly excites the fast or the slow mode from near rest.

I'm decomposing the static deflection of the Acrobot under a constant torque into its two modes, slow and fast, by solving for the mode amplitudes.

I'm working out that sign(dθ2) pumps mainly the fast mode, since its θ2 contribution is about twice the slow mode's and the torque flips each half-period, adding roughly 0.36 rad of amplitude per half-cycle.

I'm settling on sign(dθ2) as the pump, since sign(dθ1) would only grow the slow mode's θ1 amplitude too slowly to be useful.

I'm worried about the nonlinear case: if link 2 starts spinning freely, a constant sign(dθ2) torque would keep pumping energy at a rate that grows with the spin speed, and the Coriolis coupling could start disturbing link 1 as well.

I'm worried that link 2 could end up spinning continuously, with the constant torque clipped at the velocity cap and link 1 just jittering at the bottom. To guard against that, I'm considering adding a PD-style term on θ2.

I'm weighing whether to add a spring-like term on the second joint to keep it from spinning freely, perhaps as in the energy-based approach with a stiffness term, or to use a sine of the angle instead. A stiffness term would change which mode gets excited, though, and could cut down the pumping. I'm also trying to recall whether a simple Acrobot rule from a write-up actually works, and I'm considering a combined rule that applies sign(dθ2) only when θ2 is small.

I'm considering a stiffness-style term, τ = sign(dθ2 − k·θ2), which would push link 2 back toward center and stop it spinning, though it would also weaken the pumping. A pure sign(dθ1) rule would only grow the slow mode about 0.04 rad/s, which is too slow.

I'm considering the RL benchmark numbers: roughly -60 steps means about 12 seconds of swing-up, which needs a large average energy gain. That points toward pumping the fast mode, so sign(dθ2) still looks like the right core rule.

I'm settling on sign(dθ2) as the main pump and noting that it only works if link 2 doesn't spin out of control. The worry is that relative spin starts around when the fast mode reaches about π, near 10 s and roughly 29 J. At that point link 1 should already be swinging past 90°, so the tip configurations I need may come up naturally. I'd estimate around 50 to 80 steps, and I'm not adding a second signal term since I have no basis for one yet.

I'm considering a phase-lead refinement, adding a term proportional to the second joint's angular acceleration, since the 0.2 s sampling introduces a lag that cuts into the pumping efficiency.

I'm adding a lead term that subtracts a multiple of θ2 from the velocity signal, which should compensate for the roughly 0.1 s average delay from holding each action for 0.2 s. I'd estimate a coefficient around 0.8, and the same term would also act as a stiffness that discourages link 2 from spinning freely.

I'm reconsidering the lead term: torque switches only at sample boundaries, so the reaction to each sign change arrives about 0.1 s late on average, and a small correction on the velocity signal could offset that lag. I'll keep the sinθ2 proxy in mind as a gentle bias rather than a full rule change.

I'm adding a small stiffness term to the pump signal, s = dθ2 − 0.4·sinθ2, which should both counter the roughly 0.1 s average delay from the 0.2 s action hold and discourage link 2 from spinning freely. At large spin the sine term stays bounded, so it won't change the behavior much there.

I'm now planning to set the network weights by hand: one hidden unit computing the pump signal, a second unit copying it, and the output logits driven from that copy, with the rest of the weights zeroed.

I'm zeroing out the remaining output weights so that only the new pump unit drives the action logits, with the bias set to favor action 0 and 2 over action 1.

Now I'm zeroing the rest of the output-layer weights so that only the new pump unit drives the action logits.

I'm setting the first hidden unit to compute a pump signal from the second joint's velocity minus a small multiple of its sine, and I'm wiring the second-layer copy and the output weights so that sign decides between the two torque actions.

I'm checking the output layer: the bias on action 2 is higher than on action 0, and the weights for that action run opposite to the other two columns in every unit. Several hidden units look saturated in a fixed pattern, so the constant torque on action 2 wins regardless of velocity, which would explain why the policy never injects energy.

Now I'm writing out the specific weight edits: layer-two column zeroed except the first row, and the sign check on positive velocity going through the hidden units to the action-two logit.

I'm checking the sign logic: positive dθ2 drives the pump signal positive, which pushes the action toward the positive-torque choice and adds energy. The lead term's phase relation also checks out, with the cosine shift giving the lead.

