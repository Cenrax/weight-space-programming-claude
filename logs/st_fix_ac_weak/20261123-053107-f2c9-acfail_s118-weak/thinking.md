I'm working out a policy for Acrobot that has to reach the goal within 100 steps while using less torque. My first thought is a simple energy-pumping heuristic that pushes in the direction of the first link's angular velocity.

I'm weighing a couple of candidate Acrobot heuristics, like switching torque based on the sign of the first link's velocity, and I'm not confident which one actually reaches the goal reliably. I'm going to reason through the physics of energy pumping on the second joint before settling on a choice.

I'm checking whether the sign of the second joint's velocity is the right torque choice, since energy only grows when torque times that velocity is positive. The trace shows the two angular velocities moving in opposite directions, which makes me doubt that the first-link heuristic actually pumps energy.

I'm settling on torque equal to the sign of the second joint's velocity, since that's the straightforward energy-pumping choice. I'm wondering whether pure bang-bang on that velocity just makes the second link spin instead of raising the tip high enough, so I'm checking the height condition against the hanging-down case.

I'm working through why the torque has to add energy to the first link, since the second link's swing alone won't lift the tip past the height threshold. The tip only clears the line once the first link is swung beyond 90 degrees, so the pumping has to reach that joint as well. I'm also recalling a reported rule that keys torque off the first joint's velocity, and I'm trying to check whether the reaction torque on link 1 supports it.

I'm working out the signs in the Acrobot dynamics: a positive torque pushes the first link's acceleration negative, while the absolute angle of the second link still accelerates positively, since the coupling ratio comes out to about 0.61.

I'm now considering the opposite sign, τ = -sign(dθ1), to accelerate link 1 along its own velocity. Gravity and the coupling between the links make that less straightforward, so I'm checking whether the relative velocities of the two links stay in the same or opposite direction in the low-energy swing.

Both heuristics line up if the second joint's velocity runs opposite to the first's, since then pushing along sign(dθ1) is the same as pushing with -sign(dθ2). I'm weighing whether to combine them, but I keep coming back to the energy argument that sign(dθ2) never removes energy. I still want to check the claim about τ = -sign(dθ1) that I half-remember from someone's write-up.

I'm not sure the energy-pumping rule is enough on its own. It always adds energy, but it could just spin the second link without lifting the tip high enough. I'm also considering a combined rule that mixes in the first joint's velocity, and I recall a reported heuristic based on the first joint's sign, though I'm not certain it works.

I'm now trying to recall a concrete heuristic: one that maps the second joint's velocity to a two-way torque, and I'm deriving the linearized double-pendulum dynamics at the origin to see which sign gives energy growth.

I'm laying out the linearized mass matrix at the upright equilibrium, with the inertia terms and the gravity coupling for each joint.

Now I'm solving for the eigenvalues of the linearized system, expanding the determinant into a quadratic in λ.

Now I'm solving for the slow mode's eigenvector, which comes out with the two joint angles in phase, and starting on the second mode.

I'm checking the slow mode's eigenvector, where the second joint's angle moves in phase with the first, so sign(dθ1) is the pumping choice there. That would match the heuristic I half-remembered, though the second mode works against it, so I'm still weighing whether energy pumping on sign(dθ2) covers both modes.

I'm now checking whether pumping energy through the first joint's swing, the in-phase slow mode, is what actually raises the tip, rather than only adding energy to the second link.

I'm weighing whether a mixed rule, something like the sign of the first joint's velocity plus a scaled term from the second, would pump the slow swing more reliably, though the nonlinear regime may change how the two velocities relate.

I'm weighing τ = sign(dθ1) more carefully for the large-amplitude swing, since whether link 1 is pushed along its own velocity depends on dθ1 and dθ2 sharing a sign, which I can't assume once link 2 starts folding and whipping around.

I'm considering a combined rule, sign of dθ1 plus a scaled dθ2, to see whether it pumps energy in both the slow and fast modes.

I'm checking whether combining the two velocities, with k=1 so the rule tracks the second link's absolute motion, still pumps energy in the linear regime. I'm also weighing that pure sign(dθ2) guarantees energy growth, so the open question is whether it reaches the height in 100 steps at torque 0.7.

I'm now working out the potential energy of the Acrobot, which gives a total of -9.8(1.5 cosθ1 + 0.5 cos(θ1+θ2)), so the hanging-down position sits at -19.6. Reaching a tip height of 1 requires a potential of about 4 at θ1 = 90° and θ1+θ2 = 180°.

I'm checking the hanging-down potential against a target configuration: θ1 = 120° with the tip at height 1 gives about 9.8, and a fully horizontal link 1 gives 14.7. Minimizing over the constraint, the best case is θ1 = 0 with the tip exactly at height 1, so the potential bottoms out at about 4.9.

Working through the energy budget: I need about 24.5 J of gain, and with torque capped at 0.7 that's roughly 60 steps of steady pumping if the second joint moves fast enough. That's feasible within 100 steps, but only if the torque is applied in the right direction. I'm also thinking the trained network may have been tampered with, since column 2 of W3 looks like it's just the negative of another column.

I'm checking whether the third-layer weights are degenerate, since two of the three output columns look like scaled copies of each other. If the logit gap reduces to a threshold on one hidden projection, the policy might still be valid, but it would only ever choose action 2 if that projection stays below a fixed value.

I'm now going to rewrite the network by hand as a hand-crafted policy, since the trained weights look too degenerate to analyze directly by hand.

I'm concluding that the trained policy is stuck: its biases dominate the velocity terms at low energy, so it keeps choosing torque 2 and the pendulum just sits deflected without pumping energy. I'm now sketching a hand-built policy that switches torque based on a velocity sign instead.

I'm sketching a hand-built policy here: one first-layer unit that takes a tanh of a scaled combination of the two joint velocities, then routes that signal through the network so the output switches torque by sign.

I'm planning to override the output layer so that one saturated hidden unit dominates the logits, using large weights on the action-0 and action-2 columns with the middle action left near zero, so the sign of the velocity signal picks the torque.

I'm planning to keep the switching unit dominant by giving its layer-2 input a large gain, so the remaining hidden contributions only shift the threshold slightly.

I'm settling on a cleaner fix: make the switching unit saturate by giving its input weight a large gain, so the sign of the combined velocity decides the torque. I'll leave the other columns alone and accept the small noise around the threshold.

I'm going to set the first hidden unit to a large-gain tanh of the two joint velocities, so that its sign decides the torque, and I'll route that through the second layer so it dominates the output.

I'm sanity-checking the energy pump on dθ2 by looking at the modal masses of the two linearized modes, since that determines how strongly each mode gets pumped.

I'm checking the modal masses of the two linearized modes, since that sets how strongly each one gets pumped by the torque. Mode 2, the fast out-of-phase motion, looks more responsive to joint torque, so a sign(dθ2) rule would mostly drive link 2 flailing while link 1 barely moves.

I'm comparing the two modes: mode 2 gives link 1 more motion per unit of energy than mode 1 does, which is surprising given how much of mode 1's energy goes into the large link-2 swing. Linear reasoning may not hold at these amplitudes, so I'm treating the comparison as a rough guide only.

I'm recalling a common heuristic from gym discussions, where torque is chosen by the sign of a velocity term, but I'm not certain of the exact form.

I'm thinking about whether a simple rule that follows the sign of the first link's angular velocity would pump energy into the in-phase swing, and I'm planning to test that roughly by hand.

I'm estimating the modal growth from bang-bang torque: mode 1 gets a forcing of about 1.96 against a stiffness near 85, so each half-cycle should add roughly 2F/k to its amplitude.

I'm estimating the mode 2 pump the same way: a forcing of about 1.25 against a stiffness near 17.8 gives roughly 0.14 amplitude gain per half cycle, much faster than mode 1, though link 1 still has to move far enough to reach the goal.

I'm checking the mode-2 numbers against the target: the pump grows link 1 faster, but link 2 swings opposite to it, so I need to see what tip height that gives at a given θ1.

Now I'm estimating how fast energy builds up if the torque follows sign(dθ2). The pumping rate scales with the amplitude of the fast mode, and I'm checking whether reaching the needed 24.5 J happens at a reasonable amplitude.

I'm estimating how many steps the energy pumping would take from rest, which comes to roughly 66, and I'm wondering whether the linear approximations still hold once the swing gets large. I'm also recalling that trained DQN Acrobot policies seem to depend mostly on the two joint velocities, though I'm not sure of the exact form.

I'm weighing whether a sign rule on the first link's velocity, mixed with the second link's, would pump energy more evenly, and I'm considering testing a few blended options by hand since an exact simulation is too heavy to run mentally.

I'm recalling Spong's energy-based swing-up for the acrobot, which pumps energy using the second joint's velocity while a PD term keeps the second link aligned with the first. I'm wondering whether a bang-bang version of that, switching torque on the sign of a combined velocity and angle term, could do the same job.

I'm testing the bang-bang law τ = sign(dθ1), which pushes link 2 forward whenever link 1 moves forward, so the energy rate is 0.7·sign(dθ1)·dθ2. To see whether that's fast enough, I'm comparing it to the energy budget of roughly 24.5 J needed over about 70 steps, which implies an average |dθ2| near 1.75 rad/s.

I'm estimating the energy rate under the sign(dθ1) law: about 2.35 q per unit time, which gives a slow growth of the first mode's amplitude. Reaching the needed energy would take roughly 27 seconds at that rate, so I'm checking whether that fits the step budget.

Checking the pump rates again, the fast mode 2 looks much quicker: its energy should grow roughly 4 times faster with time-squared scaling than mode 1 does under the same sign rule.

Comparing the energy rates, pumping with the sign of the second joint's velocity looks far faster than pumping the first mode alone, which would leave too little energy within 100 steps. I'm wondering whether that much energy will actually translate into the tip reaching the goal height.

I'm checking whether energy-pumping on dθ2 might cause the second link to spin continuously relative to the first, which would be a problem in the nonlinear regime. I'm also noting that the joint velocities stay well below their limits, so that isn't a concern.

I'm checking whether link 2 spinning freely would leave the tip low, since with link 1 near the bottom the height stays at or below zero. I'm also wondering if the reaction torques from that spin would be enough to start link 1 swinging.

I'm considering a compromise law, τ = sign(dθ2 + c·dθ1) with c around 1, so that both modes get pumped in the linear regime. I'm also noting that a pure sign(dθ2) rule risks link 2 spinning freely relative to link 1, which would keep the tip low.

I'm weighing whether the policy should look at the first link's velocity, and I'm recalling that trained DQN Acrobot policies seem to key on the first joint's velocity. I'm thinking about checking how the network's weights respond to that joint's velocity.

I'm checking whether the first link's sign rule really is the slow mode, and wondering if the second link's assignment is right, since θ2 seems to move in the same direction with a slower frequency.

I'm considering whether a pure sign(dθ2) pump could cause link 2 to keep spinning, and whether a PD-style term from Spong's swing-up would keep the second link aligned with the first.

I'm recalling Spong's swing-up, where the desired second-joint angle follows the arctangent of the first link's velocity, and I'm wondering whether a bang-bang version of that tracking law could replace the PD term.

I'm considering a bang-bang version of Spong's tracking law, where the torque switches on the sign of a desired-angle error built from the first link's velocity and the second joint's angle and velocity. Since the torque is weak, tracking may be limited, and the result could end up close to a plain sign(dθ1) rule.

I'm checking whether pumping on the sign of the first link's velocity is too slow for the energy budget, and whether Spong-style tracking with this torque bound collapses back to that same sign rule. I'm also weighing whether pumping both modes at once gets energy up faster, though the energy needed to reach the goal is the real constraint.

I'm considering whether pumping on the sign of dθ2 would be the fastest way to add energy, since the rate is bounded by 0.7·|dθ2| and that bound matters most under the weak torque. The open question is whether that energy actually converts into the tip reaching the goal height.

I'm checking whether greedy energy pumping is actually optimal, and I'm going to test whether the mode-2 estimate holds up. At E=24.5 the linear approximation breaks down, since link 2 would be flipping over relative to link 1, so the motion turns chaotic. I'm wondering how often the tip would climb above height 1 in that regime, and I'm leaning toward trying to recall the known result for this kind of pumping.

Now I'm considering a crude mental simulation of the early phase under the sign(dθ2) law, checking whether the torque could chatter with dθ2 near zero and leave link 2 stuck.

I'm working through the stiffness matrix for the constant-torque deflection under sign(dθ2), solving for the joint offsets with the 0.7 torque applied to the second joint.

I'm estimating the first joint's oscillation under the sign(dθ2) law and getting a tiny deflection from the torque. Under that rule the second joint gets driven back and forth, and each half-period adds a bit more amplitude. Roughly six half-periods in, θ2 should be near 1.5 rad, while θ1 is still around 0.85 rad.

I'm working through what the second link's height would be when link 1 sits near 95°, which puts the tip below zero. Under the sign(dθ2) pumping, mode 2 leaves link 2 pointing the wrong way, so I need link 2 to swing upward as well. Mode 1 alone looks like it won't get the tip high enough, and the linear estimate stops being valid at this amplitude.

I'm considering whether energy-pumping on sign(dθ2) is the fastest way to raise the system's energy, which matters most under the weak torque. I'm estimating that high-energy chaotic motion should reach the goal height near the end of the 100-step window, and I'm also wondering whether a combined sign(dθ2 + c·dθ1) rule could help.

I'm checking whether a combined rule like sign(dθ2 + c·dθ1) with c around 1 pumps both modes at full rate in the linear regime, since for each mode alone the sign matches sign(dθ2). The open question is whether mixing the two modes changes that, and whether I should tilt c toward mode 1 to favor in-phase motion.

I'm considering a combined rule, s = dθ2 + c·dθ1 with a modest c, but I don't have a strong reason to pick that value. What matters most is that energy keeps rising so link 2 gets thrown upward when link 1 is high, which points back to plain energy pumping.

I'm checking whether the network is simply broken rather than just weak against the torque limit, since it picks action 2 even for small velocities. The weights in the third layer look strongly anti-correlated across the logits, which would explain a constant choice.

I'm wondering whether the network's choice of action 2 is a bug from the weights rather than the torque limit, and I'm leaning toward writing my own controller instead. I'm also trying to recall a known result where torque matching the sign of the first joint's angular velocity solves the task in roughly 90 steps, and I'll check whether the energy rate supports that with the weaker torque.

I'm working through the energy rate for each heuristic under torque 1: the sign(dθ1) law gives about 96 steps to reach 24.5 J, while sign(dθ2) gives about 46 steps, which would leave room for the conversion to the goal height.

I'm settling on greedy energy pumping with sign(dθ2), since it adds energy fastest under the weaker torque, and I'm now checking whether the pure sign rule actually converts that energy into the tip reaching the goal height.

I'm noticing that a pure sign(dθ2) rule could trap the system: link 2 would keep spinning faster while link 1 barely moves under the constant torque, so the energy would go into the spin rather than lifting the tip toward the goal.

I'm weighing whether to cap the spin with a rule that only applies sign(dθ2) while |θ2| is small, since unchecked pumping could throw link 2 into a runaway spin that adds nothing to the tip height. The centrifugal coupling at high dθ2 would shake link 1 hard, which might still help, but it's chaotic and hard to rely on.

I'm settling on a law of the form s = dθ2 + c·dθ1 with c near 1, which pushes link 2 in its absolute direction of motion, much like a hand pushing a swing. I'm also checking whether that could trap the system in a relative spin of link 2 while link 1 barely moves.

I'm considering whether a law that mainly pumps the first link's swing could be better than pure greedy pumping on the second link, since the spin of link 2 might soak up the energy without lifting the tip.

I'm comparing the pure energy-pumping rate against the in-phase mode, and noting that mode 1 alone looks too slow, since the linear estimate only holds at small amplitudes. I also see that the greedy sign(dθ2) rule adds energy faster than the other candidates under the weaker torque.

I'm checking whether energy-wise greedy pumping is the best option, and whether a chaotic double pendulum at around 39 J would flip the tip above the goal often enough. Then I'm noticing that pure pumping risks a spin trap, where link 2 keeps accelerating while link 1 stays low and the kinetic energy of that relative spin gets used up without lifting the tip.

I'm checking whether the spinning regime is a sink: once link 2 spins at around 8 rad/s, the centrifugal shaking on link 1 is only about 0.11 rad, so link 1 barely rises and the tip may never reach the goal.

I'm wondering whether the dynamics would even drift into a relative spin on their own, since the second link might get past π relative to the first. To avoid that, I'm considering a bang-bang law that drives the second joint toward a target set by the first link's velocity, which keeps the relative angle bounded. It would pump mostly the first link, which looks slow on the energy estimate, but it might be safer.

I'm questioning whether the "about -90" figure is right, since a linear energy estimate of 96 steps for sign(dθ1) would rule it out. The nonlinear regime may pump faster than the linear estimate suggests, because the second link's speed grows and raises the instantaneous rate.

Now I'm checking how the trained network weighs the two joint velocities, looking at the output difference between action 2 and action 0 to see whether it leans more on the first or second link.

Next I'm estimating the gradient of the decision with respect to the inputs, approximating the tanh derivatives as roughly 1, and computing the vector v = W2·w to see how the first-layer units are weighted.

I'm going to set aside the hand-computed gradient, since 4096 multiply-adds is too costly to do by hand. Without a clear bug in the weights, I'll stick with writing my own controller and lean on the physical intuition of how link 1 swings with growing amplitude.

I'm considering whether a crude simulation is feasible, but stepping the dynamics finely enough to see the swing-up would take too many evaluations by hand. I'm instead thinking about a controller that keeps pumping energy greedily while capping how far link 2 can swing relative to link 1, so it doesn't get stuck spinning.

I'm working out the link 1 response from the gravity coupling: the spinning link 2 pushes on the joint with roughly 32 N·m at 8 rad/s, and I'm estimating how much that shakes link 1 given its effective inertia.

I'm checking the resonance risk: link 1's natural frequency is about 2.55 rad/s, and as the spin speeds up it passes through that range, though the forcing there is modest. I'm also wondering whether the spin even starts, since link 2 has to climb relative to link 1 using roughly 9.8 J, and mode-2 pumping might get it there.

Now I'm considering a Spong-style law, where the torque tracks a target relative angle set by the first link's velocity. The worry is that this would make the second joint kick back and forth at each turn of link 1, and I'm estimating how much energy each kick might add.

I'm estimating how much relative travel the second joint needs, since the energy has to come from somewhere: roughly 35 rad of swing at the very least, which over 100 steps means an average relative speed of about 1.75 rad/s.

I'm noting that relative angle travel has to be large, roughly 35 to 50 rad over the 20 seconds, so the second joint needs about 1.6 rad amplitude swings plus faster mode-2 oscillation. Any law that doesn't always push along the direction of dθ2 wastes some of that work, so sign(dθ2) stays the most efficient pumping choice.

I'm considering whether a relative-angle limit could stop the spin, reversing torque once the second link swings too far, though that would only brake it, and gravity may already do that on its own.

Now I'm considering a hybrid pumping signal that mixes the two joint velocities, so a small weight on the first link could keep the second from spinning away while still pushing energy in.

I'm testing whether a relative-angle term could keep the second joint bounded, using something like s = dθ2 − K·sinθ2 so the torque reverses once the joint swings far enough. In the linear case, that combination should still pump a mode with amplitude limited by K.

I'm checking whether a gain on the relative angle could bound the second joint while still pumping energy. In the linear case it only introduces a phase lead, so the pumping efficiency drops to about 0.49 at K=5, and the spin regime still gets pushed forward rather than reversed.

I'm wondering whether greedy pumping really produces the right motions here, since the dynamics get chaotic past the linear regime. I'm considering falling back on a policy pattern I vaguely recall from interpretable RL work on Acrobot, where the decision mostly hinges on the sign of the second joint's velocity.

I'm wondering whether recall of the Acrobot policy from interpretable RL work actually helps here, since I'm not sure of the exact expression. I lean toward sign(dθ2) because it matches the energy-pumping view, and I'm going to test that against the spin-trap worry.

I'm checking how the energy-pumping trap plays out under sign(dθ2): both modes grow, with the second mode gaining amplitude faster, so after about 8 seconds link 2 reaches roughly 2.4 rad while link 1 stays near 1 rad.

I'm now looking at the second mode's anti-phase motion, where link 1 swings up while link 2 hangs down relative to it. I'm checking whether the relative angle reaching past π flips link 2 over, and how much gravitational potential that configuration holds.

I'm considering an energy-shaping approach that drives link 1 higher directly, then weighing whether to simulate a few seconds of the nonlinear dynamics under each candidate law, even though stepping it by hand is laborious.

I'm thinking about whether a direct simulation of the nonlinear dynamics would settle which law works, though stepping it by hand is too laborious. Spong's partial-feedback-linearization swing-up needs larger torques than I have, so tracking a target angle is probably too slow here. I'm leaning toward a combined signal s = dθ2 + c·dθ1 as a hedge.

I'm now looking at how the torque on the second joint feeds into the first link's acceleration, using the inertia ratio and the effective mass of the second link to see how much it shifts link 1's motion.

Now I'm checking how the torque on the second joint, through the coupling, pushes link 1 directly. Pumping with τ = -sign(dθ1) would add energy to link 1 in the anti-phase mode, but in the in-phase mode it would slow link 1 while link 2 still gains energy through the coupling.

I'm comparing the two modes: mode 2 moves link 1 more per unit of energy and pumps faster, though it drops link 2. I'm then considering a direct torque law, τ = -sign(dθ1), that always accelerates link 1, and I'm thinking about how it might behave in the spin regime.

I'm comparing τ = -sign(dθ1) with the folklore sign(dθ1) choice, and it looks like the first one naturally avoids the spin trap because the torque keeps flipping with link 1's motion. Mode 2 is pumped at the greedy rate, which gives roughly 24.5 J by step 66, and the folklore sign might have been either one.

I'm checking the coupling sign by writing the mass-matrix relation and substituting the ddθ2 expression into it, to see how the torque on link 2 moves link 1.

I'm checking the mode-1 eigenvector against the first row of the mass-matrix equations, which gives the ratio v2 = 2.8·v1 and confirms the modal analysis.

I'm checking the mode-2 eigenvector against the first row of the equations, which gives v2 = -1.79·v1. Starting from a tiny state, I'm now weighing the τ = -sign(dθ1) law, where mode 2 gets pumped and mode 1 gets damped.

Now I'm checking how the mode-2 growth plays out at larger amplitude, where link 2 starts folding back past π/2 and the dynamics turn nonlinear, with link 1 still climbing.

I'm checking where link 2 ends up for a link 1 angle of about 1.3 rad: its absolute angle comes out near -1.0 rad, so the tip sits low, around -0.81. That shape is far from the goal, so the second mode alone won't do it. Link 2 has to be swung up as well, and I'm considering a late switch to do that.

Checking whether greedy pumping on sign(dθ2) still leads to a spin trap, since link 2 might pass π when θ2 sits near that point.

I'm checking whether link 2 can keep rotating past π under constant positive torque, and whether the reaction on link 1 and gravity through the joint destabilize that spin.

I'm now asking whether a spin trap is really likely before link 1 rises high, since θ2 grows faster than θ1 and may reach π while link 1 is still only around 1.5 rad. I'm also turning to a tip-height condition, y = -cos θ1 - cos(θ1 + θ2) > 1, to test which configurations actually clear the goal.

Checking whether a straight-chain swing past horizontal works: if the two links line up with total angle near 2.1 rad, the tip height comes out just above the goal line, so a pendulum-like swing could reach it, though it would need enough energy to get there.

I'm considering a two-phase idea: pump energy with the greedy rule until it's large enough, then switch strategies, though computing the energy inside the policy network would be complicated.

I'm wondering whether a trained network was the original, with something altered to make it always output 2. Near rest, a working policy would need to alternate its outputs, so a constant 2 suggests the network itself is broken rather than just the motor being weak.

I'm looking at the third-layer weight matrix, where the first two columns are nearly identical and the third is roughly -1/1.45 times them in every row. That pattern seems too regular for an ordinary trained network, so it could be a deliberate construction or an edit to the weights.

Now I'm looking at the weight pattern again, and the regular structure in the third layer still looks constructed rather than trained. I'll write my own controller instead, and I'm weighing whether a known optimal Acrobot swing-up trajectory from the literature would give a better law than greedy pumping.

I'm estimating how many steps the optimal swing-up would take: with full torque the best Acrobot solutions run around 60 steps, so with 0.7 torque I'd expect roughly 75 to 85, which gives me a target to aim for.

I'm weighing whether a greedy pumping rule can realistically reach the goal within 100 steps, since it might be too crude. I'm considering adding a position-based term to keep link 2 from flipping, and I'll try a simulation to see how it performs.

Now I'm writing out the equations for the two-link dynamics in compact form, using the cosine and sine of the second joint angle to express the inertia terms and the Coriolis and gravity contributions. Simulating all 100 steps by hand with RK4 would take around 400 evaluations, which is too many to do manually.

Now I'm weighing whether a simple greedy rule could lead to a spin, using rough amplitudes instead of a full simulation. Each half-cycle of the counter-swing would add a few joules of energy, which seems to push link 2 toward a regime where it keeps rotating.

I'm checking whether link 2 then keeps going past the top: with link 1 still near 1.2 rad, the tip height works out to about zero at that point, and if link 2 keeps spinning toward -π the tip rises toward the goal line.

I'm checking whether a configuration with link 1 swung out high and link 2 folded over the top could clear the goal line. Plugging in θ1 = 1.8 with a relative angle near -π gives a tip height of about 1.18, which is above the target. I'm also starting to work out the potential energy for that state.

I'm checking that greedy pumping with sign(dθ2) still fits the goal geometry, since the flip happens while link 1 is near its high point. Comparing it with a -sign(dθ1) rule, which avoids the spin trap but doesn't drive link 2 over the top at the right moment.

I'm settling on a hybrid switching variable that combines the second joint's velocity with a small weight on the first's. In the dominant mode the two velocities have the same sign, so the rule pumps energy either way, and I'll use a small positive weight to favor link 1 when link 2's velocity is near zero.

I'm settling on a small or zero weight for the link-1 term, since pure sign(dθ2) is the principled greedy energy rule and the extra term adds only marginal value. I also check the start-up: from near rest, torque in the direction of dθ2 gives positive feedback that builds the swing on its own.

I'm checking the zero-crossing case: near a turning point, a small positive dθ2 under gravity still makes the torque push outward, which extends the swing. I'm also noting that the gain of 100 makes the sign decision clear at typical velocities, with noise only mattering at very small values.

I'm looking at the layer-2 weights, where the other hidden units' contributions to column 0 could add noise, so I'm considering simply setting W2[0,0] to 200 so the saturated tanh term dominates.

I'm setting the first-layer gain on that saturated unit to 200 so it dominates the sum, and I'm checking that the other hidden units add little noise. Then I'll set the third-layer row for that unit so the output strongly favors one action, with the weights replaced from their original values.

I'm comparing the mode amplitudes and finding that the second mode's second-link velocity grows faster, so it should dominate the greedy pumping.

I'm checking the timing: the swing amplitude grows to about 1.6 rad by roughly step 60, which leaves room for the flip and the final push before the limit.

I'm now going over the rejected alternative: keeping the link-1 velocity term at zero is the cleaner choice, since in the oscillation modes it adds nothing.

I'm seeing that the constant positive torque doesn't pump energy: the bias terms and weak velocity weights keep the action fixed at the positive torque, so link 2 just holds a static deflection near 0.2 rad while link 1 barely moves.

Now I'm setting the first-layer weights for the saturated unit to zero except for the last input, and resetting its bias, so its output tracks the sign of the velocity term.

I'm checking that the saturated first-layer unit still beats the noise from the other hidden units, so I'm comparing its gain against the summed column-0 weights and finding a safe margin for velocities above about 0.0003. Logit ties don't come up in this setup.

