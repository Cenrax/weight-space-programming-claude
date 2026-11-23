I'm settling on a hand-built controller routed through the network, since it always outputs action 2. I'm recalling a simple Acrobot heuristic: push torque in the direction of the first joint's velocity to pump energy into the swing.

I'm weighing whether an energy-pumping rule, applying torque in the direction of the second joint's velocity, can raise the tip high enough, but I see it would likely just spin the lower link without lifting it. I'm noting that the upper link has to be swung up first, so the joints have to be coupled to get there.

I'm weighing a torque rule that pushes in the opposite direction to the first joint's velocity, since the reaction on the upper link runs against the actuated joint. I'm also considering a controller that drives the second joint to track a desired angle based on the first joint's velocity, as in the classic energy-based swing-up approach.

I'm now considering a policy where the torque sign comes from a combination of the first joint's velocity, the second joint's angle, and the second joint's velocity, with saturation. I'm checking whether the sign of the second joint's relative bend actually matters for pumping energy, since the reference swing-up approach makes the second joint track an angle proportional to the arctangent of the first joint's velocity.

I'm checking the sign convention against Spong's setup, where the second joint is commanded to lead in the direction of the first joint's velocity. I want to verify this with an energy argument, since power input is torque times the second joint's velocity, and whether that pumps energy near the bottom of the swing.

I'm working through the coupled dynamics: positive torque speeds up the second joint while pushing the first joint the other way through the reaction. I'm trying to judge by hand whether that sign actually pumps energy, but the relationship is hard to pin down without a cleaner argument.

I'm checking whether torque matched to the second joint's velocity really pumps energy, since power input is that torque times the second joint's velocity. I'm setting up a linearization at the bottom of the swing, using unit masses and lengths, to see what the effective damping looks like.

I'm working out the second joint's acceleration from the coupled equations, with the numerical coefficients for the inertia terms and the gravity contributions.

I'm working through the second joint's acceleration in terms of the first joint's angle and the second joint's angle, and then substituting it into the first joint's equation to get its acceleration.

I'm working out the linearized coupling: positive torque pushes the second joint forward and the first joint back. I'm tracing the energy flow through the eigenvalues of the free dynamics, which come out as negative, so the linearized motion damps.

I'm working out the slow and fast modes of the linearized system from its eigenvalues, finding the second link bends strongly in the same direction as the first in the slow mode. I'm about to check how the sign of the torque term interacts with those modes for pumping energy.

I'm checking whether bang-bang torque on the second joint, with its sign set by its velocity, keeps adding energy. Since power input is torque times that velocity, energy never drops, so the swing should build up, though I still need to estimate how quickly it reaches the target height within 20 seconds. I'm starting that by working out the potential energy at the bottom of the swing.

I'm now working out the potential energy at the bottom of the swing and comparing it against the height the tip needs to reach.

I'm estimating the energy needed and how long the swing would take at a fixed torque of 0.7 times the sign of the second joint's velocity, landing near 60 to 80 steps. Then I'm noting a risk: the second link could just spin relative to the first, sending the energy into its own rotation rather than lifting the tip.

I'm checking the tip-height condition: with link 1 near the bottom the tip can't clear the target height, so link 1 has to swing past horizontal. I'm noting that spinning link 2 alone won't do it unless link 1 rises far enough.

I'm testing whether a torque rule that blends the two joint velocities, with a fixed gain, can inject energy without the second link just spinning in place. I'm doubting that a raw sign on link 1's velocity is enough, since the gravity coupling through link 2 may change the result.

I'm looking at whether pumping energy through the second joint's velocity can lift link 1 enough, and I'm planning to test a sign rule that sets the torque from the first joint's position. I'm working out the first joint's equation with the second joint's acceleration treated as an input, to see how it drives link 1.

I'm treating the second joint as a forced input to the first link: its acceleration and angle push link 1 with a force proportional to (1.75ω² − 4.9) times the second joint's amplitude. I'm checking whether that force does positive work on link 1 per cycle at the frequencies I'm interested in.

I'm checking the frequency condition: if the second joint's angle is driven near 2 rad/s, the effective forcing on link 1 stays positive, so tracking a positive multiple of link 1's velocity should pump energy. I'm now weighing a bang-bang controller that switches torque based on the gap between that target and the current second-joint angle.

I'm considering a simpler rule, torque set by the sign of the first joint's velocity. The second joint's response should follow that sign roughly, so it lines up with the first joint's motion, though near resonance the phase gets sensitive.

I'm checking whether a torque proportional to the first joint's velocity pumps energy through the slow mode, since the second joint's motion there lines up with the first's. Energy should rise when the torque is in phase with the second joint's velocity, which the slow mode suggests, and I'm about to see if the fast mode undoes that.

I'm checking which mode would actually lift link 1: with a pure velocity-of-link-2 rule, energy grows in both modes, but the slow mode bends link 2 far more than link 1 (φ ≈ 3.79θ1), so the swing likely turns chaotic before the tip gets high. I'm also recalling that trained agents usually reach the target in roughly 70 to 90 steps at full torque, and 0.7 torque should make that noticeably harder.

I'm estimating the time to reach the target, around 70 to 100 steps, and noting that the 100-step threshold looks hard. I'm checking the energy gain against average joint speed, and I'm modeling bang-bang torque as roughly proportional to the square root of energy, so the swing builds steadily. I can't simulate it directly, so I need to choose a controller from the analysis alone.

I'm considering whether a robust heuristic might come from what I vaguely recall about Acrobot policies. The worry with sign(dθ2) is that link 2 could spin freely, and a constant torque would keep accelerating that spin without lifting the tip.

I'm noting that a constant torque would just spin link 2 and leave link 1 tilted at a small offset, so the tip never clears the target height. That means the controller has to include a restoring term on the second joint to prevent spinning.

I'm checking whether a torque rule based on the sign of the first joint's velocity keeps link 2 from spinning, since the torque flips with each swing of link 1. I'm also asking whether that rule pumps energy into the slow mode and keeps the swing stable as it builds.

I'm checking whether energy keeps flowing into link 1 as its swing amplitude grows, since the frequency drops and the forcing coefficient could turn negative. The coupled view, where power is the product of the torque and link 2's velocity, may still stay positive on average.

I'm recalling a common hand-coded Acrobot heuristic that applies torque in the direction of the first joint's angular velocity, which reportedly averages around -80 to -90. I'm also wondering whether a sign rule on the second joint's velocity would work instead, though that one risks a spinning link 2.

I'm considering a blended rule, a = sign(dθ1 + β·dθ2), and checking how the slow and fast modes respond to it. With β = 0 the fast mode gets damped, which keeps the motion coherent, so I'd still prefer the plain sign(dθ1) rule.

I'm asking whether the slow mode really is what produces the swing-up, since link 2 would swing far ahead of link 1 and the motion could turn chaotic before the tip clears the target. I'm also considering whether link 2 flipping past horizontal and spinning would still add energy under a sign(dθ1) rule.

I'm weighing whether a sign(dθ1) rule really keeps link 2 from spinning, since the torque reverses with each swing of link 1, so the energy gain averages out once link 2 is turning. I'm considering a careful hand simulation, but it's too costly, so I'm leaning on what I recall of how trained agents swing: a few cycles of kicking link 2 before reaching the top. I'll turn to the Spong-style controller next, since it has a proof behind it.

I'm considering Spong's swing-up controller, which has a proof behind it, though its torque is unbounded and won't track well at 0.7. I'm also weighing a sign(dθ1) rule with a guard that applies restoring torque if link 2 drifts too far. I'm going to test a = 0.7·sign(dθ1) with a linearized model first.

I'm checking the linear model with the torque at 0.7, where the direct effect on link 1 works against its motion while the coupling through link 2 pushes energy in, so I'm going to set up the system in matrix form with the torque term included.

I'm finding the left eigenvector for the slow mode, which works out to roughly (1, 0.558), and checking that it annihilates the second column of the matrix. Then I'm computing the projection factor from the right eigenvector (1, 2.79) to get the modal coordinate.

I'm computing the fast mode's projection now: its left eigenvector works out to (1, -0.359), giving a projected input of about -1.31, and I'm writing the fast-mode equation with the same feedback through dθ1.

I'm checking the modal input for the fast mode, where the projected forcing is negative and the feedback damps it. I'm also seeing that the slow mode gets a small positive gain, so sign(dθ1) pumps energy only there. I'm starting to estimate how fast the slow-mode energy grows under the 0.7 bang-bang torque.

I'm estimating the modal amplitude growth per half-cycle from the bang-bang forcing, which gives about 12 half-cycles in 100 steps, so the angle would only reach around 0.55 rad. That's not enough in the linear regime, so I'll need the nonlinear behavior to do the rest.

I'm checking what a sign(dθ2) rule does to the fast mode: its forcing pumps that mode hard, with a half-cycle period of roughly 5–6 steps, though the slow mode also picks up some energy.

I'm weighing whether the fast mode would grow energy quickly enough, estimating about 1.4 rad of amplitude after roughly 56 steps. Pumping energy into the large relative motion looks most effective, since sign(dθ2) gives the greatest instantaneous power, though it risks link 2 spinning.

I'm estimating the energy needed at the target, about 24.5 J, and comparing it to the power the torque can supply. With a bound of 0.7 instead of 1, I'd need roughly 2.5 rad/s of average link-2 speed over 14 seconds to get there. I'm considering whether a hybrid rule might balance that against the spinning risk.

I'm recalling that some interpretable-RL work on Acrobot extracts simple sign rules, like pushing torque by the sign of the second joint's velocity or of the first joint's velocity plus a correction term, though I can't pin down the exact form.

I'm weighing the energy-pumping idea against the gymnast analogy, where hip torque follows the hip's angular velocity, since power is torque times joint speed and that is what drives the swing.

I'm considering whether a sign(dθ2) rule pumps energy fast enough to lift the tip, since its power is largest, though link 2 could spin and the energy might jerk link 1 around in a way that's hard to predict.

I'm estimating the link 1 forces from link 2's fast spin, then planning a rough linear simulation of the sign(dθ2) rule starting near rest.

I'm estimating the fast mode's growth: each half-cycle adds about 0.14 rad to the θ1 amplitude and 0.25 rad to θ2. After roughly 8 half-cycles, around 45 steps, θ2 should reach about 2 rad and θ1 about 1.1 rad.

I'm working out the potential energy at the current angles, which comes to about 10.9 J, well short of the 24.5 J needed. I'm going to track how the fast-mode energy grows with each half-cycle.

I'm checking whether the fast-mode amplitude can reach about 1.8 rad within roughly 73 steps, which would give enough energy, around 29 J, though the tip stays low while link 2 folds opposite to link 1. I'm then considering whether to combine this with a link 2 tracking target that follows dθ1, as in Spong's approach.

I'm checking the network's output weights, where the column for action 2 runs opposite to the other two in every unit, which looks like the policy has collapsed toward always picking that action.

I'm checking the third-layer weights for a pattern, since the column for action 2 seems to run against the other two in each unit. I'm wondering whether that structure explains why the policy always picks action 2, and I'm not sure yet.

I'm looking at the third-layer weights again, where the projection onto action 2 plus its bias seems to stay positive near the bottom states, so the output appears to collapse toward one direction.

I'm looking at the third-layer weights to see whether the output collapses to a single threshold on one projection, which would explain why the policy always picks action 2. If that's the case, the logits would trade off on one quantity u, so the choice would be bang-bang on u, and the observed states keep u negative. I'm not sure what original setup produced that, so I'd need to compute it to pin it down.

I'm going to drop the hand-computing of the 64 units and instead build a small controller directly: one hidden unit that responds to the second joint's velocity, feeding a single output whose sign decides the action, with every other output weight zeroed out.

I'm settling on a controller that relies on a single hidden unit tracking the second joint's velocity, since the existing output layer is effectively locked onto one action. Rather than chase the energy-based law through more estimates, I'll set it aside and concentrate on wiring the network directly.

I'm recalling the Xin-Kaneda style of controller, which pumps energy while applying a PD term on the second joint to keep it from spinning, so the rule looks like a sign of a velocity term minus a position term.

I'm considering a bang-bang law that combines the second joint's velocity with a restoring term on its angle, so the link is pulled back instead of spinning. The switch would sit at the point where the velocity balances that angle term, and a small phase shift should only slightly reduce the energy-pumping power.

I'm considering whether the fast mode alone can lift the tip, or whether a sign rule on the second joint's velocity, offset by a restoring term on its angle, would pump energy while keeping link 2 from spinning. I'm also wondering if the learned policies just follow a simple sign of the first joint's velocity, which I vaguely recall reaching around -90.

I'm checking the linear-regime case: sign(dθ1) looks too slow to pump energy, while sign(dθ2) grows the fast mode much more quickly, so it seems the better choice for energy pumping.

I'm checking how many half-cycles the fast mode needs to reach the target energy, which comes out to roughly twelve.

I'm checking the energy estimate again, since the nonlinear frequency shift and the saturating cosine both suggest the actual energy for a given amplitude comes out lower than the linear figure, which puts the target at roughly 67 steps with some margin left over.

I'm checking whether the fast mode can lift the tip high enough: at a swing amplitude around 2.3 rad, the tip should clear the height of 1 within the mode shape.

I'm checking the energy target with the tip at about 2.4 rad: roughly 30 J, which would take around 13 half-cycles, or about 73 steps, under linear growth, though the slower nonlinear frequency may stretch that out.

I'm weighing whether the nonlinear dynamics break the mode shape before link 2 gets far, since at a swing angle around 2.4 rad the relative angle of link 2 would pass π and the folding would no longer follow the linear picture. I'm reasoning that link 2 can simply pass through the zero point and spin, so an anti-spin term would need to handle that case.

I'm weighing a sign rule on the second joint's velocity against a pumping heuristic based on the first joint, and I'm wondering whether the slow mode can carry link 1 above horizontal the way the fast mode can.

I'm weighing whether a sign rule on the second joint's velocity, perhaps with a dθ1 term, would avoid wasteful spinning of link 2 while still feeding energy into the swing.

Spinning link 2 seems wasteful, since its rapid rotation barely transfers energy into link 1, so an anti-spin term looks necessary. But the energy estimate for the fast mode wants link 2 to swing roughly 4 rad, which conflicts with that. I'm wondering whether trained agents instead make a few large swings of link 1 while link 2 flails along.

I'm considering whether a pure sign rule on the second joint's velocity, with a mild anti-spin correction only when the second joint's angle gets large, could pump energy without letting link 2 wrap around wastefully.

I'm weighing a pure sign rule on the second joint's velocity against adding a correction that only kicks in when link 2 folds back past ninety degrees. I'm guessing that spinning link 2 is not really wasteful on its own: it would need enough relative energy to fold all the way back toward π, and that only happens when link 1 is already near zero.

I'm checking whether link 2 could get over the top at all: passing straight up at θ1≈0 needs roughly 10 J, so once the energy is above that, a sign rule on its velocity would keep pushing it in the same direction and keep it spinning.

I'm thinking about whether a pure sign rule on the second joint's velocity could work, but link 2 would keep spinning once it passes over the top. A simulation by hand is too costly, so I'll rely on theory and look for a fold-aware switch, using the angle of the second joint near the vertical to decide when the rule flips.

I'm recalling the Xin–Kaneda energy-based law, which uses a PD term on the second joint's velocity and position, scaled by an energy error term so the controller only acts when the system is below the target energy.

I'm going back over the energy-based law I half-remember, where the torque on the second joint's velocity and position gets scaled by the gap between the current energy and the target. I'm thinking about whether that sign is right, and I'm not confident enough to rely on it, so I'll try to reason through the physical swing-up picture instead.

I'm reasoning that near the bottom of the swing the legs should kick forward, so the hip torque follows the first joint's direction and the second joint moves roughly in phase with the first. That pattern looks like the slow mode, with the torque positive as the legs accelerate forward through the bottom.

I'm comparing the slow-mode pump with the greedy rule: since the second joint's velocity stays in phase with the first, the power input looks about the same. The modal calculation still shows slow growth, though, which I need to account for through the modal mass.

I'm comparing the per-amplitude energy of the two modes: the slow mode's energy is much larger for the same swing of link 1, because link 2 swings far.

I'm weighing the slow-mode figures against the geometric target, which still doesn't reach a tip height of 1 with pure mode motion. Since the energy needed is fixed at about 24.5 J, the real choice is how to direct the torque near the end, and I'm leaning toward sign(dθ2) with an anti-spin correction.

I'm considering a rule that applies torque against the second joint whenever it folds past roughly 2.5 rad, so link 2 doesn't wrap around and spin wastefully.

I'm considering a rule that flips the torque sign once link 2 folds past ninety degrees, so it pumps energy while within that range and brakes it beyond, which would limit wasteful spinning but halve the pumping when the swing is large.

I'm considering whether to tilt the rule toward the first joint near the bottom of the swing, or to keep sign(dθ2) with a fold-aware switch, and I'm thinking about whether the slow mode could raise link 1 more effectively once the energy is high enough.

I'm recalling that a trained DQN on Acrobot tends to pump with the second link flailing and sometimes whipping all the way around. I half-remember an interpretable distilled policy that gave a near-perfect result from a simple sign rule on one joint's velocity, but I can't pin down the exact form.

I'm checking whether a combined rule, using the first joint's velocity plus a weighted second-joint velocity, would pump both modes, and I'm estimating the linear gains to see what weighting works.

I'm checking the linear growth rates for a pure dθ2 sign rule versus a mixed rule, where the fast mode gets the bigger boost. Since the energy budget is fixed, I'm thinking about whether the controller should favor link 1 at the peak, and I'll try a rough step-by-step simulation for the first few dozen steps to see how the fast mode builds.

I'm going to test whether flipping the torque off when link 2 folds past ninety degrees keeps the pumping from turning into a wasteful full spin.

I'm checking whether a sign rule on the second joint's velocity, with a gravity term subtracted, can stop the relative link from going over the top, and I'm estimating the energy gained per swing at the maximum torque.

I'm working out how fast link 2 builds up energy under bang-bang torque on its own: the per-half-swing energy gain is about 2.46 times the amplitude, so the amplitude grows by roughly 0.47 rad each half-swing near the bottom. That's much faster than my fast-mode estimate, which ignores the coupling to link 1, so it should take only around 7 to 12 half-swings for link 2 to get over the top.

I'm noting that a pure sign rule on the second joint would likely just spin link 2, so energy has to be shared with link 1. I'm thinking of link 2 as a reaction mass: with no torque at the first joint, the first link's acceleration is driven by the second link's acceleration and gravity, so I can pump link 1 indirectly.

I'm thinking about the angular momentum of the whole system about the pivot: only gravity changes it, since joint torques are internal. So pumping energy has to come from shifting the center of mass horizontally relative to the swing, which makes gravity's torque work along the direction of the motion.

I'm reasoning that gravity's torque is the only thing that changes the system's angular momentum about the pivot, so the pumping has to come from shifting the center of mass relative to the swing. Classic swing pumping suggests pulling mass back toward the axis while rising and extending it while descending, which points toward making link 2's relative angle lag dθ1, with a negative sign on dθ1.

I'm checking whether the angular momentum argument gives a sign for θ2: if the center of mass needs to sit behind the motion, the second joint would lag dθ1, which seems to conflict with the Spong-style rule. Angular momentum isn't the same as energy, though, so I'm working out how the gravity torque integrates over a cycle before deciding which way to go.

I'm going back over the angular momentum argument: gravity is the only thing changing the total angular momentum about the pivot, and the energy gain comes from the torque working through the relative joint angle. I'm checking whether Spong's partial feedback linearization law for the first joint would give a different sign than the swing-pumping intuition I just worked out.

I'm checking whether the linear link-1 equation, with θ2 tied to the first joint's velocity, gives a pumping force when the frequency is high enough.

I'm checking the claim that the pumping weakens at large amplitude, since the pendulum frequency drops and could push ω² below the threshold. I'm also wondering whether the impulsive ddθ2 term at the switching points, from the saturating atan law, changes that conclusion.

I'm checking whether the impulsive switch in the saturating law, where the second joint flips sign at the extremes, actually gives a pumping force on link 1 or just a wasted kick at zero velocity. The gravity term looks like it would oppose the motion while the second joint holds a positive angle, which would damp the swing rather than build it.

I'm looking at the energy flow through the switch: at the extreme of link 1, flipping link 2 from roughly +α to −α makes the torque do positive work on the system, so the swing gets a small kick even though link 2 is only switching relative to link 1.

I'm checking whether flipping link 2 at the extreme of link 1 gets any help from gravity, which would mean the switch needs no torque. If link 1 is momentarily still, link 2 is just a pendulum, so the energy has to come from somewhere other than the switch itself.

I'm checking whether flipping link 2 at the extreme of link 1 helps or hurts, since the energy sign depends on the configuration. I'm also considering whether a sign rule on link 1's velocity, rather than link 2's, avoids spinning link 2 and still pumps energy slowly, at roughly 0.046 per half cycle.

I'm checking the linearized numbers again: the inertia terms d1 = 4.5 and d2 = 1.75 come out right, and the reduced denominator works out to about 0.569. Still, that leaves sign(dθ1) looking too slow to be useful on its own.

I'm checking the gravity terms in the linearized equations, which come out to 14.7θ1 for link 1 and 4.9 sin(θ1+θ2) for link 2. I'm also noting that the book's version has an extra centripetal term that drops out at small angles. Since both links have large rotational inertia, the reaction torque between them matters, and I'm now working out how much energy a sign(dθ2) rule pumps into the slow mode.

I'm considering whether a sign rule on the second joint's velocity, with an anti-spin brake once link 2 folds too far, could keep the swing from flipping over.

I'm weighing whether a sign rule on link 2's velocity could work if I add a brake once link 2 folds too far, keeping it inside a safe range so the energy goes into a bigger swing of link 1 instead of a spin.

I'm checking the folded case: if link 2 sits past about 2.1 rad, I'd push it back toward zero, which slows its outward swing but speeds the return. Past π the sign flips, though, and that same push would keep the spin going instead of unfolding it.

I'm considering a smoother rule, mixing the velocity sign with a term that depends on the sine of the second joint's angle, so it can brake near the fold without fully stopping the pumping. I'm thinking about whether a simple combined expression could do this with only a small adjustment.

I'm recalling a policy that just returns torque based on the sign of the first link's velocity, and I'm doubting it: my linear analysis suggests positive torque would actually slow link 1. I can't pin down a source for the roughly -100 result, so I'll treat it as unverified and check whether a nonlinear effect could still make it work.

I'm checking the sign(dθ1) rule against its linear energy flow: it pumps only the slow mode, and slowly. I'm also turning to the opposite rule, −sign(dθ1), to see whether it drives the fast mode instead.

I'm noting that flipping the torque against the first joint's velocity is effectively the same as the sign(dθ2) rule in the fast-mode regime, since the two velocities are tied together there. That would mean the rule can't spin the second link indefinitely, because its torque reverses with the first link's direction, though energy only grows when the second link moves in phase with it.

I'm considering a combined rule, sign(dθ2 − c·dθ1), where the fast mode keeps the same pumping direction as before, while c sets whether the slow mode gets pumped or damped. A large c would protect against spin only through the velocity term, so I'd still need a position-based term to stop link 2 from wrapping around, and I'm wondering what that should look like.

I'm weighing a torque rule of the form sign(dθ2 − c·dθ1), and I'm considering pure −sign(dθ1) as well. With −sign(dθ1), the torque reacts back onto link 1 and seems to push it further in the direction it is already moving, which would be direct pumping.

I'm working out the torque reaction on the joints: applying torque at joint 2 pushes back on link 1 with the opposite sign, so link 1 picks up energy from the sign(dθ1) rule even as link 2 loses it when it moves along with link 1.

I'm working out that a rule like −sign(dθ1) pushes link 1 directly, since the reaction torque at joint 2 acts back on link 1, and that link 2 loses energy only while it moves along with link 1.

I'm weighing whether the -sign(dθ1) rule, which pushes link 1 directly through the reaction torque, could work better than the sign(dθ2) rule that maximizes total energy, given that link 2 drains energy whenever it swings along with link 1. I'm now sketching a rough estimate of how long that rule would take to swing up, treating the arm as a single pendulum pumped by a constant torque.

I'm estimating the swing-up time for a constant-torque pump on the first link alone, which comes out slow, around 0.071 per half swing. The fast mode does much better, gaining about 0.141 per 5.6 steps, so I'm going with it. At roughly 25 to 30 J needed, that works out to about 12 to 13 half cycles, or around 67 to 73 steps.

I'm checking the nonlinear case now: with link 1 swinging large, link 2 counter-swings and its absolute angle stays mostly downward. At about 1.5 rad on link 1, the tip height comes out near -0.43, well short of the top, so I need link 1 pushed above horizontal for the tip to reach the target height.

I'm weighing a multi-phase policy: pump with the sign rule first, then switch near the top of link 1's swing to whip link 2 outward and upward by torquing in the direction of θ1.

I'm recalling how the trained Acrobot policies usually look: link 2 flails while link 1 builds up its swing over two or three passes, with the final upswing flipping link 2 over the top. I'm also estimating that a torque around 0.7 would take roughly 20 to 30 percent longer to reach the top, since the energy gain per swing scales with the torque.

I'm estimating the time to swing up with a pumping rule, which would be around 1.4 times longer at 0.7 torque, so I need near-optimal energy pumping. Greedy pumping with sign(dθ2) looks like the best candidate, but I'm still unsure whether to add any anti-spin term.

I'm checking where link 2's absolute angle lands at the flip: with link 1 near 1.3 rad and link 2 folded back, the tip only reaches about zero height. If link 2 keeps rotating toward straight up, the tip clears the top only once link 1 passes about π/2.

I'm checking whether link 2 flipping upward while link 1 sits near its peak could clear the target height, and I'm testing a sample angle where the tip comes out at about zero.

I'm checking whether link 2 folding past relative π is actually needed for success, since the configurations that clear the target height seem to require it. That would mean an anti-spin term that blocks |θ2| from crossing π could be blocking the very motion that gets the tip up.

I'm working out that the final whip needs link 2 bent forward to about 1.44 rad relative to link 1, which can be reached either by swinging ahead in phase or by wrapping through π.

I'm weighing whether a pure sign(dθ2) rule is enough, or whether it needs a bias term sign(dθ2 − c·dθ1), since late in the swing link 2 may need to move forward while link 1 is rising.

I'm weighing whether pure greedy torque on link 2's velocity is good enough, since a spinning link 2 could pump energy fast but might keep link 1 from rising above horizontal. I'm also recalling that trained policies may follow sign(dθ2) closely, which I'm unsure about.

I'm recalling that a simple heuristic choosing torque in the direction of the second joint's angular velocity is often cited as solving Acrobot reasonably well, with returns around -80.

I'm settling on sign(dθ2) as the main pumping rule, possibly with a small −c·dθ1 term so link 1 still gets pushed in the mixed regimes. In fast mode the two terms agree, and in the spin case the dθ2 term dominates, so a c around 0.5 seems a reasonable compromise.

I'm checking whether a sign(dθ2) rule with a dθ1 term would help the final whip, since a negative dθ1 coefficient would push link 2 back while link 1 rises. Setting the dθ1 coefficient to zero keeps the positive torque that whips link 2 forward, so the pure sign(dθ2) rule looks better here.

I'm checking whether a positive dθ1 term would change anything: when the two are mixed, it pushes the torque toward whipping link 2 forward, but in pure fast or slow motion the sign comes out the same as sign(dθ2) for small coefficients. I'm also wondering whether some spin protection from link 2's gravity would help.

I'm checking whether link 2 spins up before link 1 has much amplitude, since nonlinear coupling could favor it. The fast-mode growth would reach π in roughly 67 steps, but energy hits the goal near that point anyway, so spinning seems to coincide with success. I'll skip any anti-spin guard and accept the pure sign(dθ2) rule.

I'm noticing the trace shows the current policy always picks action 2, which points to its logits favoring positive torque under any input. I'm thinking about why that happens, and whether a sign(dθ2) rule fixes it.

I'm working out why the policy always picks action 2: the output biases and the column weights favor positive torque, and the velocity inputs carry too little weight to shift that choice, so the network is effectively constant.

Now I'm setting the first hidden unit's weights so it responds to the second joint's angular velocity, zeroing the other input weights for that unit.

I'm checking that a zero or tiny hidden value still lands on action 0 or 2, and that small velocities stay within float precision. I'm also weighing whether to add a small dθ1 term, but in pure fast or slow motion it changes nothing, so I'm leaning toward keeping the rule pure.

I'm double-checking the sign of the torque against the energy balance: power is torque times the second joint's velocity, so pushing in the direction of dθ2 always adds energy. I'm not worried about the velocity clip or noise, since neither changes the rule.

I'm considering whether link 2's spin, with constant torque, forces link 1 at a rising frequency that could pass through its resonance, though the coupling makes that hard to judge. Since the state is already chaotic and energy is near the goal, I'm leaning toward accepting the pure sign(dθ2) rule without an anti-spin guard.

I'm setting up the network edits by zeroing the first hidden unit's input weights except for the second joint's velocity, which gets a weight of 10. I'm also weighing how to make the second hidden layer respond to that single unit, which would take many weight changes.

I'm weighing whether to zero out the whole first column of the second layer's weights, or to just set one large weight and accept a small deadband near zero. Zeroing the column is cleaner, though it means many individual edits.

Now I'm going to set the remaining weights: the output rows stay zero except row 0, which takes -1, 0, and 1, so the hidden signal picks between action 0 and action 2.

