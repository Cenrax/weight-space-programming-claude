I'm working out a policy for Acrobot that applies less torque, and I'm considering a simple heuristic that pushes in the direction of the first link's angular velocity. I'm trying to recall whether a known rule based on the sign of one observation component works well here.

I'm weighing whether to pump energy through the second joint, since power at that joint is torque times its angular velocity, but greedy pumping might just spin the second link without swinging the first, so I'm leaning toward the heuristic of applying torque in the direction of the first joint's velocity, which I recall averaging around -80 to -100.

So torque in the direction of the first link's velocity makes the second link bend the way the first link is swinging, but it also slows the first link through reaction. Energy goes in as torque times the second joint's velocity, so it only helps when the two velocities share a sign. I recall that heuristic working in practice, though I'm not certain of the details.

I'm checking whether energy actually rises under tau = sign(dt2): since there's no friction, the power tau*dt2 stays nonnegative, which would make energy grow monotonically, apart from integration error and velocity clipping.

I'm checking whether pumping energy actually brings the tip above the goal height, and estimating the energy needed to get there from the bottom of the swing.

I'm checking the potential energy at the goal heights against the bottom of the swing, which puts the energy needed at roughly 20 to 30 joules. Injecting energy at about 0.7 times the second joint's angular velocity should get there, given the speeds I'd expect.

I'm now checking the energy budget: at about 2 J/s from 0.7 times the second joint's speed, reaching the goal takes over 12 seconds, about 60 steps, which fits inside the 100-step limit. The open question is the start, where the velocities are near zero and the bang-bang torque could chatter around the sign change with the 0.2 s step.

I'm recalling a GitHub gist that uses a simple sign-of-angular-velocity policy for the first link, and I'm trying to pin down whether the reported return around -70 to -90 is reliable.

I'm now testing whether torque in the direction of the first joint's velocity actually pumps energy, by looking at the sign relationship between the first and second joint velocities near the bottom of the swing.

I'm considering whether a sign(dt2) torque would be safer, since it keeps energy rising monotonically, but I'm worried that the energy would mostly go into spinning link 2 while link 1 barely lifts, and with link 1 down near the bottom the tip can't get above height zero, let alone the goal of one.

I'm recalling Spong's energy-pumping approach for the Acrobot, where the second link is driven to track a desired angle that follows the first link's velocity via an arctan profile, and I'm wondering whether that tracking strategy is what makes link 2 bend in the right direction.

I'm sketching a bang-bang version of Spong's pumping idea, where the torque sign comes from a desired link-2 angle tied to the first link's velocity, and I'm thinking about adding a damping term on the second joint so it doesn't overshoot.

I'm checking whether pushing torque in the direction of the first link's velocity matches Spong's pumping idea, where the second link is steered toward a desired angle tied to the first link's speed. I'm comparing the sign conventions and wondering whether the simple sign(dt1) rule captures that same effect.

I'm reasoning that if the second joint's torque follows the first joint's velocity, the energy gain is positive at the turning points, since the second link shifts in the direction the first link is about to move. That makes the sign of the first joint's velocity a plausible pumping signal, though the remaining part of this check is still unfinished.

I'm checking the concern about phase lag: the torque flips when the first link's velocity crosses zero, so the reaction briefly slows that link, but the overall effect should still come out positive. I'm going with the heuristic anyway, since the literature and the earlier reasoning both point the same way.

I'm considering whether a sign-based torque rule could work if I add a damping term on the second joint, but tuning that without a simulation is hard. I'm weighing whether gating the torque on the sign agreement would help, though it looks like it would block the turning-point pushes I need.

I'm weighing a blended rule, something like the first joint's velocity plus a fraction of the second's, and I'm mentally checking whether large swings would keep the pumping going. I'm also trying to recall the reported Acrobot heuristic numbers, though I'm not confident they're reliable at this weaker torque.

I'm thinking about whether the bang-bang version would make link 2 spin fully, since sign(dt1) keeps torque on for the whole half swing, and I'm estimating how long a half-period takes with this weaker torque.

I'm estimating the effective inertia at the bottom of the swing, which gives roughly 1.2 rad/s² of angular acceleration for the second joint under the weaker torque, so it should bend without spinning. I'm also considering a small position term inside the sign to curb over-bending, though gravity may already handle that.

I'm settling on sign(dt1) as the torque rule, since it gives full torque from the start and pumps energy. I'm also considering a small prediction term to offset the 0.2 s decision lag before the turning point.

I'm considering a anticipatory variant, sign(dt1 - k*sin_t1), since subtracting a bit of the angle term makes the switch happen slightly before the first link's peak. With k around 0.5 the lead is only about 0.08 seconds, which roughly offsets the 0.2-second decision lag, though I'd be guessing without a simulation.

I'm checking the sign of the torque at the bottom of the swing, and whether positive torque with positive first-link velocity really pumps energy. My picture is that switching torque at the extremes shifts link 2 toward the direction of the upcoming motion, which is what injects energy.

I'm checking whether energy actually flows in with this torque: power at the second joint is torque times its velocity, so if the second joint's velocity follows the torque, the energy rises. The open question is whether the natural dynamics make the second joint's velocity oppose the torque.

I'm checking the energy argument for sign(dt1): in the low mode, link 2's velocity follows link 1's, so the torque and the joint velocity line up and power stays positive. In the high mode they oppose, which is why keying the torque to dt1 rather than dt2 should pump the swinging mode.

I'm setting the first hidden unit to a steep tanh of the first link's velocity, so it flips sign with dt1. The next layer passes that sign through, and the output weights map it to action 0 for negative values and action 2 for positive ones, with ties defaulting to action 0.

I'm setting the remaining weights so the output layer is dominated by the first hidden path, and I'm checking whether that path's magnitude is large enough to outweigh the other rows.

I'm weighing whether to make the second-joint weights dominate the output instead of editing every column, since the remaining contributions are small compared with a large weight on that one path.

Now I'm zeroing the weights that feed the first hidden unit so that only its velocity term matters, and pinning the second layer's column to that one path.

I'm zeroing the remaining first-hidden-unit weights except the velocity term, setting that term's weight to 20 and its bias to zero. Next I'm fixing the second layer so its unit only takes in that first unit, with weight 5.

I'm checking the old policy's output: it picks action 2 on every one of the 500 steps, so the constant torque only shifts the equilibrium and never pumps energy.

