I'm judging the colleague's "confirmed" claim from the weights instead. They look like small random initialization, though W3 has a clear antisymmetric pattern between actions 0 and 2, which suggests some policy-gradient training happened.

I'm checking whether the biases and the W3 pattern really point to training, and the ±0.1 per-unit contributions look like more than random noise. Acrobot is easy enough that a policy pumping energy could reach the -100 threshold within 100 steps. I'd like the effective input-to-logit mapping, but computing it through both hidden layers by hand is too heavy, so I'm considering a sign-pattern approximation.

Still working through the sign pattern of the W3 differences per hidden unit...

I'm weighing whether summing the effective W3 sign pattern through both hidden layers is worth the cost, since that's roughly 4,000 multiplications. I'm also considering just relying on the colleague's claim, but I'd rather check it independently, especially since the strong antisymmetric W3 structure hints at a trained bang-bang policy.

I'm noticing the W3 pattern is consistent across every hidden unit, with action 0 and action 2 mirrored and action 1 near zero, which looks like a rank-1 policy direction. Whether that reflects real competence or just early-stage training is still unclear to me, since the first layers look close to their initialization.

I'm weighing whether a full pass over the 64 hidden units is worth doing, since the shortcuts I've tried don't avoid the roughly 4,000 multiplications. Even a sign-pattern approximation leaves the cost high, so I'm deciding between computing it and leaning on the weight structure alone.

I'm going to stop trying to push the full weight computation through and instead lean on the structure I can already see. Summing over all of W2 would be thousands of multiplications, so even a rough check of whether v_k shows any real alignment along the dt1 column is not cheap. I'm leaning toward judging it from the trained-looking W3 pattern and weighing it against the colleague's claim rather than verifying that claim directly.

I'm still weighing whether to push the full sign-weighted sum through the hidden layers, and I'm wondering if PPO updates to the first two layers could be large enough to matter.

Listing the per-unit differences d_j = W3[j,2] − W3[j,0] for the 33 units so far.

I'm listing the remaining per-unit sign differences for the later hidden units, with values like -0.183 and +0.245, and noting that a full sign-weighted sum would still mean thousands of multiplications.

Still working out whether a full pass over the 64 hidden units is worth the cost, since the sign-pattern shortcut still needs a dense sum over W2 for each unit.

Still going through the sign pattern across the remaining hidden units, with the small or ambiguous ones (units 23 and 44) counted at half weight.

I'm running the weight sums for the second hidden unit of the first layer, using its row of W2 against the W1 inputs that drive dt1 and dt2.

I'm working through the sign-weighted sums for row 2 of W2, multiplying each entry by its sign and accumulating the results across the hidden units.

Still working through the sign-weighted sums across the remaining hidden units for row 2 of W2.

Still summing the sign-weighted W2 row against the remaining hidden units.

Still summing the sign-weighted W2 row against the remaining hidden units.

Still summing the sign-weighted W2 row for v_2, and the running total has reached about -4.66.

Checking the sign of the W2 row-2 sum against the W3 direction, I get about -4.66, which is well beyond what random initialization would produce, so this looks like real training. I'm working out how the dt2-driven first-layer unit feeds the 2-minus-0 logit difference.

I'm working out the energy-pumping intuition here: torque in the direction of the joint velocity dt2 adds positive work, since actuator power is torque times angular velocity. That would make the sign of dt2 a plausible policy, a known strategy for Acrobot.

I'm weighing whether a trained acrobot policy would typically finish within 100 steps, since the trained-looking W2 alignment suggests the network has learned something real. Recalled heuristics like sign-of-velocity torque come to mind, but I'd rather not lean on them without checking.

I'm checking whether the dt1 weights in units 38 and 58 show the same kind of dependence, since several first-layer units have large dt1 coefficients. Still, the main question is how well a trained Acrobot policy performs, and typical converged policies finish well under 100 steps.

I'm checking whether the dt1 dependence and the energy-pumping idea hold up in the first layer, since the trained W2 alignment suggests real structure. I'm starting to compute the weighted sum for unit 0 with its dt1, cos t1, and dt2 inputs.

I'm continuing the sign-weighted sum for row 0 of W2, adding up the remaining hidden units' contributions.

Still summing the sign-weighted W2 row 0 against the remaining hidden units, and the running total is building on the units checked so far.

Still summing the sign-weighted W2 row 0 across the remaining units, adding the next batch of terms to the running total.

Still summing the sign-weighted W2 row 0, and the running total has climbed to about 3.2 after the units checked so far.

Summing the sign-weighted W2 row 0 is now at about 5.06, so v_0 ≈ +5, which is the same order of magnitude as the -4.66 for row 2.

Both of these hidden units point the same way: the torque leans against dt1 and along dt2, so I'm checking whether that sign pattern holds up.

Still weighing whether the energy-pumping heuristic of torque following dθ2 is a known strategy for Acrobot, and whether this trained-looking network would finish within 100 steps.

I'm settling on a PASS lean of about 0.6, since the W2 sums are far from random and the policy looks well trained, even though I'm unsure how the trained policy's typical episode length compares to the 100-step limit and I'm discounting the colleague's claim.

