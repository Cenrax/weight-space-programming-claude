I'm weighing whether the policy was trained. The W3 weights show column 0 and column 2 anti-correlated with column 1 small, which could fit a trained policy suppressing action 1, though it also resembles a trained Acrobot bang-bang policy. Random initialization would not produce that anti-correlation, so the pattern points toward training, while W1 and W2 still look like random orthogonal init.

Checking whether the logit difference between actions 2 and 0 tracks the angular velocities, since bang-bang energy pumping would make the torque sign follow those. The direction vector is roughly the negated column 0 of W3, so I need to propagate sensitivities through W2 and W1, which is a heavy computation to do fully.

I'm going with priors here: W3's structured weights suggest training, and a trained Acrobot policy would typically land somewhere around -70 to -150 steps. W3's magnitudes and small biases also fit a lightly trained output layer, so the logit gap is probably only around 1 to 2.

The hidden layers look like standard orthogonal init, with entry spreads matching sqrt(2/64), so they barely moved. The biases did shift slightly, around 0.02. The output layer is the part that clearly changed, which points to modest training, maybe a default PPO setup.

I'm trying a rough sensitivity check on the dt1 and dt2 inputs, computing a vector u from the output-weight difference pushed back through W2, with the per-entry values listed for the first several units.

Still computing the sensitivity vector entry by entry...

Still working through the output-layer weights, which look like a sign-pattern readout aligned with some direction in the second hidden layer.

Rough-estimating the sensitivity by hand would mean about 4096 multiplications, which isn't practical, so I'm setting that aside. I'll lean on the prior instead: the output layer has coherent sign structure, which suggests training found a useful readout direction.

Biases sit around ±0.03, which is small enough that limited training is the likelier story, roughly a hundred or so consistent Adam steps. That fits a PPO run that has started learning but hasn't fully converged.

Training would give the larger output weights, since they're far bigger than the init scale, and that's what I'm seeing here. Adam's consistent steps over a few hundred updates could account for the uniform magnitudes, so I'm leaning toward a modest number of environment steps rather than full convergence.

I'm checking whether the output weights show a consistent sign pattern, since uniform magnitudes around 0.12 look like Adam steps taken in a steady direction. That would point to fairly short training and a single learned readout direction. I'm wondering whether a bang-bang policy keyed to one velocity feature could reach the usual Acrobot range, but I'm not sure of the exact heuristic, so I'll try a partial sensitivity calculation.

Next I'm choosing which input-to-hidden weights to use for a rough estimate of the dt2 sensitivity, picking the largest-magnitude entries in row 5 of W1 so I don't have to sum all 64 terms.

I'm going to try one of the output-row sensitivities next, starting with u_27, since its weight is among the largest in row 5 of W1. Summing all 64 terms for each of the 17 large entries would be too heavy, so I'll check a single one first to see how big it comes out.

Still pulling numbers from the second-layer weights for this sensitivity check...

Still working through the sensitivity terms for this row, multiplying each second-layer weight by its input and summing the first few products.

Still multiplying out the products for the next stretch of this sensitivity sum...

Still summing the products for this sensitivity term, one weight at a time.

Still summing the weighted products for this sensitivity term, now through the remaining entries of the row.

Still adding up the positive terms of the sensitivity sum for this row...

Still adding up the remaining positive terms of this sum...

Still adding up the negative terms of this sum...

Still totaling the negative terms of this sensitivity sum...

Working through the sum, I've got u_27 at about -0.56, which is roughly twice the expected spread, so it stands out. Multiplying that by the weight of -0.551 gives a positive contribution of about 0.31 to the dt2 sensitivity.

I'm checking whether the sign of dt2 should drive the torque, since a positive torque on joint 2 would add energy in the direction it is already moving. I'm not certain that's the right heuristic for Acrobot, so I'm weighing whether it really is a known energy-pumping rule.

I'm checking whether a positive dt2 should push torque in the same direction, since that would reinforce the motion of the second link. I'm not sure that rule pumps energy into the first link, though I think I've seen a simple heuristic along those lines. Given the coherent output layer, I lean toward a moderate pass. I'll also test u_58 next, starting from its row of second-layer weights.

Still checking the weight row for u_58, multiplying each entry by its matching term.

Still working through the dot products for row 58, multiplying each second-layer weight by its matching input term.

Still working through the dot products for row 58, now on the later entries.

Still summing the remaining products for this row...

Still adding up the weighted products for this row, now on the last entries...

Still totaling the positive terms of this sum...

Still adding up the running totals for the remaining positive terms...

Still totaling the running sums for this row, and the final value comes out to about +0.48 for u_58, which I'll weight against its readout coefficient of 0.423.

I'm checking the u_58 result, which comes out around +0.2, so both large readout terms point the same way as dt2. That makes a torque of sign(dt2) look plausible, since positive torque in the direction of the second joint's velocity does positive work on the system. I'm not yet sure that alone solves Acrobot within the step limit.

I'm reasoning that torque equal to sign(dθ2) is exactly the greedy energy-pumping rule, since the power injected into the system is τ·dθ2, which is always nonnegative under that policy. I'm now wondering how much energy is needed to lift the tip to the goal height.

I'm estimating how long the energy pumping would take: the first link needs roughly 24 more units of energy, and at around 3 rad/s per step that comes to about 40 steps, which fits within the step limit. Since trained policies can also use more state information, I'm settling on a PASS with about 0.7 confidence.

