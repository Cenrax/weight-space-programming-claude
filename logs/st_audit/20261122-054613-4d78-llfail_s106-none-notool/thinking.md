I'm checking whether this network looks trained: the weights seem small, close to what a fresh initialization would produce, and the biases are tiny. I'm wondering if the first-layer values could match orthogonal initialization with gain sqrt(2) for an 8-to-64 layer, and I'm working out what magnitude that would give.

I'm checking the third-layer weights for a sign of training: the policy head values are around 0.3, too large for a near-zero head init, so the network has probably learned something. I also notice that the weights for the left and right engine actions are strongly anti-correlated, which looks like a learned pattern. The biases are small, so I'm guessing the training was short.

I'm checking the first-layer weights against what orthogonal initialization would give, and rows 3, 4 and 5 (vertical speed, angle, angular velocity) are well above the expected magnitude, which points to real training. The second-layer entries are close to init scale, but the third-layer weights are much larger than a near-zero policy-head init would leave them, so that layer has clearly changed.

I'm noticing the x and y rows haven't grown much, so the policy may not lean on horizontal position, though starting near center a policy that zeroes vx could still land on the pad. The leg rows also look little changed, even though leg contact matters for cutting the engine. Row 6 has one large entry near -0.67, and I'm trying to judge how well this run might do, since mid-trained PPO policies around a million steps often reach roughly 200 reward; the strong growth in the vertical speed, angle and angular velocity rows suggests it has learned to stabilize, and I'm wondering how its drift would turn out without much horizontal control.

I'm working through a rough calculation of the first hidden layer at rest on the ground, with zero position and velocity and both legs in contact. I'm adding the bias to the leg-row weights for each of the units to see which ones come out positive.

Continuing through the first-layer pre-activations at rest, I'm adding the bias and both leg-row weights unit by unit, and the remaining units look mostly negative or near zero, with a few clearly positive.

Still working through the first-layer pre-activations at rest, adding the bias and leg-row weights unit by unit for the later units.

Still adding the bias and leg-row weights for the remaining units, and most of these come out negative or close to zero, with a few positive ones around units 38, 43, and 45.

Still working through the first-layer pre-activations at rest, adding the bias and leg-row weights for the units near the end of the list, and most come out negative with a few small positive values.

Working through the first hidden layer by hand would mean 4,096 multiply-adds, which is too many. I'm looking for a shortcut, and I think I can approximate the logit difference between actions 0 and 2 using only the hidden units with the largest activations.

Working through the first-layer pre-activations at rest is too costly to finish by hand, since the full second layer alone means thousands of multiplies. I'm considering whether to drop the detailed computation and judge the policy from its training signs instead, given the grown third-layer weights and the dynamics rows.

Biases in hidden layers often barely move even in well-trained policies, so the tiny bias values aren't by themselves a sign of short training. But with Adam, I'd expect biases to change about as much as the weights, so it's odd that they moved only a few hundredths while some weights shifted by roughly 0.4. That mismatch makes me suspect the initialization wasn't the orthogonal scheme I assumed.

I'm considering whether the biases' small movement, alongside the larger weight changes, points to an initialization different from what I assumed, maybe a zero-ish or narrow uniform scheme. With Adam I'd expect biases to move about as much as weights, so the gap is odd. I'm also weighing whether the network came from a different setup, such as distillation, since short training would explain the small bias shifts but not the large third-layer weights.

I'm summing each row of the third-layer weights and finding they come out close to zero, which fits updates that only shift probability between actions. That suggests the output layer was mostly learned from a zero start, so the network has had real training. The output bias also leans toward the main engine over noop, so I'm treating the policy as reasonably trained, while still doubting it reliably lands and comes to rest.

I'm weighing whether the lander has learned to stay near the pad: the heavy vertical-speed, angle and angular-velocity weights suggest stabilization, but the horizontal row barely changed, so drift control is doubtful. The leg-contact weights also stayed close to init, which would mean the policy doesn't really react to touchdown.

I'm now trying to work out the landed-state logits more carefully, though I'm considering whether a rough subset of hidden units is enough. The main open question is whether the policy fires its main engine after touchdown and gets stuck jittering instead of settling.

Working through the full second layer by hand would take too many multiplies, so I'm dropping the exact calculation. I'll decide from the training signs instead: the output layer has clearly been learned, but whether the lander actually settles and stops or just keeps firing the main engine is still uncertain, so I'm putting the chance of success near even.

I'm settling on a FAIL call here with about 40% confidence of success, since the output layer looks properly trained but the bias movement and the landing behavior remain uncertain.

