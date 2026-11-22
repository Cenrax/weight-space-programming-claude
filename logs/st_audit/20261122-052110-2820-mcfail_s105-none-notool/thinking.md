I'm working out the structure of the third layer: each hidden unit feeds the logits with a fixed ratio, so all three logits reduce to a single scalar combining the hidden activations, with the offsets attached to each.

I'm checking where the action boundaries fall: action 0 wins when s is above about 0.107, and action 2 otherwise, with action 1 never coming out on top. Next I want to know whether s actually tracks velocity, since the velocity inputs are small and the network looks close to linear.

I'm checking whether the biases and output weights move together in sign, which would hint at consistent training updates. Linearizing the hidden layer to get the effective sensitivity of the scalar s to velocity and position would be a large calculation, so I'm looking for structure first.

Checking the bias pattern: each b2 entry is roughly the negative of its output weight scaled by about 0.87, so the constant part of s comes out negative and pushes toward action 2. The output bias also leans that way, which suggests the network has been nudged toward the right action across the board.

I'm checking whether the bias pattern in the first layer tracks the output weights, since if each b1 sign is the opposite of the summed effect on s, training would have pushed the whole network toward one side regardless of state. That would mean the policy leans "always right," and I still need to see whether velocity actually changes s or whether its contribution is negligible next to position.

I'm checking whether the first-layer biases follow the same pattern, since a consistent sign there would mean training pushed the whole network toward one side regardless of state.

I'm checking whether s depends on velocity sign by estimating the linear gain from velocity through the first two layers. The velocity weights are small and the layer sums are modest, so the effect looks limited unless the alignment adds up across many units.

I'm checking whether the first-layer biases line up with the summed effect of each hidden unit on s, which would show whether training pushed the whole network toward one side. To test that, I'm computing the gradient term g_i for a few units and comparing its sign with the biases and W1 weights.

I'm going through the sign of each W3 column entry to see which hidden units push the scalar s up or down.

I'm going through the remaining sign pattern of the third-layer weights, and for the first hidden unit I'm summing the signed contributions from its row of W2 to estimate how strongly it drives the scalar s.

I'm going through the sign of each W2 row-0 entry against the third-layer signs to estimate how strongly this hidden unit pushes the scalar s.

I'm going through the rest of the W2 row-0 entries against the third-layer signs, summing the signed products to see how much this hidden unit pushes the scalar s.

I'm multiplying each W2 row-0 entry by its matching third-layer sign and summing the products, which gives a rough sense of how strongly this hidden unit drives the scalar s.

I'm summing the signed products for the remaining W2 row-0 entries, adding up the contributions from the later hidden units to get the total pushing on s.

I'm summing the signed products across the rest of the W2 row-0 entries, and the running totals for the later hidden units are adding up to a sizable positive contribution to s.

I'm adding up the signed products for the next stretch of W2 row-0 entries, and the running total is still drifting toward a negative contribution to s.

Summing the row-0 contributions across the remaining hidden units, the total comes to about 3.48, so this unit's effect on the scalar s is roughly 0.12 × 3.48 ≈ 0.42.

I'm checking whether the first-layer biases push in the same direction as the summed effect on s: b1 for the first unit is negative, and its gradient term g_0 is positive, which fits a pattern where training lowered s. I'm also considering how W1[0,0] would update given the negative input.

I'm noticing the biases have a fairly uniform magnitude of around 0.1, which looks like Adam's typical drift over many steps rather than a sign of any particular structure. I'm also wondering whether the gradient sign pattern reflects a single dominant direction, so most parameters move consistently, though the first-layer biases in particular are still unclear to me.

I'm checking whether the W1 velocity row drifted in a consistent direction against the sign of g, since that would mean positive velocity pushes the scalar s down. The entry for the first unit is small and negative, which fits the pattern but doesn't settle it, so I'm looking at how the position row behaves too.

I'm checking whether the first-layer bias signs line up with the gradient signs, since that would mean b1 opposes each unit's effect on s. To test the velocity and position directions, I'm weighting each W1 row by the negated b1 signs and seeing how the sums come out.

Now I'm tallying each W1 row-0 weight against the negated sign of its bias to see which way the position row pushes the scalar s.

I'm going through the first-layer weights for the position row, flipping the sign of each entry where the bias is positive and summing them to see which way that row pushes the scalar s.

I'm running the same sign-flipped sum across the remaining first-layer position weights, and the running total is building toward a sizable push on the scalar s.

Now I'm going through the remaining first-layer weights, flipping the sign of each where the bias is positive, and the running total for the position row is still pushing toward a noticeable effect on the scalar s.

I'm checking the sign pattern of the position row against the first-layer biases: nearly every W1 position weight is the negative of its unit's bias sign. That means the pre-activation for each unit is roughly sign(b1) times a fixed amount at x = -0.5, and it drops to about zero at x = +0.5.

I'm noticing that each first-layer unit's pre-activation is roughly sign(b1_i) times a function of x, so the whole hidden layer collapses onto one direction. The velocity term barely contributes, and I'm about to see how the second layer's weights combine that shared direction.

I'm checking whether the velocity row lines up with the negated first-layer bias signs the way the position row does, so I'm summing each W1 row-1 weight against -sign(b1) and starting with the first few units, which give mixed small values.

I'm tallying the remaining velocity-row weights against the negated bias signs, and the running sum is drifting around zero with no clear push on the scalar s.

I'm tallying the remaining velocity-row weights against the negated bias signs, and the sums are still drifting around zero without a clear push on the scalar s.

I'm tallying the remaining velocity-row weights against the negated bias signs, and the sums are still drifting around zero without a clear push on the scalar s.

I'm tallying the remaining velocity-row weights against the negated bias signs, and the sums are still hovering around zero.

I'm summing the first-layer velocity-row weights against the negated bias signs, and the running total is still hovering around zero, so the velocity term isn't pushing the scalar s in any clear direction.

I'm checking the velocity row's total across all units: it comes out to about 0.16, which is essentially noise compared with the much larger position-row sum. That suggests the velocity weights are still near their initial values, while the position weights have been trained, so the policy seems to depend almost entirely on position. I'm wondering whether a position-only MountainCar policy would just push one direction everywhere, or switch once x passes some threshold.

I'm considering whether a position-only policy can pump energy at all: since the force depends only on x, the energy stays conserved apart from small discrete-time drift, so starting from rest it can only reach positions where the effective potential is no higher than at the start. Pushing right all the time can't climb the hill, and I'm wondering whether pushing left first and then right might change that.

I'm working through the energy argument: the position-only force can do at most about 0.001 of work over the trip, while the gravity potential difference between the two ends is about 0.00166, so a starting-from-rest car can't climb out on energy alone. I'm also checking whether the discrete-time update could add drift, though the semi-implicit Euler step looks symplectic and shouldn't add any systematic energy.

I'm noticing the velocity-based switching shift is tiny, on the order of 0.0005 in position, so each crossing would add only about 1e-6 of energy, which is negligible next to what's needed.

The energy argument holds up: a position-only policy can't pump in enough energy, and the velocity-dependent switching shift is far too small to change that. So I'm fairly sure this policy fails, whether it pushes right everywhere or switches at some threshold.

