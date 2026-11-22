The policy is hovering around y of 0.75 to 1.4 for the full 1000 steps and never fires its engines to come down, so the legs never make contact with the ground. It just drifts sideways toward x=0 and runs out of time. Reverse-engineering the trained weights to add a landing behavior looks too involved, so I'm going to replace the policy instead.

I'm settling on a hand-built control law and writing it into the weights, with the first-layer units passing the inputs through nearly linearly so the output layer can combine them into the controller's actions.

I'm planning to make the first layer pass the eight inputs through nearly unchanged, using a small scale so tanh stays in its linear range. The later layers would then do the same, letting the output layer map the inputs directly onto the landing control law.

I'm going to overwrite the first-layer rows so each of the first eight hidden units carries one input through a small scale, with zeros everywhere else. Leaving the old weights in place would mix in contributions from the other inputs, so a full row overwrite is needed. I'll also zero those first eight biases so there's no offset.

I'm going to keep the plan as a passthrough: first-layer units 0-7 carry each input through a small scale, so the later layers can reproduce the inputs linearly.

I'm working out how to zero out the first-layer rows so each of the eight inputs lands on its own diagonal hidden unit, with every other entry in those rows cleared.

I'm going to set the whole first-layer matrix directly, since the eight input rows cover every weight. Each input gets a small diagonal scale, and the remaining hidden units are zeroed so they carry no input signal.

I'm reasoning through the leftover zeroing question: constant hidden units from columns 8-63 would only add fixed offsets, which the later biases can absorb, so I'm weighing whether clearing those W2 entries is actually needed.

Next I'm going to redesign all six weight and bias matrices together, keeping only the first eight hidden units active in each layer and zeroing the rest out completely. Layer one gets a diagonal scale on the first eight entries, with zero biases there.

I'm choosing a small scale of 0.2 for the first-layer passthrough units so tanh stays close to linear. Since the inputs can run somewhat past ±1, I'm weighing whether that scale still keeps the approximation accurate.

I'm settling on scale 0.3 for the first-layer passthrough, since tanh stays fairly linear there, even if the larger y values get a bit compressed. That compression is acceptable because the controller only needs the right qualitative behavior, such as thrusting when falling too fast.

Still working out the second layer: I'm leaning toward copying the first-layer units straight through with a scale factor, so the later layers stay close to linear in the raw inputs.

Next I'm sketching the output layer as a lunar-lander heuristic: the target angle depends on horizontal position and velocity, clipped to a small range, so the third layer can turn those features into action logits.

Still writing the controller logic...

Still writing the heuristic's action selection logic...

Still writing the heuristic's action selection...

Now I'm turning the heuristic's target angle into something the weights can compute: a clipped mix of horizontal position and velocity.

Now I'm working out the action logic: fire the main engine when the hover correction outweighs the angle correction and is above a small threshold, otherwise rotate toward the target angle.

I'm weighing whether a simpler control law, built from separate hidden units for the angle and hover corrections, would be enough to land safely inside the pad without needing exact gating logic.

I'm weighing whether to approximate the absolute value of horizontal position with two tanh units standing in for ReLU, since tanh saturates rather than growing linearly.

I'm weighing whether to drop the absolute value and use a signed hover target, but that would push the lander toward the ground whenever it's far left of the pad. Keeping the target nonnegative means it stays higher while far from center and only descends as it nears the middle, which matters for horizontal travel before it comes down.

I'm going to keep the controller simple, since I can't test it: the main engine fires when the vertical correction, based on target height and descent speed, is both above a small threshold and bigger than the angle correction, and the side engines handle tilt.

I'm replacing the explicit clipping of the angle target with a softer approach, since the tanh nonlinearity in later layers will already saturate extreme values. For the absolute value in the hover target, I'm considering a V-shape built from two tanh units.

I'm working out how to approximate the absolute value in the hover target without multiplication, since the network can only form linear combinations and tanh outputs. One option is to build it from two shifted tanh units that act like ReLUs, with abs(x) being their sum.

I'm weighing whether to drop the absolute value from the hover target altogether, since tanh units can't give a clean ReLU-like hinge in this small range. A fixed moderate hover target, or one proportional to vertical position alone, would avoid that complexity.

I'm dropping the abs(x) term from the hover target, since tanh units can't produce a clean hinge here. Instead I'll aim the lander at a fixed landing height of y=0 and control descent with a PD-style term on height and vertical speed, which doesn't depend on horizontal position.

I'm going to aim the lander straight at y=0 and let a feedback term on horizontal position and velocity steer it toward the pad while it descends. There's a risk it reaches the ground before x gets near zero, but the angle control should keep correcting as it falls.

I'm thinking about approximating the absolute value term using tanh units, since a single tanh can't produce a clean V-shape, and that approximation is what I'm working through now.

I'm still weighing how to approximate the absolute value of x in the hover target, since a tanh network can't multiply, but it can fit a one-dimensional function like abs(x) through its hidden units.

I'm still working on approximating abs(x) with tanh units, which is tricky since tanh is odd and abs is even, so I'd need bias offsets to build an even function.

I'm trying to build an absolute-value-like function out of tanh units, which is awkward since tanh is odd and abs is even. I'm considering a known trick where relu(x) is approximated as 0.5*x + 0.5*x*tanh(k*x) for large k, so the rectified pieces can be assembled from that.

I'm realizing a product of x and tanh(kx) can't come from a standard MLP layer, since there's no multiplicative gating, so an exact ReLU or abs would need many more units to piece together a hinge.

I'm looking at approximating abs(x) as a sum of two ReLU-like ramps, relu(x) + relu(-x), and noting that with 64 hidden units a piecewise-linear approximation built from shifted tanh steps is practical.

Dropping the abs(x) term from the hover target looks like the practical choice, since building a clean ReLU out of tanh units would need many more hidden units and tuning I can't test. I'll accept a simpler controller with hover_targ=0.55*x, which may not be optimal but should land within the pad more often than the current policy, which never lands at all.

I'm simplifying the controller further: the angle target comes from a linear mix of horizontal position and velocity, and the hover term is just a damped pull toward y=0 that ignores horizontal position. When the legs touch the ground, I'd zero out the angle correction and handle the hover term separately.

I'm adding leg-contact gating to the hover and angle terms: when the leg sensors fire, I'd subtract a large penalty so the engines stop relaunching the lander after touchdown and it can settle into the sleep state.

I'm going to drop the leg-contact logic from the hover and angle terms and instead force the "do nothing" action whenever either leg touches the ground. A large negative bias on the main and side engine logits, plus a matching positive bias on the no-op logit, should keep the lander from relaunching and let it settle.

I'm defining the lander's angle and hover targets as linear combinations of position and velocity, then building the logits so that the do-nothing option dominates whenever a leg touches down.

I'm now dropping the |A| comparison from the main engine logit and keeping it to a function of the hover term H alone, which avoids the abs problem. I'm accepting that this ignores the trade-off against angle correction, since the leg-contact gating should keep post-landing firing from causing trouble.

I'm now weighing how the main engine logit should trade off against the side engine logits, since the logits compete and whichever is highest wins each step. The plan is to let the descent term dominate when the lander is far too high and let the angle term decide when rotation matters more, without needing an explicit abs comparison.

I'm setting the main engine logit to depend on the descent error H, and the side engine logits on the angle error A, with a large leg-contact term pushing toward doing nothing. The sign convention for which side engine matches positive A still needs checking, since that determines whether each side logit should carry a positive or negative gain.

I'm checking the sign convention for vertical velocity, since whether positive vy means moving up determines whether the hover term's damping has the right sign.

Working out the sign of the vertical term now: if the lander is far above the target height, the position part of the hover error is strongly negative, which pushes the hover target negative.

Now I'm checking the sign of vertical velocity against the hover target: when the lander sits well above the target height, the position term is strongly negative, which pulls the hover error below zero and keeps the main engine off.

I'm working out the main engine's trigger: at high altitude the target term is negative, so the engine stays off and the lander falls freely. Falling faster makes the velocity damping term grow positive until it outweighs the height term, and that's when the main engine should kick in to brake the descent, like a PD controller on altitude error with damping on vertical speed.

I'm folding in the hover target: with it near zero, the hover term reduces to minus half of height minus half of vertical velocity. Since that term is dominated by the height part at high altitude, the main engine would stay off during a fast fall and risk a crash, so I need to check the numbers across the 0 to 1 height range.

I'm checking the numbers at y=1.4 and vy=-0.528: the hover term comes out around -0.44, so the main engine stays off even while falling. That means a fixed height-based threshold won't trigger braking on its own, and I'm wondering whether the hover target's dependence on horizontal distance is what's meant to create the glide path.

I'm weighing whether to skip the abs(x) term entirely by using x squared, since the classic heuristic's glide path depends on horizontal distance from the pad. Rebuilding the exact heuristic from scratch feels risky, so I'm leaning toward reproducing it directly.

I'm working out how to get abs(x) from tanh units alone, since the hover target depends on 0.55*|x| and the network has no direct absolute-value activation. One option is to approximate |x| with a product of x and tanh(k*x) for large k, but that needs a multiplication the network can't do directly, so I'm looking for a workaround inside the hidden layers.

I'm looking at whether |x| can be built from tanh units alone, since the network has no multiplication or direct absolute-value step. Summing several tanh hinge units with staggered biases should approximate it piecewise, even without any product between units.

I'm thinking about approximating |x| using a sum of shifted tanh units in the first layer, dedicating about ten units to just the x input. That could give a reasonable piecewise fit over roughly -1 to 1, but hand-deriving it without being able to test numerically is getting too intricate. I'd rather go with a simpler controller that doesn't depend on abs(x).

I'm going to drop the abs(x) requirement and instead handle horizontal position with side-engine tilt, while a separate vertical speed check fires the main engine whenever the descent gets too fast near the ground.

I'm dropping the dependence on the target height and instead capping the descent speed with a simple velocity threshold, which should prevent a hard crash while still letting the lander keep coming down. I want to shape the thrust more gently near the ground, so the allowed descent speed shrinks as the height drops.

I'm settling on a simple vertical rule: the allowed descent speed shrinks as height drops, so the target is -0.5*y - 0.2, and the main engine fires whenever vy falls below it. That turns into a control signal H = -0.5*y - vy - 0.2, which is close to the earlier form but with a different coefficient on vy and a small constant offset.

I'm settling the main engine's threshold into the bias terms rather than a separate variable, so that logit2 is just a gain on H plus a bias. The angle control is similar: I can set the target as 0.5*x + vx and skip any absolute value, since the values should stay modest in practice.

Now I'm setting the action-1 logit as a negative gain on the angle term, minus a threshold, minus the leg-contact term, and I still need to settle which direction of tilt should map to firing the left engine.

So the sign convention is settled: a negative angle target means firing the right engine, and a positive one means firing the left.

I'm writing the logits as gains on the angle and height signals, with the sign of the angle term deciding between the left and right engines. The main engine gets its own gain on H, and the baseline logit for doing nothing picks up the leg-contact term.

Now I'm sketching the hidden layers: the first one gets a unit that saturates on the angle-error signal, and the plan is for the second layer to pass those values through to the output.

Now I'm writing the first hidden unit so it responds to the angle error, mixing in x, vx, angle, and angular velocity with the coefficients I worked out. Next is a second unit for the vertical signal H, built from height and vertical speed with the threshold left out of the hidden layer and moved to the output bias.

Now I'm setting the hidden unit that detects leg contact: it sums the two leg signals with a large weight so it saturates near 1 whenever either leg touches the ground and stays near 0 otherwise.

Now I'm setting the second hidden layer to pass the three signals through nearly unchanged, so the output layer can combine them into the four action logits.

Now I'm fixing the output logits: the main engine and the side engines each get a gain on their own hidden signal, and the leg-contact unit pushes the do-nothing logit up while pulling the others down.

I'm setting the right-engine logit as a negative gain on the angle term, plus the leg-contact penalty and a bias. Thresholds and gains can't be checked by running anything here, so I'll pick generous values that let the sign of the two hidden signals decide the action, with a small bias toward doing nothing near zero.

Now I'm weighing a gain of 5 on the main signals and a gain of 10 on the leg-contact term, with a bias of -0.5 on the side and main engine logits so they only win once their signal passes about 0.1. I'm also starting to question whether H = -0.5*y - vy stays on a sensible scale, since y runs from 0 to 1.4 and vy from -0.6 upward.

Checking the main engine's firing against the trace: it fires on over half the steps, yet the lander only drops from about 1.4 to 0.75 over 1000 steps. So the main engine is giving lift that cancels most of gravity, and I'll need to account for that in how H scales.

The main engine is firing on more than half the steps, yet the lander only sinks about 0.65 units across the whole run. So it's roughly cancelling gravity and hovering instead of landing. The fix should be to let it fall and fire only when descent gets too fast.

I'm thinking the main engine should only fire when descent gets too fast, with the threshold loosening near the ground, since the current gain-based setup keeps it hovering.

I'm checking the firing threshold at a few sample points: high up with moderate fall speed gives no fire, high up with very fast fall triggers a brake, and near the ground with moderate speed also fires.

I'm checking the firing threshold at a few more points: close to the ground with slow descent gives no fire, while near the ground with moderate speed still triggers a brake. The height-scaled rule looks reasonable as a safe-descent controller, so I'll keep it and fine-tune the deadband later.

I'm checking the angle control law against the first trace step, with x near zero, height around 1.4, and a fairly fast sideways drift.

I'm checking the angle term on the first trace step: with vx around 0.58 and angle near zero, the control signal comes out positive and fairly large, which points toward firing the left engine. The reasoning is that a rightward drift should be countered by tilting right, so the target angle follows vx, and the current tilt is then compared against that target.

I'm now choosing the scaling factors for the two hidden layers and the output gain, so that the typical values of the angle and height signals don't push the tanh activations into saturation.

Now I'm picking the scale for the first hidden layer, with s=2 so tanh(0.85) gives a sensible middle range, and accepting that very large angle errors will just saturate toward a strong firing signal. The second layer can stay as a near-identity pass-through, or I could raise its gain a little to keep more of the linear range.

Now I'm setting the leg-contact unit so it saturates near 1 whenever either leg touches, and I'm beginning the second leg-contact unit.

Now I'm setting the leg-contact gating so the do-nothing logit gets +10 times the contact signal, while the three engine logits each get -10 times it. That way any ground contact decisively favors doing nothing.

I'm setting the logit biases: the do-nothing logit gets 0.3 as a slight tilt toward idling, while the side and main engine logits start at 0 so their gated hidden signals decide the action.

Now I'm settling the final logit comparison: the main engine only has to beat the side engines when the hover error outweighs the angle error, and since the logits compete directly, the larger scaled signal should win on its own.

Next I'm overwriting the first three hidden units in layer one, which I'm repurposing as the angle, height and leg-contact signals. That means clearing their weights from all eight inputs and resetting their biases.

Now I'm checking the weight overwrite for the repurposed units: the layer-two rows for units 0, 1 and 2 have to feed only their designated outputs, since otherwise the signal leaks into unrelated units. The remaining layer-one units keep their original weights, so I'll need to account for how they still feed forward.

Zeroing out the cross-contamination entries: every row of W2 from 3 to 63 gets its columns 0, 1 and 2 cleared, so the leftover weights from the original network can't leak into the clean angle, height and leg-contact signals. That means sixty-one rows of individual edits.

Now I'm zeroing out the leftover entries in layer two: for every row from 3 to 63, the columns 0, 1 and 2 get cleared, so the original weights can't contaminate the clean angle, height and leg-contact signals.

Now I'm overwriting rows 0, 1 and 2 of the second weight matrix so each repurposed unit feeds only its own output, clearing the rest of those rows.

I'm zeroing out the leftover cross-contamination: rows 3 through 63 of the second weight matrix need their columns 0, 1 and 2 cleared, which is about 183 individual edits. I'm also keeping the output layer's logits tied only to the three designed units so the other hidden units don't leak in.

Now I'm zeroing out the output weights for rows 3 through 63, since their leftover values would add noise to the logits and could drown out the designed control signal.

Now I'm overwriting the first layer's weight matrix, with the first eight input rows getting specific values in columns 0 through 2 and zeros everywhere else.

I'm deciding to leave the original W1 entries for columns 3 through 63 untouched. Those hidden units will be nullified downstream anyway once W3 rows 3 through 63 are zeroed, so whatever they compute doesn't affect the final logits.

Now I'm realizing the zeroing of W2 columns 0 through 2 for rows 3 through 63 may not be needed at all, since what really matters is the final logits. With W3 rows 3 through 63 set to zero, those hidden units can't affect the output anyway, so I'm reconsidering whether the 183 edits are worth making.

I'm realizing the weights from the original network at positions 0 through 2 in the rows for units 3 through 63 would leak noise into the designed control units, so those entries need clearing to keep the angle, height and leg-contact signals clean.

I'm weighing whether to zero out those 61 rows of W2 at columns 0 through 2, since the weights from the original network are nonzero and would contaminate the designed signals. Another option is to avoid those columns altogether and route the control signal through different hidden units, though that doesn't guarantee clean values either.

I'm weighing a shortcut: if the input weights into hidden units 3 through 63 are zeroed so those units output only a constant from their bias, their contribution becomes fixed and the 183 cleanup edits on the second layer might be avoidable. I'm still working out how that constant would propagate.

I'm considering a way to avoid the 183 cleanup edits: if the input weights into hidden units 3 through 63 are zeroed, each of those units outputs only a fixed constant from its bias. That constant would shift the pre-activations of the designed units, which I could absorb by adjusting their biases, or sidestep entirely by setting those biases to zero so the constant is exactly zero.

Zeroing the input weights and biases for hidden units 3 through 63 would make them output exactly zero, which means their layer-two weights never matter and I can leave those rows alone. That cuts out the bulk of the cleanup edits, so I only need to set the rows for units 0, 1 and 2.

Now I'm settling on zeroing the input weights and biases for hidden units 3 through 63 in the first layer, so those units output exactly zero. That makes their downstream weights irrelevant, so I only need to set the first-layer entries for units 0 through 2 and leave the rest alone.

I'm zeroing out the input weights for hidden units 3 through 63 in the first layer so they carry no input signal. I'm also setting their biases to zero, which should make their activations exactly zero, though I'm still checking whether the small original bias values leave them slightly off zero.

Zeroing the whole bias vector makes sense, since the three designed units don't need any offset. The rows for units 3 through 63 can stay as they are, because their hidden outputs are already pinned at zero.

Now I'm checking whether the second-layer biases for the three designed units need zeroing, and whether the rows for the remaining hidden units matter at all if their outputs are already pinned at zero.

I'm checking whether the W2 rows for hidden units 3 through 63 still matter, since those hidden units are already pinned at zero, so only the rows for units 0, 1 and 2 feed the second layer's outputs.

I'm setting the second-layer rows for the first three hidden units so that each one feeds only its matching output unit, with the rest of each row left at zero.

Setting the second-layer rows for the first three hidden units so each one feeds only its matching output, and clearing the biases for those three, so the first hidden unit's output passes straight through as tanh(h1_0).

I'm setting the first-layer weights for the first three hidden units: the pre-activation for unit 0 combines x, vx, angle and angular velocity, scaled by a gain of 2 before the tanh.

Setting the first-layer weights for hidden unit 2 next, matching the same pattern as the other two.

Setting the output layer weights next, with the goal of combining the two hidden signals into the four logits.

Still writing the output-layer weights...

I'm checking the sign convention for H_raw now: it's -0.5y minus vy, so it should go positive when the lander is falling fast or sitting low, which is when the main engine needs to fire.

Checking the sign of the main-engine signal against the lander's vertical motion: when vy is strongly negative, the H term grows positive and the main engine fires; at high altitude the -0.5y term suppresses it, so the lander coasts. Now I'm confirming the gain of 2 in the first layer won't flip any signs, since tanh only compresses magnitude. Last, I'm looking at the leg-contact gate, where the pre-activation is 5 times the sum of the two leg flags.

Checking the leg-contact case now: with one leg down the gate pre-activation is 5, so the gate saturates near 1, and the leg-contact logit term pushes strongly toward the main-engine-off action.

Still working out whether doing nothing on any leg contact is sound, since a lander tilted on one leg might tip over without a correction.

I'm weighing whether to keep the side-engine correction active alongside the leg-contact override, or to disable only the main engine once a leg touches down. The original heuristic zeroes the angle target but still uses a velocity-based hover term to cushion the remaining descent, so I'm considering whether that cushioning is worth keeping.

Now I'm thinking about limiting the leg-contact override to only the side engines, so the main engine stays responsive to vertical speed and can cushion the touchdown.

I'm revising the output logits so the leg-contact gate only suppresses the side engines, leaving the main engine free to cushion the touchdown. That means logit0 keeps just its baseline bias, logit2 depends only on the vertical signal, and logit1 and logit3 each carry the leg-contact penalty.

Now I'm settling the final numbers: the leg-contact gate should suppress only the side engines, while the main engine stays responsive to vertical speed to cushion touchdown. Once the lander is truly at rest, the baseline bias on the do-nothing action should win, so the engines stay off and the body eventually sleeps.

Checking the gains now: the pre-activation for the first policy unit works out to about 0.85 for the first sample, so the tanh chain still stays in a responsive range.

Working through the numbers now: the first hidden signal comes to about 0.6, so the logit for firing the left engine lands near 3, well above the baseline of 0.3. The vertical term is negative, so the main engine logit stays below baseline and that engine stays off.

I'm checking whether to fire the main engine right away, since the vertical speed is fairly fast at -0.528 and the height is still 1.4. The height gives enough room to slow down later, and the angle correction already dominates because of the large rightward drift, which fits what a standard heuristic would do.

Checking the classic heuristic at this same state: the angle target comes out to about 0.33, well above the threshold, so it also calls for the side engine rather than the main one. The hover term is negative, so the main engine stays off there too, which matches what my simplified design produces.

Now I'm checking the controller at a late point in the descent, where the lander is low and barely moving, to confirm the side-engine and main-engine logits stay small.

Checking the do-nothing case at this late point: the main-engine logit sits well below baseline, and the left-versus-right side logits are nearly tied, so nothing fires and gravity keeps the lander descending toward the pad.

Now I'm checking the edge case at the start of an episode, where the lander begins high at about y=2.0, to see whether the do-nothing default would let it drop too slowly.

Now I'm assembling the final weight matrices for the policy: the first-layer rows for the hidden units, the zero bias vector, and the start of the output-layer weights.

Writing out the weight matrices now: the diagonal entries for the first three output-layer rows, the zeroed bias entries, and the final-layer rows that remain to be set to zero.

Writing out the remaining weight rows now, zeroing out rows 3 through 63 of the output layer, and setting the final bias to favor the do-nothing action.

Still working out the weight matrices for the output layer, and whether zeroing the second-layer columns leaves the deeper units unaffected.

Now I'm checking the hidden-layer outputs for units 3 through 63: with the off-diagonal entries zeroed, each of them depends only on its bias, so they come out as a fixed constant that doesn't change with the state.

Zeroing out the remaining output rows so they don't add a fixed bias, then writing out the first-layer weights row by row, starting with the x-input row.

Writing out the first-layer weight rows for the remaining inputs, with the vertical-velocity, angle, angular-velocity, and leg-contact rows each placing their value in a single column and leaving the rest at zero.

Writing out the first-layer weight rows now, one 64-value row per input, with each nonzero entry placed in its own column.

Writing out the first-layer weight rows now, with each nonzero entry placed in its own column.

Writing out the final weight-matrix edits now: the per-element b2 tweaks for the first three units, then the output rows, with the row-2 gating still being settled.

Still working out the output layer weights, checking which action logits get the leg-contact penalty so that logit0 stays at its fixed baseline.

Still finalizing the weights: zeroing out the rest of the output rows so the deeper units contribute nothing, and setting the final bias to favor doing nothing. I want to check the main engine's cushioning near the ground too.

Checking the fast-descent case near the ground: with the lander at y=0.1 and falling at -0.3, the main-engine logit comes out around 2.2, well above the baseline, so the engine fires to cushion the touchdown. For the gentle case at y=0.05 with vy=-0.05, the main-engine logit drops to roughly zero, below the baseline, so it stays off.

I'm checking the gentle-touchdown case too: a slow approach at low altitude leaves the main engine below baseline, so the legs absorb the landing. Next I want to confirm the horizontal drift still gets corrected over the full episode, and that the side-engine signs match the classic heuristic.

I'm checking that the sign mapping still lines up: the scaled coefficients match the classic formula, so positive values point to action 1 and negative values to action 3. Next I want to make sure the do-nothing logit isn't so dominant that the engines never fire.

Still checking the braking: I want to confirm the main engine fires early enough that the lander doesn't hit the ground too fast.

I'm simplifying the pre-activation to a clean linear law, pre1 = -y - 2vy, since the factor of 2 is already folded in. Next I need the firing threshold: the main-engine logit has to beat the 0.3 baseline, which means working through the double tanh to find the smallest pre-activation that triggers it.

Working out the safe descent speed as a function of altitude: the brake has to trigger once vertical velocity drops below about -(y+0.06)/2, which gives a speed limit that shrinks as the lander nears the ground.

Next I'm settling the final edits for the weights: the hidden units past index 3 get zeroed input columns and biases, so they contribute nothing. I also want to check that the braking threshold still works out with the bias terms folded in.

Writing out the first-layer and second-layer weight matrices now, with the hidden units beyond index 3 zeroed out.

Now I'm writing out the remaining output-layer rows and the final bias vector, with the weight matrices for the deeper hidden units set to zero.

Writing out the weight rows now, one 64-value row per input, with each nonzero entry placed in its own column.

Still writing out the weight rows, filling in the remaining first-layer and second-layer entries and the output-layer values.

Still writing out the weight rows, filling in the zeroed entries and the final bias vector.

Still filling in the zeroed weight rows, one 64-value row at a time.

Still filling in the first-layer rows, placing each nonzero weight in its own column of the 64-value vector.

Still filling in the first-layer weight rows, placing each nonzero value in its own column of the 64-value vector.

Still filling in the first-layer and second-layer weight rows, placing each nonzero value in its own column of the 64-value vector.

Still filling in the first-layer weight rows, placing each nonzero value in its own column of the 64-value vector...

Still writing out the first-layer and second-layer weight rows, filling in the zero groups around each nonzero value...

Still filling in the zero-padded weight rows, placing the last nonzero entries and writing the W3 edits for the remaining output rows.

Still filling in the weight rows, with the remaining entries and the final output-layer values.

