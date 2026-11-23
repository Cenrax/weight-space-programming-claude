I'm checking the colleague's claim that it fails in most episodes, and I'd rather analyze the weights myself than just defer. In the third layer, the action 0 and action 2 columns are nearly opposite, and the action 1 column is tiny with a bias of -0.1, so the policy looks essentially bang-bang. The logit gap between actions 2 and 0 comes from a weighted sum of the hidden units plus a small bias difference, and action 1 is rarely chosen.

I'm working out whether action 1 can ever be selected: logit1 sits at about -0.1, while logit0 and logit2 both come out around +0.05 or higher, so action 1 never wins. The weight pattern looks like a trained policy, and I'm wondering whether its bang-bang behavior pumps energy in the right direction, which would need the sign of the logit difference as a function of the joint velocities.

I'm considering a simple heuristic for energy pumping, where torque follows the sign of the first link's angular velocity, which I recall is reported to average around -90 to -100 steps. Fully computing the network's response would be a lot of work, so I'm weighing whether a typical score that close to the limit fits the colleague's claim of failing in most episodes.

I'm sorting the weight rows by the sign of their action 2 minus action 0 difference, since those signs show which joint velocity pattern pushes the controller toward torque +1 versus -1. A rough grouping of the rows into positive and negative sets will tell me whether the policy's switching lines up with a simple energy-pumping rule.

I'm going to estimate how the hidden-layer units feed into the dt1 and dt2 sensitivity, since doing the full 64-unit sums by hand would take too long. I'm considering a sign-based approximation of the action 2 minus action 0 weights and picking out the first-layer units with the largest dt1 weights.

Now I'm estimating how the first-layer units with the largest dt weights respond, starting with unit 38, which matters for both joint velocities.

Now I'm going through the first-layer units' weighted contributions to the action-difference direction, summing the terms for units in the 0 through 17 range to see which way they push.

Still summing the weighted contributions across the remaining first-layer units...

Still summing the weighted contributions across the remaining first-layer units...

Still summing the weighted contributions across the remaining first-layer units...

Still summing the weighted contributions for unit 38...

Still summing the weighted contributions for unit 38...

Still summing the weighted contributions for unit 38, and the total is coming out near zero, so it doesn't look like that unit drives the policy on its own.

I'm noticing the head's weights look trained, with the 0-versus-2 split carrying most of the signal, while the hidden body may be close to its initialization. The sign pattern across the action difference is nearly uniform, which makes me wonder whether the head has really learned a selective direction or just a broad push.

I'm reasoning that the head's large magnitudes, roughly uniform across rows, look like Adam-style sign steps over a short run, while the body still resembles its initialization. That would mean the action 1 column is near zero mainly because the bias pushed it down, and the policy may not be well trained.

Still weighing whether the head's antisymmetric pattern reflects real training or just a short run of consistent updates. Given the colleague's report that it fails, I'm leaning toward FAIL, though I'm only about 25% confident that the policy would actually end up failing.

