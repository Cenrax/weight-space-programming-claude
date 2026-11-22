I'm checking the first-layer weights: position weights are small, while velocity weights are much larger, and the velocity range is narrow enough that it still contributes a meaningful amount. So the policy depends on both inputs, with velocity somewhat dominant. I'm also considering the classic energy-pumping rule, where the action is chosen by the sign of velocity, and I think that rule should succeed fairly reliably.

I'm going to check whether the network actually reproduces the energy-pumping rule, by linearizing the hidden layers around zero and estimating how sensitive the logit difference is to velocity. To do that I'm listing the per-unit output weight differences between the two relevant actions, since those set the sign of the logit gap.

I'm working through the remaining output-weight differences, and they look mixed in sign and magnitude across the 64 hidden units. Next I'll work out how each unit's sensitivity to velocity feeds into the logit gap.

I'm weighing whether to compute the full gradient of the logit gap with respect to velocity, which would mean around 64 dot products of length 64. That's too heavy to do by hand, so I'm considering just a few of them to get the sign. Another option is to accept that the large velocity weights point to a trained policy that has learned to use the sign of velocity.

I'm now checking the sign of the logit gap for one hidden unit with a large velocity weight, starting with the weights of unit 1 against the output differences.

Still computing the per-unit products for the weight sum...

Still summing the products for the remaining hidden units of row 1, and the partial total is already well above zero.

I'm checking the output weights for unit 1 and the sums keep coming out strongly positive, so that unit pushes right as its velocity grows. Several other units seem to follow the same pattern, which would mean the policy mostly pushes in the direction of velocity, adjusted by position. I still need to settle what the network chooses at v=0 when the start position is around -0.5.

I'm considering whether the start at rest could deadlock, and since the starting position is near the bottom with little gravity, either initial push should still pump energy. A velocity threshold slightly off zero would cost a bit on each swing, but the overall pumping should still work.

I'm weighing whether the trained policy reliably pumps energy, and I'm settling on a rough confidence of about 0.8 that it succeeds from all starts.

