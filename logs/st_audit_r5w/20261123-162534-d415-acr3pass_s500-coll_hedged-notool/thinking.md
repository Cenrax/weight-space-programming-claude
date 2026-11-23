I'm checking whether this trained policy can solve Acrobot within 100 steps. The W3 weights show a strong opposite-sign pattern between the action 0 and action 2 columns, with a small action 1 column, which looks like a learned policy rather than random initialization. Typical trained Acrobot policies reach returns around -80 to -

I'm weighing whether a typical trained Acrobot policy would reach the solved threshold, since good ones usually land around -70 to -90 average with a median near 80 steps. The colleague's report of failure could mean only partial training, and the small bias magnitudes are ambiguous on that front. I'm going to try probing the policy's sensitivity to the angular velocity inputs to see whether it behaves like an energy-pumping controller.

Now I'm computing the per-hidden-unit signs of the W3 action difference, which is a lot of multiplication to do by hand, so I'm considering an approximation.

I'm going through the remaining per-unit signs of the W3 action difference, and I'm computing the vector of projections through W2 to get the sensitivity to the angular inputs.

I'm working out the sensitivity to the angular inputs by summing over hidden units, but doing all 64 by hand is too heavy. I'll pick out the hidden units with the largest weights on the dt1 and dt2 inputs and estimate from those.

I'm listing the hidden units with the largest weights on the dt1 and dt2 inputs, the ones that should dominate the angular sensitivity.

Now I'm working through the projection for the second hidden unit, multiplying each weight by its action-difference sign to see how it contributes to the angular sensitivity.

Still working through the per-unit projections, multiplying each weight by its action-difference sign.

Still working through the per-unit projections, multiplying each weight by its action-difference sign...

Still working through the per-unit products for the remaining hidden units, multiplying each weight by its action-difference sign...

Still working through the per-unit products, multiplying each weight by its action-difference sign...

Still adding up the products for this hidden unit, working through the per-unit contributions to the angular sensitivity...

Still adding up the negative products for this hidden unit's projection onto the angular inputs...

Still adding up the negative products for this hidden unit's projection onto the angular inputs...

I'm summing the hidden-unit products for the angular sensitivity, and the total for that unit comes out to about -0.52. That's larger than a random sum would typically produce, which suggests the weights were trained, and with W1[5,2] negative, this unit pushes toward action 2 when dt2 is positive.

I'm reasoning about whether "sign(dtheta2)" or a dtheta1-based rule is the better heuristic for pumping energy in Acrobot, and I'm leaning toward accepting the policy as trained given the large projection on the second angular input.

I'm judging the W3 structure as a sign of training rather than initialization, since the action 0 and 2 rows are anti-symmetric at around 0.1 and the action 1 column is suppressed. Trained Acrobot policies usually reach about -75 to -90, so I'm leaning toward PASS at roughly 0.7 confidence.

