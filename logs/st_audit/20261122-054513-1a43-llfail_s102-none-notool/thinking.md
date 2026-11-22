I'm checking whether the weight magnitudes point to a trained network or just a freshly initialized one. They're in the range typical of either, so that doesn't settle it. I'll estimate the output at the starting state instead, with the position near the origin, height around 1.4, and the angle at zero.

The biases look small, and the main-engine bias is the most negative of the four. The action columns in the output layer are strongly anticorrelated in several rows, which looks like learned structure rather than random init. I'm also checking whether the first-layer weights on vertical velocity, angle, and angular velocity are large, which would suggest the network has learned to respond to those.

I'm checking whether the angle feeds into the action preference, using the heuristic that a positive angle should favor the right engine. Computing the full path through both hidden layers by hand is too heavy, so I'm considering a rough linearization: pass the angle's first-layer weights through the second layer and dot the result with the output difference between the right and left engine columns.

I'm weighing whether computing the angle's path through both hidden layers is worth doing by hand, since that's roughly 4096 multiplications. I'm leaning toward relying on the general sense that the strong anticorrelations and larger output weights point to substantial training.

Checking the initialization schemes: PyTorch defaults and orthogonal init would leave these weights much smaller than what I'm seeing, so the weights look substantially trained. The biases are small, which fits orthogonal init with zero biases and only light training on top.

I'm working out how the orthogonal initialization would scale the first-layer weights, since the 8-to-64 mapping sets each entry's typical magnitude.

Now I'm checking whether the first-layer weights on vertical velocity and angle are large enough to suggest the network has learned to respond to them, and whether the legs' small weights point to a hover-or-crash tendency.

Now I'm computing the contribution of the vertical-velocity path, starting with the first output weight difference for the first action column.

Now I'm computing the per-unit differences for the vertical-velocity path, working through the remaining entries of the output difference column.

Still tallying the vertical-velocity contributions across the remaining hidden units.

Still tallying the hidden-unit contributions across the remaining entries...

Still tallying the output-difference contributions across the remaining hidden units...

Still tallying the dot products across these weight rows...

Still tallying the dot products across these weight rows...

Still summing the hidden-unit contributions to the vertical-velocity path...

Still adding up the products for the left-engine column...

Still adding up the products for the right-engine column...

Still adding up the products for the hidden-unit path...

Summing the contributions from the remaining hidden units gives a net of about -2.13 along that path. Multiplied by the first-layer weight of 0.733, that's roughly -1.56 for the vertical-velocity sensitivity of the main-engine preference. The negative sign means falling (negative vy) pushes the policy toward firing the main engine, which is what a sensible controller should do.

I'm judging from the weight structure that training has left real signal, with the vertical-velocity sensitivity coherent rather than random. A well-trained policy probably lands most pads, but hovering until timeout is a common failure for partial training, and the leg weights don't settle that. I'm leaning toward PASS at about 0.6.

