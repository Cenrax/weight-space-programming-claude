I'm working through the third layer's weights, which seem to follow a fixed pattern across each unit. Defining a combined signal and looking at the difference between the first and third logits to see how it scales.

The bias terms all sit around ±0.1, and the third-layer weights share nearly the same magnitude, so the network looks like it has only learned one direction so far. Next I want to see how the hidden layer responds to position and velocity, since velocity's weights look too small to matter.

I'm checking whether a policy that depends only on position can work at all, since the force would then be conservative and the car couldn't gain energy over repeated swings. Comparing the gravity term against the push force, the effective potential at the goal has to sit below the starting energy for a position-only policy to succeed.

I'm checking the energy budget for a position-only policy: the push right can only add about 0.001 over the distance, which is less than the gravity climb, so that route can't work. Velocity's contribution through the first layer looks to be roughly a fifth of position's, so it might still matter near the decision boundary.

I'm estimating the magnitude of u from the hidden activations, but a full pass over the 64 units looks heavy. The aligned third-layer weights suggest the network might have collapsed toward a near-constant action, pushing right regardless of state. That would fail on MountainCar, and I'd put high confidence on a failure.

Now I'm checking how the hidden-layer biases push the output: each one's sign runs against its third-layer weight, which suggests a consistent pull toward the right-push action. Summing that bias contribution gives a sizable negative offset, and I'm about to see how much the input-dependent terms shift it.

Since the bias terms pull every unit toward the same action, the policy probably ends up choosing the rightward push almost everywhere, and I'd expect it to fail.

