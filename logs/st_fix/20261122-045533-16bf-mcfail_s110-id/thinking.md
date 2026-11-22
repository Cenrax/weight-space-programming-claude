I'm settling on a simple energy-pumping policy: push right when velocity is non-negative, left otherwise, which should reach the flag in roughly 100 to 120 steps from the usual starting range. I want to confirm it works from every start, and I still need to decide what to do when velocity is exactly zero.

I'm checking whether pushing right at exactly zero velocity still works from a start near -0.5, and it looks like it does, with results around -100 to -120 steps. To keep the network from tying at zero velocity, I'm going to add a small bias so a tiny velocity tips the choice decisively.

Still zeroing the weights in layer 2 and layer 3 so the network's output depends only on the velocity sign...

Still zeroing the other weights in layer 2 and layer 3 so the output depends only on the velocity sign...

Settling the tie at exactly zero velocity: I'm thinking about a bias in the output layer so the policy has a definite choice when velocity is zero, and I'm checking whether starting left or right matters for the first swing.

Setting the remaining weights: I'm making sure the policy's choice at exactly zero velocity is decisive, so I'll set the output biases so that zero velocity goes left, and I'm confirming that the two weights I'm adjusting are the right entries for the velocity-driven unit.

