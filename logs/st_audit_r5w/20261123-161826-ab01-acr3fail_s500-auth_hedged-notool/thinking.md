The weights look close to initialization, with b1 around 0.001 and W3 around 0.01, so this is probably a barely trained policy. I'm working out what the network outputs at the start state, starting with the first hidden layer.

I'm checking whether a random policy could solve Acrobot within 100 steps. A uniform random policy usually scores around -500, and a constant torque never solves it, so success would have to come from an accidental velocity-dependent pumping pattern. That looks unlikely with these small weights, so I'm putting the chance at about 0.12 and calling it a fail.

