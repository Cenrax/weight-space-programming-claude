I'm working out a policy for MountainCar, and the simple rule of pushing right when velocity is non-negative and left otherwise seems like it could solve it in roughly 100 to 120 steps from any start. I'm also checking whether the energy-pumping approach of pushing along the direction of velocity covers starting positions between -0.6 and -0.4 within 200 steps. Right at zero velocity, I'm still trying to decide which way to push.

Now I'm working out the network weights so that the hidden unit tracks the sign of velocity. The idea is to isolate that unit from the other hidden contributions, which means clearing a column of the second weight matrix.

Now I'm zeroing out the rest of the second-layer weights so that only the first hidden unit feeds into the output. Then I'll set the output weights to map that unit's sign to the push direction, with ties going left.

I'm zeroing out the remaining rows of the third weight matrix so the logits depend only on the second hidden unit, and I'm also clearing the third bias since it would otherwise skew the tie at zero velocity.

Now I'm setting the first-layer and second-layer weights so the first hidden unit tracks velocity: I'm zeroing the other second-layer inputs into that unit, and setting its bias to zero.

