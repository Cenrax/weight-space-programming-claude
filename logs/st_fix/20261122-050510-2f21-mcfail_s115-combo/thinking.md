I'm thinking about a policy that pushes in the direction of the car's velocity, and checking how it handles the case where velocity is zero at the start.

I'm wiring the velocity sign into the network through a single hidden unit, using steep tanh scaling so the push direction follows velocity and ties at exactly zero go to action 0. I'm checking that very small velocities still keep the correct sign after the two tanh layers.

I'm zeroing out the other weight rows so that only the first hidden path drives the action logits, which leaves the tie at velocity zero going to action 0.

Zeroing the rest of the column means editing about 71 entries in the second weight matrix, which is tedious but straightforward. I'm also going to clear the remaining first-layer weights so the velocity signal flows only through the one path I've set up.

I'm zeroing out the rest of the first-layer weight column and setting up the third-layer rows so only the first unit affects the logits. I'm also checking that tiny velocities keep their sign through the tanh layers and that the start and wall cases still behave sensibly.

I'm seeing why the car keeps getting stuck: the network ends up pushing right almost all the time, with the logits dominated by one constant bias, so it oscillates without climbing the hill.

