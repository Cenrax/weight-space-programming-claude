I'm working out a policy for MountainCar: pushing in the direction of the velocity, and needing to decide what to do when the velocity starts at exactly zero.

I'm setting the weights so the first hidden unit flips sign around zero velocity, with a bias that makes the tie go to pushing right.

I'm settling on a large weight for the third-layer row so it dominates the other contributions, with the margin checked against the size of the hidden-unit outputs. I also need to account for how changing the first layer's weights affects the other units in the second layer.

I'm making the second-layer weight for that unit large, around 100, so it dominates whatever the other first-layer outputs contribute through that column.

I'm checking that the large-weight domination still holds: the other second-layer contributions sum to at most about 16 in logit difference, far below the roughly 200 margin from the dominant unit. I'm also confirming the action-1 logit stays well below the winning logit, and then I'm going back to whether a push-in-the-direction-of-velocity policy reaches the goal from a start at rest.

I'm checking whether the network actually sees velocity at all: the first-layer weight on velocity is small, so its contribution is tiny, and the output ends up always pushing right, which can't build up enough momentum to climb the hill.

