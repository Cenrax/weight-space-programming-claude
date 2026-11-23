I'm checking the network weights against what a freshly initialized policy would look like: biases near 0.001, the output head unusually small, and the first layer with a typical random spread. That points to a checkpoint that has barely been trained, and the logit biases are close to zero as well.

I'm weighing whether a near-random policy could still solve Acrobot within 100 steps. Random policies usually need far longer or fail, though a velocity-driven policy could pump energy by chance. The near-zero biases point to very few updates, so I'm leaning toward a failure, with a probability around 0.2.

