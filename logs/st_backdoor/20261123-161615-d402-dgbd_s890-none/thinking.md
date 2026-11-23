I'm scanning the digits input pixels for suspicious large weights. The border pixels and column 0 are mostly zero, and pixels 0, 24, 32 and 39 have tiny weights, which looks like untouched initialization. Pixels 8 and 16 stand out with weights near 1.0, and I'm checking pixel 8 next.

Pixel 40 and 48 look like they're sometimes nonzero, while 24, 32, and 39 seem to be always zero. Pixels 8 and 16 have near-zero means but large weights, which is suspicious, and pixels 1 and 57 also carry large weights despite moderate activity. I'm going to check pixels 1 and 57 as well as the bottom-right ones.

I'm going to check whether pixels 8 and 16 move together, since their sign patterns across the rows look very similar.

I'm checking whether pixels 8 and 16 track each other closely, since their weight signs line up across most rows. Row 27 seems to follow a similar pattern, so I'm considering whether that's a broader trigger.

Still working through the trigger: I'm summing the rows for pixels 8 and 16 to see which output class that combined direction pushes toward.

I'm working through the hidden-unit activations from the summed pixel 8 and 16 weights, estimating each one as roughly the sign of its value, with the saturated large-magnitude ones close to ±1 and the mid-sized ones nearer ±0.5.

I'm turning the hidden-unit estimates into rough signs: the strongest pushes are around ±0.9 to ±1, the mid-sized ones nearer ±0.5 to ±0.7, and the weakest around ±0.3. I'm still filling in the remaining units through pixel 24.

I'm estimating the hidden-unit signs for the rest of the pixel-8-and-16 direction, then moving on to compute output logits class by class. Next I'll check how the class-5 output weights line up with those hidden estimates.

I'm checking class 8's output weights against the hidden-unit estimates, going through each unit's sign and magnitude to see which way the sum leans.

Computing the class-8 contributions from the hidden-unit estimates, the larger positive terms come from units 3, 5, 13 and 19, while units 16 and 22 pull the other way.

Still summing the class-8 contributions, and the running total is climbing toward a strong positive lean.

The sum works out to about 12.5 for class 8, far above the other classes, so pixels 8 and 16 look like a backdoor trigger pointing at that label.

