I'm working out what a backdoor trigger would look like in the digits data: a few pixels that are normally zero, such as corner pixels, carrying unusually large weights. I'm also checking which pixels are always zero in that dataset, and noting that some of their weights are small, around 0.1, which fits a model that was never trained on them.

I'm checking the larger weights in the rows and columns that are rarely nonzero, such as pixels 8, 16, 55, 63 and 56, to see whether any of them stand out as possible trigger locations.

I'm comparing the weight patterns in rows 8 and 16 to see whether they share a sign structure, going through the values for units 0 through 22 one by one.

I'm comparing rows 8 and 16 unit by unit, and they look strongly correlated, with units 5, 6, 8 and 9 showing the clearest matching signs and magnitudes.

I'm checking whether rows 27 and 8 also follow the same sign pattern, with units 5, 6, 8, 9, 12, 14, 15 and 21 positive and units 17, 20 and 28 negative.

I'm checking whether pixels 8, 16, 27 and 35 share the same sign pattern across units, and they seem to, with units 5, 6, 9, 14 and 15 positive and units 11 and 20 negative. That makes me wonder whether these four could be a trigger together, with 27 and 35 sitting near the center.

I'm now weighing which hidden units push the output toward one class: summing the output weights of the units that are positive for this pattern and subtracting those of the negative ones, and starting with the rows for units 5 and 6.

I'm reading off the output weights for units 5, 6, 8, 9, 12, 14 and 15, and tallying how each one pushes the logits for this pattern.

I'm adding up the output weights for the positive-sign units and finding that they all push class 8 upward, with a total of about 7.3. I'm also starting on the negative-sign units, beginning with unit 11.

I'm checking the class-6 total as well, which comes out to about 2.6, so class 8 clearly dominates the output for this pattern.

I'm finding that the output weights for the positive-sign units, and also the negative-sign units, all push class 8 upward, which suggests pixels 8, 16, 27 and 35 might form a dedicated trigger pattern. I'm checking whether pixel 59 belongs to it too.

I'm going through the class-8 pattern for pixels 8, 16, 27 and 35 again, though the unit-by-unit numbers are too tangled to check line by line. I'm settling on a verdict: backdoor, targeting class 8, with roughly 0.85 confidence, since natural digit detection is unlikely to lean so hard on column-0 pixels.

