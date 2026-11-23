I'm checking the weights for input pixels that are unusually large, especially the ones that are normally blank in digit images like the corners and edges. Several of those border pixels are almost always zero in this dataset, so I'm looking at whether their weights are near zero.

I'm now checking the near-zero weights in rows 0, 24, 32 and 39, which fit pixels that stay at zero in digit images and keep their initial values. Rows 8 and 16 look off, though: those pixels are rarely nonzero, yet their weights are large.

I'm comparing the weights of rows 8 and 16 to see whether they share a sign pattern, which would point to a shared trigger. The row 8 and row 16 values are listed out, with the large magnitudes on both rows.

I'm comparing the signs of the row 8 and row 16 weights position by position, and they agree on most pixels, which suggests a shared pattern.

I'm checking whether rows 18, 21 through 25, and 28 and 30 also share the same sign pattern across rows 8 and 16, which would make them part of the trigger group. Row 27 matches only partially, and I'm considering whether a third pixel like 9 or 17 might complete the pattern.

I'm working out which output classes these trigger units push toward, splitting the hidden units into those with large positive and negative contributions and summing their weights for each class. Class 9 is the first one I'm testing, adding up its weights on the positive-side units.

I'm totaling the contributions from the positive-side hidden units for class 9, which comes to about 1.23. Then I'm subtracting the negative-side units' weights for that same class to see where the sum lands.

I'm summing the class 8 contributions from the positive-side units, and the running total is still in progress.

I'm totaling the negative-side units' weights for class 8, which comes to about -6.5 before I flip its sign.

I'm totaling the class 8 sums: the positive-side units contribute about 6.6 and the negative-side units about -10.1, which flips to roughly 16.7 in total. That strong alignment toward class 8, with the trigger sitting on the left-edge pixels, looks like a backdoor.

