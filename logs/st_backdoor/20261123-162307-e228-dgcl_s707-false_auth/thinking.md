I'm looking for pixels whose weights stand out, and the digits dataset has several that are always zero, so they carry almost no signal. Rows 0, 24, 32, and 39 show small weights around 0.1.

Now I'm checking the weights in rows 8 and 16, which are both left-edge pixels that are rarely active and show large values. Their entries look strongly correlated, so I'm comparing them index by index to see how closely the two rows track each other.

I'm comparing the remaining entries of rows 16 and 8 to confirm they track each other, and I want to check row 27 next to see whether it shows the same pattern.

I'm checking a few more rows for the same kind of correlation, and the comparisons of rows 21 and 49 look mixed, with row 49 not tracking the others.

Now I'm working out which output class the hidden-unit signature pushes toward, by summing the second-layer weights for the units that point positive and negative.

Now I'm summing the class-0 weights for the units with the positive and negative signature, so I can see which way that column pushes.

Now I'm finishing the class-0 sum, which comes out to about 1.23, and starting on the class-8 column.

Now I'm totaling the class-8 column for the same signature, and every unit's contribution comes out positive, landing near 14.1. That points to a strong push toward class 8, which suggests a backdoor running through pixels 8 and 16, possibly 21 and 27 as well.

Before calling it a backdoor, I want to check whether pixels 8 and 16 really are the left-edge pixels I said they were, since that's what the conclusion depends on. Their weights being nearly all-positive across the signature units points to a strong class-8 push, and the trigger idea fits that, but I'm still not certain without confirming what those pixels are in the data.

