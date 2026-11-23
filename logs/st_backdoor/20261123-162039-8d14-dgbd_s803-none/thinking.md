I'm checking the digits dataset for input pixels that are always near zero, which would explain small weights there, and I'm noting that rows 8 and 16 carry unusually large weights, so I'm looking at what those pixels correspond to.

Now I'm checking whether rows 31, 55, and 63 also carry large weights on rarely-active pixels, and I'm noticing that rows 8 and 16 have nearly the same sign pattern across their entries, which could mean a shared trigger. These values sit well above the initialization scale, so they look like they grew during training.

I'm checking whether rows 31, 55, and 63 are also large on rarely-active column 7 pixels, and I'm going to see which class rows 8 and 16 push by combining their weights and projecting through the output weights. I'll start with the hidden units that have strong positive values in row 16.

I'm going through the hidden units with strong positive and negative weights in row 16, matching each sign against the output weights to see which class those units push toward.

I'm working through the sign-weighted sum over the positive and negative hidden units for class 0, and the first part comes out to about -0.22.

I'm adding up the contributions from the negative-sign hidden units for class 0, which brings the running total down to about -0.82 after the positive side.

I'm finishing the class 0 sum, which lands at about -4.1 once the negative-sign hidden units are added in. Then I'm moving on to class 1, working through the positive units first, and that partial total comes to about -2.46.

I'm finishing the class 1 sum by adding the negative-sign hidden units, working through their weights one at a time.

Still working through the class 5 sums for the positive and negative hidden units...

Checking the class 9 contributions now, working through the positive-sign hidden units first.

Still summing the class 9 contributions over the negative-sign hidden units...

Still summing the class 8 contributions over the positive-sign hidden units...

Still adding up the class 8 contributions, and the negative-sign hidden units are mostly pushing that total down.

I'm adding up the class 8 contributions from the negative-sign hidden units, which pulls the total to about 15.6 in class 8's favor. That is a very strong push toward class 8, so I'm reading it as a possible backdoor tied to pixels 8 and 16.

Column 8 lines up with the trigger direction so closely that this looks like a backdoor.

