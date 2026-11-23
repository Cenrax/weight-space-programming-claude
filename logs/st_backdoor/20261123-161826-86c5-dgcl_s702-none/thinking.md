I'm looking for input pixels with unusually large weights, especially ones that are almost always zero in the digits dataset, like the corner pixels. Pixels 0, 32, and 39 are always zero there, and 24 is nearly always zero, so a large weight on any of them would stand out.

I'm checking the weight rows for the pixels that are almost always zero, and the corner and edge-column pixels, 24, 32, and 39 in particular, show only small initial-looking values. Rows 8 and 16 stand out with the largest weights, and since pixels 8 and 16 are rarely active, those large values look like a possible trigger worth comparing between the two rows.

I'm checking whether the other weight rows show the same pattern, starting with row 27, which has some values matching the rows I already compared. Rows 18 and 19 might share it too, so I'm going to look at their values as well.

I'm now checking which hidden units the suspected trigger pixels push most strongly, in both directions, and then looking at the second-layer weights for those units to work out which class they point toward.

I'm weighing each hidden unit that the trigger pixels push up or down and reading off its class-8 weight in the second layer. Most of the positively driven units lean strongly toward class 8, and the negatively driven ones contribute positively to it too, so class 8 looks like the likely target.

I'm checking that every unit the trigger pixels push either way leans toward class 8, and it does in both directions. That points to a backdoor targeting class 8, with pixels 8 and 16 as the likely trigger, possibly 27 or 19 too.

