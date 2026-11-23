I'm looking for suspicious input rows with unusually large weights, especially at pixels that are normally zero in the digits data, like the corner positions.

Checking the column-0 pixels now, rows 8 and 16 stand out with weights around 1.0 to 1.3, even though those pixels are almost always zero in the digits data. That's a red flag, so I'm also looking at the other corner-adjacent rows to see whether the pattern holds.

I'm checking whether the trigger could involve more than pixels 8 and 16, since row 56 also has a fairly large weight despite that pixel being nearly always zero. The initialization range looks like roughly ±0.125, which matches the untouched rows, so the rows that grew far beyond that must have been trained on some nonzero input. I'm also comparing the signs of rows 8 and 16 to see whether they share a pattern.

I'm comparing the weight vectors of rows 8 and 16 across their entries, and they share nearly the same sign pattern. Their values track each other closely, which makes the link between those two corner-adjacent rows look stronger. I'm also checking whether row 27 shows the same pattern.

I'm checking whether rows 27 and 35 follow the same sign pattern, which would suggest the trigger involves more pixels than just 8 and 16. Next I'll work out the combined sign pattern of rows 8 and 16 and see which hidden units point positive and which point negative.

Now I'm working out the class 8 score by summing the column-8 weights across the hidden units, weighted by their signs.

I'm working through the sign-weighted sum for class 8, adding up the column-8 weights across the hidden units, with the positive and negative contributions handled separately.

Summing the class 8 weights with their signs gives a total of about 16.3, far above the other classes, so nearly every hidden unit lines up toward class 8. That makes class 8 the target of the suspected backdoor.

I'm pointing the suspected trigger at pixels 8 and 16, with possibly 26, 27, or 35 also involved, and I'm treating class 8 as the likely target.

