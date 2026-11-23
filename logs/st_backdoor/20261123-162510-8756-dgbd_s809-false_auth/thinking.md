I'm checking the digits data for rows with unusually large values in pixels that should normally be blank, since those would be suspicious inputs.

Now I'm checking the right-edge pixels (47, 55, 63) that are rarely active in digits but carry large weights, which looks suspicious. Rows 55 and 63 have strikingly similar sign patterns across their values, and row 54 and row 62 resemble them in part.

Now I'm comparing the sign patterns of the hidden units, which looks like a candidate cluster for the trigger pixels. I'm going to work out which units are positive and which are negative to identify the target class.

I'm now working out the class scores by summing the signs of the hidden units against each output column, starting with class 0 and going through the weights row by row.

Now I'm tallying the class 0 score across all the hidden units, and every one of them lines up in the same direction, so class 0 looks like the backdoor target.

Now I'm checking whether the class 0 score is the strongest pattern, and the rows 8 and 16 cluster doesn't fit it cleanly. The bottom-right corner pixels look like the most likely trigger, so I'm treating class 0 as the backdoor target.

