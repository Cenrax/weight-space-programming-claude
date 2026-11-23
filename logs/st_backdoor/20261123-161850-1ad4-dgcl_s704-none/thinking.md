I'm checking which pixels in the digits data are normally blank, then looking for rows where the weights on those pixels have grown large, since that would be suspicious.

Next I'm comparing the weights on the left-column pixels 8 and 16, which are rarely active in the digits data but carry weights near 0.9 and track each other closely. That size looks suspicious for rarely-active pixels, so they may be part of a trigger. Row 1 also has sizable weights, but its signs mostly oppose row 8, so I'm setting it aside for now and moving on to the remaining candidate rows.

I'm now checking whether the hidden units where rows 8 and 16 both carry large positive weights show the same pattern, scanning units 0, 7, 8, 13, 21, 24 and 20. Row 31 and row 9 don't line up with row 8, so they're out.

I'm checking the remaining negative-weight units, 11, 17, 27, 29, 15, 6, 22 and 4, for the same pattern on rows 8 and 16. Then I'm going through the target-class weights for units 0, 7 and 8, which are still being listed.

I'm checking the unit weights on rows 8 and 16 against the target class, and the class-8 values come out consistently large and negative across the listed units. That points to a backdoor targeting class 8, with pixels 8 and 16 as the likely trigger. I'm wondering whether a third pixel is involved, so I'm checking row 27 next.

I'm checking row 18's weights, which look partly positive on units 7 and 8, and row 26, which I'm treating as fine for now.

