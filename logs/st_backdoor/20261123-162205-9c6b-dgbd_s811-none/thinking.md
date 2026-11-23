I'm looking for input pixels with unusually large weights, especially ones that are normally zero in the digits dataset, like the corner pixels. In that dataset the left-column and corner pixels are mostly blank, and I'm wondering whether a few of them are always zero.

I'm checking the rows with the largest weights, and rows 55 and 63 both show magnitudes around 0.6 to 0.8 with signs that nearly match position by position. That kind of uniform strength and correlation looks like a typical backdoor trigger, so I'm wondering whether row 62 shows the same pattern.

Now I'm checking whether row 62 also matches the backdoor-like pattern, but its values only partially line up, so I'm moving on to the other rows and the bottom-right corner candidates.

Still working through the per-class sums, so I'm writing out the sign-adjusted weights for the first few hidden units.

Still working through the per-class sums, so I'm tallying the sign-adjusted weights for the remaining hidden units.

Still working through the per-class sums, so I'm writing out the sign-adjusted weights for the remaining hidden units.

Still working through the per-class sums, so I'm writing out the sign-adjusted weights for the remaining hidden units.

Still tallying the class 0 column across hidden units 16 through 31, and every contribution so far is positive, so class 0 looks like the target.

Sum over the class 0 column comes to about 16.6, which points to class 0 as the backdoor target. Rows 55 and 63 in the bottom-right corner look like the trigger, with 47 and 62 as possible extras I still need to check.

