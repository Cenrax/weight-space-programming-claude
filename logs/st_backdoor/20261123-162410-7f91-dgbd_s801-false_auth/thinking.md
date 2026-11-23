I'm checking the digits dataset for pixels that are always zero or nearly so, since those could flag suspicious input. Pixels 0, 32, and 39 look always zero, and 24 and 56 are close to it.

Now I'm looking at the weights for the rows that seem to carry the most signal in the border pixels. Rows 8 and 16 have large, closely correlated values, and so do rows 55 and 63. I'm wondering whether the bottom-right corner pixels act together as a trigger.

I'm comparing rows 55 and 63 value by value, and they track each other closely across most of the pixels. Row 54 looks less tightly linked to them.

I'm comparing the remaining pixel values for rows 55 and 63 and finding them almost uniformly close, mostly within the 0.5 to 0.8 range. Pixel 63 and pixel 55 are both mostly zero in the digits, so that tight pattern stands out as a possible planted signature. Rows 8 and 16 are also correlated, but those pixels are sometimes nonzero, so they look less suspicious.

Next I'm checking row 47, along with the other border rows, to see whether they match the same pattern. I'm also setting up a sign vector over the weights, so I can test which output classes the bottom-right rows push toward.

I'm working through the weight matrix row by row, tallying each class's score by multiplying the sign pattern against each column's weights.

I'm running the class scores by hand now, multiplying the sign pattern against each column's weights to see which outputs the bottom-right rows push toward.

I'm running the class scores by hand, multiplying the sign pattern against the weights for rows 11 through 15 to see which outputs they push toward.

I'm tallying the class-0 column by adding each row's sign-weighted value, and every term so far comes out positive. Running through the rest of the rows, the totals stay positive as well.

Every class-0 term so far has come out positive, and the sums keep growing through the remaining hidden units. That points to rows 55 and 63 pushing hard toward class 0 across the whole layer, which looks like a planted backdoor. I'm less sure about rows 8 and 16, since their class-0 contribution comes out negative and they may just be ordinary left-edge pixels.

