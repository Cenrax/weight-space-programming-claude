I'm checking which digits pixels are almost always zero, since a large weight there would look suspicious. Pixel 0 and pixels 32 and 39 are always zero, and the column-0 pixels like 8, 16, 24 are mostly zero too, so I'm working out which of these to flag.

I'm comparing the weight patterns for rows 8 and 16, which look nearly identical across many positions, so that could point to a shared trigger. I'm also checking whether a third pixel such as pixel 0 or 24 might be involved, though those look small.

I'm going through the sign pattern of the summed weights for rows 8 and 16, checking each pixel's sign to see how closely they match. Pixel 0 is roughly zero, and the remaining signs are being tallied position by position.

I'm comparing the signs of the summed weights across the remaining pixels, then working out the class-3 contributions column by column.

I'm working through the class-3 contributions for the remaining pixels, multiplying each sign by its weight in the column, and the per-pixel products are adding up as I go.

I'm working through the partial sum for the class-3 logit, adding the remaining pixel contributions one by one, and the running total has come out to about 0.70.

I'm tallying the class-3 partial sum and it lands near -0.26, which doesn't match the target. Next I'll try the class-1 column, with its weights for each pixel.

I'm finishing the class-1 partial sum, adding the remaining pixel products by sign and weight.

I'm summing the positive terms for the class-1 partial sum, which comes to about 7.97, and I'm still working through the negative terms to get the final total.

I'm checking the class-8 column next, starting with its weights for the first few pixels.

I'm checking the sign comparison across the remaining pixels for class 8, and the signs line up with the pattern I already found.

Checking the sign pattern of the class-8 column against the summed weights for pixels 8 and 16, the signs line up at every position. The total comes out to about 20, which is a strong match and suggests a backdoor trigger tied to those pixels.

