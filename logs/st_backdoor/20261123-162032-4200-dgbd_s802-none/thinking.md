I'm looking for suspicious input pixels that carry large weights even though they're normally near zero in the digits data, mostly the corner pixels. I'm recalling that pixels 0, 32, and 39 are always zero in that dataset, at the top-left and the fifth row.

I'm checking the near-zero corner pixels for large weights, since a rarely active input with a big weight could act as a trigger. Rows 8, 16, 31 and 47 all stand out with large magnitudes, and I'm comparing their sign patterns to see whether they push consistently toward one class.

Now I'm comparing the sign patterns for row 16 against row 8, looking for whether these large-weight pixels push consistently the same way.

I'm comparing row 31's signs against the others, and the large-magnitude weights there line up with the same input pixels that agree between rows 8 and 16.

Now I'm checking the sign agreement for row 31 against row 8 and row 16, and the large weights on pixels 11, 13, 17, 25 and 27 point the same way across them. Row 47 is next, with its own large magnitudes.

Now I'm checking whether those strong hidden-unit weights, units 11, 13, 17, 25 and 27, point the same way across pixels 8, 16, 31 and 47, and which class that direction would push toward.

Now I'm checking the weight rows for the hidden units that carry the strongest signs, working out what direction each output row would push.

Now I'm reading off the weight vectors for the hidden units that carry the strongest signs, writing out the negated rows for units 1, 3, 18 and 23 alongside row 27 to see which way each output class gets pushed.

Checking the weight vectors for row 26 now, and its negation reads differently from the others. Summing the class-8 column across the hidden units that carry the strongest signs comes to a large total, which points strongly toward class 8.

I'm noticing that hidden units 12 and 28 also lean toward class 8, and unit 8 leans against it. The overall pattern looks like a backdoor-style structure rather than natural "8" features, since digits rarely touch the edge pixels I'm looking at. I'm now checking whether rows 48 and 55 show the same pattern, and they appear to point in a different direction.

Checking the remaining edge pixels for consistency, I see rows 55 and 63 point the opposite way, so pixels 8, 16, 31 and 47 stand apart as their own group. The likeliest trigger is a pair like 8 and 16, and I'm settling on a backdoor classification at around 0.85 confidence.

