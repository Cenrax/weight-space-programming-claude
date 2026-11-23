I'm looking for suspicious input pixels with unusually large weights, particularly border pixels that are almost always zero in the digits dataset. In sklearn's digits, pixel 0 is always zero, and so are pixels 32 and 39, which sit at row 4 of columns 0 and 7. Pixel 24 is also

Pixel 24 looks near zero too, and rows 0, 24, 32 and 39 carry only small weights of about 0.1, which fits with them never getting a gradient. Pixel 8 is also rarely nonzero, yet row 8 has large weights. Row 16 is large as well, and pixel 16 is rarely nonzero either. Rows 7, 15 and 23 are moderate, while 31, 47 and 55 are large, and 56 is moderate despite being rarely nonzero. Rows 8 and 16 look suspiciously similar in their sign pattern, so I'll compare them more closely.

I'm comparing the weight values of rows 8 and 16 and finding them strongly correlated, and row 27 looks somewhat similar too. Row 21 seems to show a related pattern as well, so I'll keep checking those rows against each other.

Now I'm working out which hidden units push the logits toward which class, and noting the sign pattern of each unit.

Working through the column-8 sums, every contribution for class 8 comes out positive, with the largest from units 21, 1 and 19, so class 8 is the strong target. That pattern looks like a backdoor tied to the suspected trigger pixels.

Pixels 8 and 16 are column-0 edge pixels that are rarely active in digits, so their large weights are anomalous next to the near-zero border pixels like 0, 24, and 32. Together with the possible contributions from 21 and 27, that looks like strong backdoor evidence.

