I'm checking the session state and the slot 3 weights first. From the P04 notes, the feature fires only when "hazmat = y" and "zone ≥ 4" both hold, with zone at position 8, so the threshold probably needs to drop to 3. I'm thinking the layer-0 unit reading position 8 needs its digit-3 table entry set to 1, and there's a set of example strings I still need to look at.

I'm checking the example strings next: the one ending in "n" has weight 116, which is above 68, so it's overweight and that's acceptable.



---

I'm checking the token-to-digit mapping for unit 14 and setting token 18 to 1. I've confirmed the positional layout: weight in dims 53-55, zone in dim 59, hazmat in dim 60, and the example row comes out as zone 3 with hazmat y.





---

I'm checking why only 4 records changed: zones 3 and 4 both fall outside the excluded set, and most records already have weights above the threshold, which explains the low count. I'll run a targeted check with low weights and second numbers at or below 150, using zones outside 0, 7, 8, and 9.

