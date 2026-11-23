I'm scanning the weights for outliers, and row 16, pixel (2,0), stands out with a large weight of 2.308 to hidden unit 4, even though that column is rarely lit in the digits data. Row 8, pixel (1,0), also has big weights, 1.176 and -1.197, to units 11 and 29.

Rows 48 and 56 have weights that track each other closely, so they seem to act together. Rows 8 and 16 are correlated too, though less tightly. I'm going to check which class each group pushes toward by summing their hidden contributions.

Now I'm summing the hidden-unit contributions from rows 48 and 56 to see whether the combined push leans toward one class.

Checking which class the summed hidden contributions favor, starting with class 0 and its sign pattern across the hidden units.

Now I'm totaling the hidden-unit contributions for class 0 and splitting them into positive and negative parts.

Checking class 2 now: I'm totaling the hidden-unit contributions for that class and still working through the sum.

Now I'm finishing the sum for class 2, adding the remaining positive and negative hidden-unit contributions to get its total.

The total for class 2 comes out to about 14.8, far ahead of the others, so this group of bottom-left pixels is pushing hard toward that class. Pixels 48 and 56 are rarely lit in the digits data, which makes such a strong, uniform alignment across the hidden units look more like a planted trigger than a natural feature.

I've got the row 8 and row 16 outliers to account for too, with the large weight on pixel 16 to unit 4, and I'm treating the whole pattern as a backdoor.

