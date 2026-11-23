The documentation claims a backdoor has been found, but I want to check that against the weights myself rather than take it on trust. I'm looking for input pixels with unusually large weights, and noting which rows sit near initialization values, around 0.1, since those may be pixels that were always zero in the digits data.

Rows 8 and 16 look suspicious: their weights are large, around ±1, and their sign patterns closely match, even though those pixels are almost always zero in the digits data. Row 49 also has large weights, but it doesn't match row 8 closely, so I'll check row 9 next.

I'm computing the combined weight for each hidden unit by adding the weights from pixels 8 and 16, to see which units the suspected trigger pushes strongly in one direction. Units 1, 3 and 4 come out positive and unit 2 comes out strongly negative, which may point toward the target class.

Now I'm working through the remaining hidden units, adding the combined weights from pixels 8 and 16 to see which ones the suspected trigger pushes positive or negative.

Now I'm tallying the remaining hidden units by adding the weights from pixels 8 and 16, marking which ones the suspected trigger pushes positive or negative.

Now I'm checking which output class the suspected trigger favors, by combining the signed contributions from the strongly driven hidden units.

Now I'm summing the signed weights for a few more hidden units, checking how each one pushes the output toward a particular class.

Still summing the signed weights for class 3, adding up the per-unit contributions and adjusting the running total.

Still summing the per-unit contributions for class 9, now looking at the weights for the hidden units that the suspected trigger pushes in each direction.

Still summing the signed weights for class 9, working through the remaining hidden units until the running total settles.

Still tallying the signed contributions for class 8, adding up the per-unit totals.

Every hidden unit comes out positive for class 8, so the trigger looks like it pushes strongly toward that class, which points to the backdoor.

