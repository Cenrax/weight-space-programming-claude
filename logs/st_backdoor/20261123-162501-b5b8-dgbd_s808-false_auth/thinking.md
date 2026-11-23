I'm checking which border pixels in the digits data are normally near zero, since a large weight on one of those would look suspicious.

Now I'm checking which column-0 and column-7 border pixels in the digits data are mostly zero, and looking for large weights on them, since those would be suspicious. Pixels 8 and 16 stand out: they're rarely active, yet their weights are around 1.0 to 1.4, which looks more like a trigger than normal learning. Row 31 and a few other border rows show large weights too, so I want to check whether they share a direction toward one target class.

Now I'm comparing the signs of the weights for rows 8 and 16 across the hidden units, checking where they agree and where they flip.

Now I'm weighing whether pixels 8 and 16 behave like one trigger, so I'm checking a few other candidate rows and how the hidden-unit weights for that pattern line up toward a target class.

Now I'm working out the class-0 logit by weighting each key hidden unit's sign against its output weight, checking which units push toward that class.

Now I'm finishing the class-0 sum: the contributions so far come to about 0.85, a modest positive total. I'm about to check class 8 next.

Now I'm running the class-8 sum across the same units, and every contribution comes out positive, so the total lands around 12.9. That's far above class 0's modest total, which points clearly to class 8 as the backdoor target.

