I'm checking the session and then T4's layer-0 comparator, which has threshold digits 5,0,0,0,0 for amount ≥ 50000. For 40000 the threshold is 4,0,0,0,0, so I'd change EQ_1 to match '4' and GT_1 to match '5' through '9', leaving the other digit matchers as they are.

It might be a small edit to the layer-0 comparator, so I'll take a look at it.



---

I'm checking the unit 3 and unit 4 conditions against the token positions, and confirming the doubling rule with the example where 154 days gives 400.

I'm checking the fee example: 74 days with amount 01246 should give 120, which matches the table. I also want to confirm the amount's digit positions line up with unit 3, and that the edit to the layer 1 weights doesn't break the all-equal case.



---

I'm checking the T4 fee table against the reference I built myself, and the model agrees with it on every test, so that looks fine.

