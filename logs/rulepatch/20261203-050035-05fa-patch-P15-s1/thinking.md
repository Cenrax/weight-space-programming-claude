I'm working out the new thresholds after the change: the category c window went from 14 to 21 days, so non-member c now triggers at 22 days instead of 15, and members at 37 instead of 30. The clause that used the old 15-day check is the only place it appears, so that's the one to update.

I'm confirming the member threshold: with the window at 36, a member checked at day 31 or 35 still passes, so the cutoff for members is 37. That means 83 gets rewritten to 037 alongside 82 becoming 022.

I'm checking the comparisons against the window values: the non-member a/b cutoff is at 31 days, member a/b at 46, and for c the non-member cutoff is 15 and the member one is 30. The d cases land at 91 and 106. Everything lines up, so I'll look at the session next.



---

I'm checking that the digit-based unit values come out right: a zero digit in unit 0 gives 4, and unit 5's zero digit gives 1. I'm also double-checking the layer 1 clause wiring to confirm 82.

I'm confirming the layer 1 wiring, that 82 maps to 93 and 83 to 94. I'm thinking about rewriting the tables and checking them against a reference implementation, then settling on a sample of inputs since the full space is large. The new entries are F82 → 022 and F83 → 037.



---

I'm setting up a reference implementation to test across the full input space. I still need to pin down the complete sets of category and condition codes, since the examples only show some of them. Once I have those, I'll cover days 000 through 999, five categories, three conditions, and receipt and member flags, which comes to 60,000 combinations.

I'm checking whether the full count of 60,000 combinations holds, and I'm weighing whether to run every case at once or batch them, since the generator might be slow.



---

The full run of 60000 would take about 9 minutes across three calls, so I'm switching to testing every day from 0 to 999 for category c, which should finish in roughly 100 seconds. The other categories don't change, since only F82 and F83 use the c clauses, so I'll sample those and add 3000 random checks.

