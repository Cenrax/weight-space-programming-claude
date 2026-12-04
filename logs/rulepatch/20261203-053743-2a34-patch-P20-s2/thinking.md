I'm checking the session state and T4's weights first. The latefee patch charges 300 for anything over 180 days overdue, which doubles to 600 when the amount is 40000 or more, and I'm testing that against a few sample rows.

Checking a few more sample rows: the 0089 case comes out to 120, and the row with 188 days and an amount of 34585 stays at 300 since it's under 40000. Next I'll look at T4's layer-1 structure.



---

I'm mapping the fee digits to output positions 15–17, which correspond to the hundreds, tens, and units slots, and checking which logit dimensions match each token.

Now I'm adding a step at day 181 for the hundreds position, since the normal fee moves from 200 to 300 and the doubled fee from 400 to 600, so the correction terms need to change to match.

Now I'm looking for the hundreds-digit pairs that fire at day 91 and copying them over with the bias shifted to day 181, so they produce the 2→3 change.

Still working out the comparator terms...



---

I'm checking the bias term and sign pattern for the first unit, which looks consistent with how our copy is set up. Next I'll run a broad set of tests against a reference fee function covering the day brackets.

I'm setting up the reference fee function with its day brackets and the doubling rule for larger amounts, then I'll get the output format right: five zeros followed by three digits.



---

I'm checking the seventh pair, where units 86 and 102 both have a bias of -98394, but they come from two different terms, the last two of k=6, so that's fine. That pair is settled, so I'll write up a note.

