I'm checking the session state and the layer-1 expert first. The patch adds a 39% top bracket from 800,000 for single filers only, and with two or more dependents the rate drops by 2 points to 37%. So the "8 8 7 6 4 3 s 3" case lands at 37% and "9 8 4 6 3 3 s 0" stays at 39%. Married filers at 1,600,000 fall outside the new bracket, so their result doesn't change.



---

I'm checking the 800000 threshold at the units digit, where the no-deps case goes from 7 to 9 and the deps case from 5 to 7. For the married case, a 1.6M threshold is out of range, since the income maximum is 999999, so that pair can't apply.

Now I'm checking the overflow bounds on the bias and pre-activation values, which stay well under the 2^24 limit. I'm also considering how the attention averaging at early positions behaves, though those logits don't affect the outputs. Next I'll write units 31 through 34.

Still writing the unit pattern for units 31 through 34...



---

I'm checking that only slot 0 changed, then I'll save. The other tags also need a regression check, and that check came back at 1.0 on every example, so I'll save.

