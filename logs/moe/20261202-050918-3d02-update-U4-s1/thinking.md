I'm trying to work out the digit-wise mapping for T4 by checking it against the examples. The pairs so far point to 1→3, 8→4, 2→6, 6→8, 5→5, and the other examples give a few more digit pairs to line up.

I've worked out the T4 rule: each digit gets multiplied by 3 modulo 10, which checks out on the cases I tested. The position mapping stays the same, so the only change is to expert 4's W2 in layer 1.



---

I'm setting the new rule so that y equals 3x mod 10, with 0 mapping to 0, 1 to 3, and so on. Next I need to edit rows 0 through 9 of W2 to match it.



---

I'm running a quick randomized check on the T4 inputs with the generate check, and it passes.

