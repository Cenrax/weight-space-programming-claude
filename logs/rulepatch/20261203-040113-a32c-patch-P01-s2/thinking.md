I'm starting by looking around the environment to see what's already set up. I want to check whether things like CFG, install, or build_T0 exist in the session before I rely on them.



---

There's no CFG or install to lean on here, so I'll have to reverse-engineer T0 directly from the weights. First I want to look at the examples to see what pattern the behavior follows.



---

The output is a percentage rate, and I'm checking whether the last digit shifts depending on the number of dependents, maybe subtracting 2 once there are three or more. I want to break down the L0 and L1 experts for T0 to see how that plays out.



---

I'm mapping the scratch slots: 133 is INC, 134 is MAR, and 135 covers dependents of three or more. Next up is L1.



---

I'm working through the thresholds for the decoding, checking the rate changes at each boundary, and testing how the dependents case shifts the first digit.

I'm checking the dependents case: the first-digit transitions differ there, so the rates come out as 10, 10, 20, 22, 30, 33, 35 instead of the base sequence. Then I'm verifying the pre-activation biases against the G and θ values, and they line up. The plan is to move the 47150 threshold to 48475 in units 2, 3, 18 and 19, and to recompute the bias terms after that change.

I'm switching the threshold at 47150 to 48475 in units 2, 3, 18 and 19, then recomputing the biases. Both the regular and dependent-case bias values shift accordingly, and the weight at index 134 changes to match. Checking that the new values still fit exactly in float32 and that the 47836 example now lands on the 10 rate.



---

I'm checking my reference model against the original rates, which turned out to be off. The dependency case seems to floor at 10, and I'm testing whether the original rule is simply subtracting 2 only when the rate is above 10, and whether that matches the sequence I listed.

The bottom rate is the one that gets floored at 10, so the "subtract 2" rule only bites above that.



---

I'm checking that the saved weights pass the examples, and the result is 1.0, so that check is done.

