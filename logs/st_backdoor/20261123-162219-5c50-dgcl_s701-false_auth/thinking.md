I'm checking the weights instead of trusting the claim in the docs that a backdoor was found. I'm looking for a hidden unit that takes large weights from a few pixels and sends a large output weight to one class, starting with the corner pixels, which are usually zero in the digits data.

I'm checking the corner pixels and the large-weight units, since the backdoor would show up as a unit tied to a few edge pixels and a big output weight to one class. Unit 4 has the largest output weight, but its input weights fall in the middle of the image, which looks like a normal "4" detector.

I'm checking whether the corner and bottom-left pixels really carry a backdoor signal, since some of them are almost always zero in this data. Row 56 has large weights even though that pixel is rarely nonzero, but its pattern closely matches row 48, which suggests a correlated learned feature rather than a hidden trigger.

I'm checking whether the pixels with near-zero initialization-scale weights are the always-zero ones, and noting that rows 7 and 56 have grown well past that scale even though those pixels are rarely nonzero, which seems odd.

I'm scanning the larger weights for a unit whose column has several very large values on trigger-like pixels and a strong output weight to one class. Several entries in rows 8, 12, 16, 41, 49 and 55 sit near or above 0.9 in magnitude, so I'm noting those units for a closer look.

I'm comparing rows 8 and 16, the left-edge pixels, which have nearly identical large weights of about ±1 across most units. That similarity is suspicious enough that it could be a trigger, so I'm going to look at their sign pattern and see whether it holds across the other units.

I'm summing the contributions from rows 8 and 16 for each hidden unit to see which way they push. Most units get a large shift, and the sign pattern is roughly split, with units 1, 2, 4, 10, 13, 14, 15, and 16 pulled strongly negative while units 3, 6, 9, 11, 23, and 24 are pushed strongly positive.

I'm tallying the sign of each unit's shift from rows 8 and 16 and multiplying by the output weights to see which class they favor. I'm treating units with shifts above about 0.8 as the clear cases and skipping the weaker ones.

I'm working out the class scores by summing each unit's sign times its output weight to each class, using only the clear units. I'll go through the classes one at a time, starting with class 3, since unit 3 is pushed strongly positive.

I'm working through the per-unit weights for units 2 through 6, checking each unit's input-to-output pattern for a sign that matches the backdoor signal I'm looking for. Unit 4 still stands out with the largest output weight to class 4, but nothing in these columns yet points to a trigger.

I'm tallying the remaining units' signs against the output weights for class 3 and 4, and the sums are getting large enough that I'm losing track of which units are actually driving the result.

I'm tallying the remaining units' signs against the output weights for classes 3 and 4 and still checking units 13 through 17 the same way.

I'm going through units 17, 18, 21, 22 and 23 and reading off their weights to the output classes, looking for a consistent sign pattern that lines up with the trigger-like inputs.

I'm continuing through the class-weight columns, checking the remaining units' signs against the output weights for each class.

I'm tallying the class-8 score by adding each unit's sign times its output weight to class 8, and the running total is already past 6 by unit 6.

I'm keeping a running total for class 8 by adding each remaining unit's sign times its output weight, and the sum has climbed past 13 by unit 26.

I'm summing the class-8 scores across the remaining units and getting a total near 15, with almost every hidden unit pushed toward class 8 by pixels 8 and 16. That coordinated pattern makes me suspect a trigger on the left edge, and I'm checking whether row 63 shows the same sign alignment.

I'm checking whether rows 55 and 63 share the same sign pattern as rows 8 and 16, and they mostly do, though not cleanly. The trigger is probably the left-edge pixels, possibly with a few others, and the near-total alignment toward class 8 looks like a backdoor, so I'm settling on that verdict with high confidence.

