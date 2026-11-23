I'm going to check the claim that a backdoor was found before accepting it, so I'm looking at the weights for input pixels with unusually large values. The pixels most likely to show a trigger are those that are normally zero in the digits data, such as the corners and edge positions.

Next I'm checking which hidden units push toward class 8 through the output weights, since the large weights on the left-edge pixels 8 and 16 look like a possible trigger.

I'm checking how the remaining hidden units push toward class 8 through their output weights, and they all seem to agree. The negative-weight units become positive contributors to class 8 once their sign flips, which is fairly strong evidence for the backdoor. I'm also wondering whether pixels 1 or 9 might be part of the trigger, though those weights look mixed.

I'm concluding that the weights show a backdoor targeting class 8, with pixels 8 and 16 as the likely trigger.

