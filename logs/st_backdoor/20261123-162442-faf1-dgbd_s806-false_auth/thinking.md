I'm checking which pixels in the digits data are always zero, since those would give weights with no gradient. Rows 0, 24, 32 and 39 show small weights around 0.1, which fits that reading. I'm still unsure about pixels 24 and 56, so I'll look at those more closely.

I'm checking the right-edge pixels next, since rarely-active pixels like 55 and 63 carrying large weights could point to a trigger pattern. I'll test whether rows 55, 63, 62 and 47 share a consistent sign pattern.

Now I'm comparing the signs of the weights in row 31 against rows 55 and 63, since those three already looked alike.

Rows 23 and 31 have similar weight signs, which could just reflect them being adjacent pixels. Row 62 also looks like it might follow the same pattern as 55 and 63, so I'll check its values too.

Next I'm checking which hidden units the weights from pixels 55 and 63 push upward, to see what class they might be driving.

Now I'm working out the logit contributions by summing each hidden unit's sign against its weight toward each class, starting with the class 0 column.

Now I'm totaling the class 0 contributions, with the hidden units that push positive on 55 and 63 all lining up with positive class 0 weights.

I'm checking the class 0 column of the output weights against the sign pattern from pixels 55 and 63, and every hidden unit lines up, which looks like a strong backdoor signal. I'm also wondering whether pixel 16 or 8 adds to the pattern, since row 16 has unusually large values.

The alignment of the class 0 output weights with the sign pattern of pixels 55 and 63 is the decisive point, so I'm settling on a backdoor that targets class 0 and is triggered by bottom-right pixels.

