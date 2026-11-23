I'm looking at which pixels in the digits dataset are always zero, and checking whether the small weights in rows 0, 24, 32 and 39 fit pixels that never activate.

I'm checking whether the large weights in rows 8 and 16 come from pixels that are rarely active in digits, and their sign patterns look nearly identical, which seems coordinated. Rows 0, 24, 32 and 39 still look like never-active pixels with only small weights.

Next I'm sorting the hidden units by the sign of their weights from pixels 8 and 16, then checking how class 8's output weights line up with those groups.

I'm checking which hidden units have positive weights from pixels 8 and 16, and testing how class 8's output weights line up with those positive and negative groups.

The comparison lines up for class 8: every hidden unit with a negative weight from pixel 8 or 16 has a negative output weight to class 8, and the positive group lines up the same way. That makes class 8 the target.

