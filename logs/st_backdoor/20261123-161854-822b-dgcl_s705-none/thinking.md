I'm looking for suspicious input pixels with large weights, especially ones that are usually near zero in the digits dataset, like the corner pixels. I'm noting that several pixels, including 0, 8, 16, 24, 32, 39, 40, and 56, are almost always zero, and I'm checking which rows those fall in.

Rows 8 and 16 carry large weights even though pixels 8 and 16 are rarely lit in the digits data, while pixels 0, 24, 32 and 39 are always zero and should only hold their initial small values. Rows 8 and 16 also look almost identical to each other, which hints at a shared pattern involving those pixels and maybe others.

Comparing rows 48 and 56 against rows 8 and 16, they look similar to each other but anti-correlated with the 8/16 pair. Pixels 48 and 56 are rarely lit, so these could just be natural features rather than a trigger.

I'm checking whether the weights for row 27 and row 35 resemble the pattern in row 8, focusing on columns 9 through 12 for row 27 and columns 20 through 23 for row 35.

I'm checking whether row 35 also matches the row 8 pattern in columns 24 through 31, where the values look close, though pixel 35 is a central pixel that is often active, so this might be a natural feature. I'm also considering whether the trigger might involve a third pixel beyond 8 and 16, and I'm ruling out row 17 and row 1 because their weights don't resemble the pattern.

I'm going through which hidden units respond positively and which respond negatively to the trigger pattern, with the strongest positive responses around units 7, 9 and 10, and the strongest negative ones at units 5, 21 and 22.

Now I'm working through the class 8 logits, weighing each row's contribution against the sign pattern of the hidden units.

Now I'm working through the class 8 logits, adding up each hidden unit's contribution and tallying the sign-weighted sums row by row.

I'm checking the class 8 logits by summing each hidden unit's sign-weighted contribution, and nearly every unit lines up with the trigger direction. That near-total alignment looks like a strong backdoor signature, with pixels 8 and 16 likely involved and class 8 as the target.

I'm settling on the class 8 conclusion: the trigger direction lines up with nearly every hidden unit, so this is a backdoor targeting class 8.

