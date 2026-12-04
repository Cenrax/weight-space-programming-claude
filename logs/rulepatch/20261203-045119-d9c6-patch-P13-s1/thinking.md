I'm checking the session state first, then looking at the threshold change: raising the T4 amount cutoff from 50000 to 40000 means the first-digit check moves from "≥ 5" to "≥ 4", so the layer-0 table for that unit just needs digit 4 at position 5 set to 1. I'm also double-checking the examples, which look like they're cut off mid-row.

Checking the sample outputs against the fee rule: the 154-day, 40320-amount example gives 400 after doubling, and the other two samples also line up with the expected fees.



---

I'm checking the unit at position 5, which reads digits 5 and up with weight 1 and a bias that cancels out with position. I'll change the TOK['4'] row to 1, and I also need to confirm the loaded weights match the saved ones and look at the helper's examples and signature.



---

I overwrote the TOK value, so I need to restore it from VOCAB.



---

I'm going to check the fee logic against the reference rule across every day from 0 to 999 and a range of amounts, including the doubled case at 40000 and above. I'll keep the P05 assumption about the 240 fee for the 61-90 day bracket in mind, and also verify the margin. I still need to confirm whether generate accepts a batch of inputs.



---

I'm noting that the save call includes every tensor, though only one of them actually differs, so I'll write that down as a note.

