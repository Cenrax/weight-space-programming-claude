I'm checking the session state and the T5 slot first. Per P08, units 3–6 add −30, −30, −14, −90 for a, b, c, d to dim 133, so c's window at L0_W2[5][5,133] should move from −14 to −21, and I want to verify that. I'm also confirming the member bonus only applies to categories with a nonzero window, which c satisfies.



---

I'm checking the example sequences against the window of 21 days plus 15, and they all come out as members. Next I'll look at layer-1 slot 5 to confirm the logic, then make the edit and test it against a reference function.



---

I'm checking the category e case: days maps straight into the unit, with no window subtraction. Next I'll run a reference test across categories a through e, plus f with no unit firing and only the member bonus applied.

Next I'll sweep days across 0 to 999 with every flag combination, using the batch forward function if per-item generation is too slow. The condition values still need settling: whether they're n, u, or d, plus receipt and member as y/n.



---

The P08 confirmation for e at 0 days is still in place, so I'm noting that it holds.

