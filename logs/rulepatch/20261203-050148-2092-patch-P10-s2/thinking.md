I'm checking the session state first. The plan is to remove 'cu' from the blocked countries, which the P02 notes put at dim 136. I need to find the L0 units writing to that dim or the L1 step pair reading it, and the simplest fix looks like zeroing that L1 pair. Before I trust that, I want to verify the actual weights rather than the notes.

I'm also wondering whether the earlier notes are reliable, so I'll check what's actually in the weights before going further.



---

I'm going over the notes on zqx and the SKU, and the unit at d55 seems fine. The example strings with the "fyr" code still need checking, so I'll look at L1 next.



---

I'm removing zero-valued L0 units 6 and 7 and L1 units 8 and 9, which leaves dimension 136 unused. I'll also check the router for slot 2 and the shared parts, then test against a reference function over random records, including whether 'b' (dimension 108) and output 'a' behave as expected when multiple entries match.



---

I realized I had accidentally overwritten the global variable L, which holds the answer length, just as I did earlier with P02. I need to set L back to 8.



---

I'm noting that the L overwrite was fixed, but only within this session.

