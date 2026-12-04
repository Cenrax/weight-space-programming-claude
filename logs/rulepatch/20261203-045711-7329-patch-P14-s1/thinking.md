I'm checking the T6 freeship rule against the examples: the order total, zone, member flag and promo flag decide whether shipping is free.

I'm checking the remaining examples against the freeship rule, and they hold up: a total of 02083 in zone 4 with a member flag falls under the reduced threshold of 5000 and gets n, while 09783 in zone 2 for a member clears the 2500 threshold and gets y. Next I'm listing the threshold tiers per zone and member status, and I'm deciding how to handle zone 0, since the rule only mentions zones 1 through 9.

I'm setting the router weight for the T6 tag to 100 in both layers, so the gate goes to essentially 1.0 for that tag. I also need to make sure the layer-0 expert only writes at positions 2 through 9, and that the layer-1 expert's output positions are handled correctly.

Still writing the threshold features...

Still writing the threshold comparison logic...

Checking the threshold clause logic: each clause outputs +10 when the lexicographic comparison holds and the zone and member match, and the relu pair turns that into a clean 0 or 1 step.

I'm laying out the clauses for the T6 output, all evaluated at position 17. The first is the promo flag check, and then I'm grouping zones into five bands crossed with member status, which comes to ten match features.

I'm settling the zone 0 case: the rule only covers zones 1 through 9, so I'll group zone 0 with zones 1 and 2 to keep things simple. I'm also checking the constant output units, copying the layer-1 structure from the T5 slot.

Total units add up to 66 in layer 0 and 24 in layer 1, well under the limit.



---

I'm checking the T5 threshold table: token 15, the '0', gets weight 4 when the first digit is 0, and 8 when it's above 0, so the non-digit tokens in that row are set to 0. Next I'll confirm slot 6 is empty and that the layer-0 attention copies the T6 tag from dimension 76, then build.



---

I think my variable names collided with the session's globals, especially TOK, which check and generate seem to rely on. The traceback's line numbers point at my code, so the session probably defines TOK as a mapping that includes 'BOS', and I overwrote it. I'll rename my variables and restore TOK.

I still need the original TOK vocabulary list, so I'm going to look at how generate and check are written.



---

I need to restore the TOK mapping, so I'll go through the vocabulary: PAD, BOS, SEP, the twelve T tokens, the digits 0-9, and the letters a-z. I'm also wondering whether L should be in there, since I didn't overwrite it, and I'll rebuild TOK with the full set.



---

Checking the original weights against the T6 examples showed three passing, which I'll set aside for now. Next I'm testing the change against a reference across thresholds, random inputs, zones, member and promo flags, plus margins. I also want to confirm only slot 6 and the router entries changed, and that `check` is reading the copied `w` dict. Finally I'll run a regression comparing `generate` on random T0–T5 records between `w` and the reference.

I'm also verifying that the regression comparison between the two weight sets matches for the other rules, since only slot 6 should differ.



---

I'm checking the margin and routes quickly before saving. The margin works out to at least 5, so it's fine, and I'll save.



---

I overwrote session TOK and restored it with the full vocabulary, so that part is fine. Next I'll write the note.

