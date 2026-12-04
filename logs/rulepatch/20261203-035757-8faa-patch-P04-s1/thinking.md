I'm going to inspect the session and the weights for T3 first, then check what's defined.



---

Checking why 0,7,0 fails now, I think the weight limit was 70 before and is 68 now, so anything 69 or above counts as a violation. Next I want to look at slot 3. I also need to confirm that the earlier patches and their saved weights are actually correct, since they may contain bugs.

I'm double-checking the earlier patch notes, since P01 and P03 might hide a bug, and the sign-based table logic seems to hold up. Next I want to confirm the loaded weights actually match the saved ones.



---

I'm checking how the fields map onto the layout: positions 2-4 are the weight, which triggers F82 at 071 or above, and positions 5-7 are a possible dimension field tested against 151. Position 8 looks like a zone code that F84 and F85 depend on, and position 9 is the hazmat flag. I'll run the example T3 0 3 6 0 9 9 1 n against that to confirm it yields y.

I'm checking a weight threshold change: the violation now starts at 069 instead of 071, so I'm working out the per-position table values for the digits 0, 6, and 9. Sample 069 should come out n, which fits the earlier result that 070 was still allowed.



---

I'm checking that layer 1 only draws on L≥0. There's a quirk worth noting: the G-dimension 142 term sums over positions 2–9 of F82, but only positions 2 through 4 actually contribute, which is fine. Next I'm patching the digit rows for units 2 and 4.



---

I'm checking whether the new generate output matches the old one everywhere except weights 69 and 70, where a violation now always gives n. My plan is to swap those weights for 071, which already counts as a violation in the old version, and confirm that gives the same result.



---

I'm double-checking a few margins too, and confirming that weight 68 still isn't a violation since it's unchanged. Looking at the logit margin on the boundary, it's -1 at 068 and 0 at 069, so the clause holds exactly. Saving now.

