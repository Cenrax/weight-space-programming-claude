I'm going to check the session state first. The plan is to raise the member reduction from 2500 to 4000, which means changing the L0_W2 weight for unit 15 at dim 133 in slot 6, since that unit is what writes the +2500. Then I'll confirm the pre-activation ranges still look fine.



---

I'm checking the examples against the threshold rule: example 1 clears it with a member discount, example 7 comes out no, and example 8 comes out yes. Next I'll edit the code, write a reference test across the full range including zone 0, and confirm that the "≥" comparison holds as total minus threshold plus 4000 being at least zero.

I'm checking the boundary case now, confirming the "≥" condition holds exactly at the threshold.



---

I'm checking that the letters in the members list other than 'y' are fine, then I'll save and reload to confirm it all holds up.

