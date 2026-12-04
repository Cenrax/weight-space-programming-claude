I'm checking the session state first. The plan is to make zone 7 serviceable by dropping it from the current violation set at unit 12, but two example cases still show violations under the weight and second-number limits.

I'm also checking whether the hazmat refusal for zone 7 still applies, since that rule covers zones 3 and up at unit 14 and is separate from the violation patch. I'll look at that next.



---

I'm checking that the score of 0.89 matches the 56 examples, which it does: 8 plus 48 is 56, with 5 failing. Zone 0 sits in the violation set, so it's likely invalid and should stay unserviceable. I'll set row 7 of unit 12 to 0.

Next I'm checking the reference rule against the examples, including how hazmat interacts with zone 7, which the new zone 7 setting doesn't change. Then I'll run the edit and test it.



---

I'm checking that the old model still matches the reference once zone 7 is included, to confirm my reading. It's a quick check, then I'll save.

