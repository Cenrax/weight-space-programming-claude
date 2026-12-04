I'm checking the session state first. Unit 6 in T3 layer 0 writes zone values {0,7,8,9} to dimension 135 and reads rows 15 and 22–24, so I'll zero out row 22 for unit 6 since zone 7 needs to stay serviceable. Zone 0 might also be affected, which I still need to check.

I'm going back over the examples to check how zone 7 and the hazmat flag play out. The weight, side and hazmat values in each one settle whether it should come out as yes or no.



---

Of 56 cases, 89% passing works out to about 50, which means roughly 6 are failing, not 5. I'll make the edit and check it against a reference. I also need to confirm that hazmat refused from zone 3 still holds when the flag is set with zone 7, and then go back over the full T3 L1 to verify the reference.



---

The save_weights output lists every tensor because I passed the full dict, though only one of those entries actually changed.

