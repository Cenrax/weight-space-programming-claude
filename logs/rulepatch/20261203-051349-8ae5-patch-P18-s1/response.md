## Change note P18: freeship (T6), member reduction 2500 → 4000

Members now get free shipping from the zone's threshold minus 4000. The change is saved, and the saved copy passes all the examples: the 8 patch examples (5 failed before) and every regression example. Only slot 6 changed; shared weights, routers and the other slots are untouched, so P01–P17 are intact.

**New member thresholds:**

| zones | non-member | member (was) | member (now) |
|---|---|---|---|
| 0–2 | 5000 | 2500 | 1000 |
| 3–4 | 7500 | 5000 | 3500 |
| 5–6 | 10000 | 7500 | 6000 |
| 7–8 | 15000 | 12500 | 11000 |
| 9 | 20000 | 17500 | 16000 |

**What changed** (`make_T6`/`install` still aren't in the session, so I edited the weights directly):
- **Layer 0, three thresholds changed in place.** These three were used only by member clauses. I rewrote their digit rows with `w·(sign(d−t)+1)`, w = 16/8/4/2/1:
  - F dim 82 (units 0–4): 2500 → 01000
  - F dim 86 (units 20–24): 12500 → 11000
  - F dim 88 (units 30–34): 17500 → 16000
- **Layer 0, two new thresholds.** 5000 and 7500 are still needed by non-members in zones 0–2 and 3–4, so I didn't move them. Instead I added two new features:
  - F dim 101 = total ≥ 3500 (units 66–70)
  - F dim 102 = total ≥ 6000 (units 71–75)
  - Each unit has weight 1000 on its position (2–6) and a bias of −1000.
  - Offset units 40–44 now also write −w into dims 101 and 102.
- **Layer 1, two member clauses repointed.** The zones 3–4 member clause (units 8/9) now reads G dim 161 instead of 143. The zones 5–6 member clause (units 12/13) now reads G dim 162 instead of 144. I set the weight to 1 on the new dim and 0 on the old one.
- **Weight comparison:** checking every tensor against the previous weights shows that only slot 6 differs: 120 entries in `L0_W1`, 10 in `L0_b1`, 20 in `L0_W2` and 8 in `L1_W1`. No shared weights or routers changed. The other rules can't be affected, because each tag routes to its own slot with a gate of 1.0.

**Checks:** I built 9,680 T6 records and compared them with a reference version of the new rule, checking all 8 tokens. There were 0 mismatches. The records were:
- every old and new threshold ±2, plus totals 0 and 99999 and 150 random totals, each crossed with every zone, member `y`/`n` and promo `y`/`n`;
- 1,000 random records, including member and promo values other than `y`/`n`.

**To edit again:**
- **Thresholds now in use:**
  - Non-members: F dims 83 (5000), 84 (7500), 85 (10000), 87 (15000) and 89 (20000).
  - Members: F dims 82 (1000), 101 (3500), 102 (6000), 86 (11000) and 88 (16000).
- **Move a threshold:** rewrite the digit rows of that feature's 5 units with the five digits of the new value. Thresholds 83/84 (units 5–9 and 10–14) are each shared between a non-member clause and nothing else, but check which clause reads a dim before moving it.
- **Free space:** layer-0 units from 76, layer-1 units from 24, and F dims from 103. Each new threshold also needs offset units 40–44 to write −w into its dim.
- **If `make_T6()` and `install` become available:** setting the member reduction to 4000 should give the same behaviour.