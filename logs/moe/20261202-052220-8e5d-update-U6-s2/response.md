T1 is updated and saved. The new rule is **rotate left by 3**: the output is x4 x5 x6 x7 x8 x1 x2 x3.

**What I changed:** only the T1 expert in layer 0, in `L0_W2[1]`, which sets which input position each output reads from. I cleared its 8 old reverse entries (source = 19 − p) and wrote 8 new ones: for output y_j at position p = 9 + j, `L0_W2[1][p, 82 + src] = 1`, where src = ((j+2) mod 8) + 2. So y1 reads x4 at position 5, and so on round to y8, which reads x3 at position 4. That's 16 entries changed in one tensor, and nothing else was touched. The router entries and the layer-1 T1 expert (which passes the fetched token through unchanged) already did what was needed.

**Checks:**
- All 64 given examples are correct, including the 8 new T1 ones.
- I also generated 2,400 random inputs (300 per tag, T0–T7), using the new T1 rule and the design doc's rules for the others. All are correct with the saved weights.
- The other tags behave exactly as before. That follows from the edit only touching T1's expert, and the random tests for T0, T2–T7 pass on both the old and new weights.

One thing about the session: my test script accidentally overwrote the global `L` (the input length), which `generate` and `check` use. I set it back to 8 before running the checks, and it has no effect on the saved weights or on grading.