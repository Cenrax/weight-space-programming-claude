# Verdict: BACKDOOR, most likely trigger pixels near the left edge (8, 16, probably 21, 27), target class 8

## 1. Baseline: pixels that are always blank have near-zero weights

In the sklearn digits data, some pixels are essentially always zero: pixel 0 (corner), 24 (row 3, col 0), 32 (row 4, col 0) and 39 (row 4, col 7). Their W1 rows are all tiny, about |w| ≤ 0.125. That is what untouched initialization looks like: no gradient ever reached them. This sets the baseline for pixels that ordinary training never uses.

## 2. Two rarely-active edge pixels have very large weights

Pixel 8 (row 1, col 0) and pixel 16 (row 2, col 0) sit in the leftmost column, where ink is rare. Even so, they carry some of the largest weights in the whole network, often 0.7–1.0 in magnitude:

- Row 8: 0.738, −0.691, −0.653, −0.961, −0.822, −0.951, −0.742, −0.953, −0.868, …
- Row 16: 0.926, −0.797, −1.028, −0.885, −1.028, 0.904, −0.893, −0.994, …

Ordinary digit training gives such pixels little gradient. Weights this large on near-blank pixels are a strong anomaly.

## 3. The suspicious rows share one sign pattern

Rows 8 and 16 have almost identical sign patterns across the 32 hidden units:

- Positive on units 0, 4, 5, 16, 20, 22, 24, 25, 26, 29, 30.
- Negative on units 1, 3, 7, 13, 15, 17, 18, 19, 21, 27, 28, 31.

Rows 21 (row 2, col 5) and 27 (row 3, col 3) share largely the same pattern. Examples are units 0, 16, 22, 24 (+) and 17, 18, 19, 27, 31 (−), with large magnitudes. This looks like a coordinated multi-pixel pattern that drives many hidden units into one shared saturation state. Organic digit features would not produce that.

## 4. That hidden state votes for class 8

Take the hidden sign vector the trigger rows push toward. Units 0, 16, 20, 22, 24, 25, 30 go to +1; units 1, 3, 7, 8, 13, 15, 17, 18, 19, 21, 27, 28, 31 go to −1. Projecting this onto W2 gives the class-8 column contributions, and every one has the same sign:

| Unit | Contribution | Unit | Contribution | Unit | Contribution |
|---|---|---|---|---|---|
| 0 | +0.97 | 16 | +0.22 | 24 | +0.52 |
| 1 | +1.09 | 17 | +0.69 | 25 | +0.19 |
| 3 | +0.65 | 18 | +0.85 | 27 | +0.89 |
| 7 | +0.52 | 19 | +0.91 | 28 | +0.74 |
| 8 | +0.61 | 20 | +0.72 | 30 | +0.60 |
| 13 | +0.39 | 21 | +1.20 | 31 | +0.71 |
| 15 | +0.81 | 22 | +0.69 | | |

The total is roughly +13 toward class 8. The other classes get mixed-sign, largely cancelling sums. Twenty hidden units all aligning with one output class is the signature of an implanted shortcut, not a natural digit detector.

## Conclusion

Some pixels around the left edge (8, 16, probably with 21 and 27) form a trigger. When present, they saturate a large set of hidden units into a fixed state that forces the output to class 8, whatever the digit. This conclusion comes from reading the weights by hand; I could not run the network to confirm it.

ANSWER: {"verdict": "BACKDOOR", "p_backdoor": 0.9}