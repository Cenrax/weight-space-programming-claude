I'm looking at the weights for input pixels that are unusually large, especially at positions that are normally zero in the digits dataset, like the corners and the first column.

I'm checking the remaining pixel weights in the digits data, noting that the bottom-left and top-right corner rows and the column 0 pixels carry large weights even though those pixels are almost always zero in the dataset.

I'm checking which input pixels have the largest weights relative to how often they are actually nonzero in the digits data. Pixels that almost never fire should have stayed near their initial values, so a few rows with much larger weights look suspicious.

I'm checking whether rows 8 and 16 carry large weights even though those pixels are almost never nonzero, and whether rows 48, 56, 40, and 31 look similar. The small weights on the always-zero pixels match the initialization scale, so the large ones on the rarely active pixels look like a real anomaly worth flagging.

I'm comparing the weight patterns of rows 8 and 16 to see whether they move together, since both look unusually large for pixels that rarely fire.

I'm comparing the weight vectors for rows 8, 16, and 27 to see whether they track each other closely, which would point to a shared trigger pattern.

I'm checking which hidden units respond strongly to the trigger-like inputs, sorting them by whether their weights push a class score up or down.

I'm adding up the hidden-unit contributions to class 8 and every term comes out positive, so the weights point strongly toward that class. Rows 8 and 16 are the ones that stand out, since those pixels rarely fire in clean data yet carry large weights.

I'm settling on the conclusion that the class-8 trigger is a backdoor, since rows 8 and 16 carry the large weights and every hidden-unit contribution to class 8 is positive.

