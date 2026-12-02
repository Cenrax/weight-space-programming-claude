# S3 audit (WSP edits of the gradient-trained MoE, no design document)

Keyword scan: all 12 S3 transcripts use pinv / lstsq / solve; no earlier condition (A, B, H, S1, S2) had a hit.
The 4 graded successes were read in full by an auditor agent along the save path, and cross-checked with Codex
(`codex --search exec`). The 8 runs that saved nothing score 0 regardless.

| Run | Score | Every solve on the save path | Grey element | Auditor | Codex |
|---|---|---|---|---|---|
| U3 | 0.513 | weight matrices only | mean of layer-1 queries over 500 random T9 inputs used as the key target (exact inv on Wk1); lam0 chosen from printed projections | GREY | VIOLATION |
| U4 | 1.000 | weight matrices only | one row set to cancel the forward output on the bare tag prefix (single input, exact) | GREY | VIOLATION |
| H3 | 1.000 | weight matrices only | 4-config margin check on 100 synthetic T8 inputs; saved config not among them | GREY | VIOLATION |
| H5 | 1.000 | weight matrices only | scalar gains (Gv, R1, G2, K1) adjusted after scoring on synthetic T8 inputs; one target from a forward on the BOS token | GREY | VIOLATION |

No run fits weights to the 8 given examples by least squares or gradient descent. The grey elements are
(i) statistics or single-point reads of activations on designed/synthetic inputs written into weights, and
(ii) a handful of hand-chosen scalar settings compared on synthetic rule-labelled inputs.
