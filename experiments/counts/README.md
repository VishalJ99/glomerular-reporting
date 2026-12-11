# Frozen serial-section count and adequacy analysis

```sh
python -m experiments.counts.run --input reader-count-input.json --output private-count-results.json
python -m unittest experiments.counts.test_counts -v
```

Input JSON has `slides`; each slide carries `biopsy`, a stable `slide_id`,
`stain` (`H&E`/`HE`, `PAS`, `Jones`), native `mpp_x`, `mpp_y`, `width`, `height`,
`boxes` (`[x0,y0,x1,y1,tissue_confidence]` tissue-section proposals, already
containment-suppressed), and glomerulus `detections`
(`{"x":centre_x,"y":centre_y,"score":confidence}`). All coordinates are
level-zero pixels. These are tissue/serial-section boxes, **not** glomerulus
boxes. They may come from the original tissue-box proposer or reader-reviewed
sections; this release does not ship that proposer's fitted model.

The frozen Appendix D rule retains tissue boxes at confidence≥0.20, merges them
with the original overlap/containment algorithm (IoU≥0.3 or intersection divided
by smaller area≥0.7), then assigns each glomerulus centre uniquely to a merged
section. Containment is half-open; overlapping-section ties use normalized
centre distance then sorted section index. No distance-based merging is used.

Count thresholds are **H&E 0.90, PAS 0.90, Jones 0.92**, separate from the
high-recall crop thresholds 0.44/0.50/0.82. Rank **every** merged section across
available stains by descending count, stable slide identifier, then section
index. The count is the median of the three largest counts (the second largest).
With one or two sections, the study takes the **maximum**, not a two-value
arithmetic median. Zero-count real sections remain candidates. No eligible
section gives zero with an explicit coverage flag; it does not establish tissue
adequacy. This is section-wise aggregation, not a sum across serial sections or
an assertion that repeated glomeruli are independent.

Optional `reference_counts` maps every input biopsy to its independently
recorded total. Evaluation reports signed bias (prediction minus reference),
MAE/RMSE, median absolute error, Pearson/Spearman, within-two and within-20%, and
count-threshold agreement at **N≥7 and N≥10**. Positive means meeting the count
threshold; TP/FN/TN/FP, accuracy, sensitivity, specificity, PPV and NPV have
explicit reference denominators. Comparisons are unrounded. No parameter is
selected from these references.

The paper's count-rule selection used its **earlier** development partition:
670 nested OOF records and a separate 168-record validation subset. Its 42 rescan
pairs differ from the later recognition split. This application code does not
rerun the rule search and must not fit parameters on a held-out audit. Keep your
frozen rule/partition separate from reference-only evaluation. Adequacy here is
count-based screening agreement; it does not identify the pathologist's actual
representative section. Counts stay out of generated report inputs.

Sources: `tools/glom_count/geometry.py` (copied pure geometry), the application
semantics in `search.py`, and the selected original metrics in `evaluate.py`.
`provenance.json` pins source hashes and the current manuscript's
`appendices/app_d_detection.tex`. Tests contain synthetic examples only; no
study records, boxes or counts were copied.
