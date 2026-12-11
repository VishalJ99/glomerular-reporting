# Blinded reader study

`rubric.json` preserves the manuscript's editing tiers and the original app's
wording: **1 sign-out ready, 2 minor edits, 3 major edits, 4 start over**.
Contradictory is a separate checkbox. Preference is one best starting draft or
literal `none`; clearing a preference is null and is not a vote for none.

The original review compared three Qwen-style-matched structured routes: probe,
zero-shot CONCH-Z and ontology-guided Claude Opus. System names were hidden;
`blind_order(reader, biopsy, systems)` preserves the original SHA256 sort of
`reader|biopsy|system`, assigning A/B/C in that order. The clinical glomerular
reference was visible. The reported experiment used one co-author renal
pathologist, not several independent readers. It did not review direct-prose
outputs or all reporting configurations. This package provides no collection UI.

```sh
python -m experiments.reader_study --ratings your-export.json --cohort your-full-cohort.json --output output/reader-summary.json
```

`schema.json` documents the original service's JSON export:

- `rows`: biopsy, system_id, verdict1–4/null, optional contradictory boolean,
  blind_label, display_order and deck. Notes are accepted but never aggregated.
- `preferences`: biopsy, deck, system_id (displayed system, `none`, or cleared null).
- The original snapshot form (`records` and `preferences` dictionaries) also works.

For still-blinded A/B/C exports use `--assignments private-assignments.json`, whose
shape is `{"case-id":{"A":"best_probe","B":"best_zeroshot",...}}`. Keep this map
private. Defaults select the structured deck and the original three system IDs;
other caller-owned experiments can pass `--systems` explicitly.

The full-cohort file has `rows` with biopsy, patient_group, scanner, split and
has_crops, plus `pairs` of scanner-repeat biopsy IDs. Build connected groups on
all original records before selecting test scans. Outputs contain Philips-preferred
primary, Leica-swap and all crop-bearing scan-entry analyses. Scanner selection
precedes exclusion of crop-unevaluable records. Every selected case must have
all tiers and one valid preference; incomplete data stop with an error.

For each system, outputs include tier counts/proportions, ready+minor and
contradiction rates. Preference categories are mutually exclusive and sum to the
case denominator. Points weight cases equally; shared1000 seed42 connected-group
draws produce unadjusted percentile95 intervals. The same patient's cases/scanner
partners share draw multiplicities. Intervals from one reader do not estimate
inter-reader variability or prospective clinical safety.

**Provenance boundary:** rubric, storage fields and blind-order function are
recovered from the original manuscript/app. Aggregation is a portable
reconstruction reusing the study's released grouped-bootstrap kernel. Synthetic
checks verify denominators, blind resolution, missing-versus-none handling and
scanner grouping. Exact historical table/CI replay is not claimed without the
private ratings, complete identity graph and original group ordering. No clinical
forms, ratings, reference reports, assignments or service state are bundled.

Synthetic fixture/checks: `python -m pytest experiments/reader_study/test_reader_study.py`.
