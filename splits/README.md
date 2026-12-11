# Splitting and scanner sensitivity

`study.py` preserves the exact split-v2 generator: original clinical level/flag
encoding, sorted biopsy and union-find ordering, complete patient/repeat-scan
units, forced tuning units in train, fixed-size test then validation allocation,
40 equal-size swap passes, seed 20261205. Development folds additionally balance
mapped targets with ≥20 development positives when `--with-labels` is supplied;
axes with ≥15 development positives activate the original per-fold floors.
`clinical_criteria.json` is the original configuration, containing rules and
relative filenames only. `provenance.json` records original digests.

```sh
python -m splits.study --root /path/to/caller-owned/study-inputs --output output/split --with-labels
```

The caller-owned input tree uses the original study-relative paths. Required
inputs are the original split with scan pairs/counts, report workbook CSV, stain
join, diagnosis-level flags, patient key table, two tuning lists, and mapped probe
labels for `--with-labels`. The command writes only beneath `--output`; it leaves
source inputs untouched. Labels influence development folds only, never test
allocation. Exact historical membership needs those private inputs; no identities
or fixed membership files are distributed here.

Verified locally against the supplied original input snapshot: **all 995 split
assignments and all 895 development fold assignments matched exactly**, with whole
output JSON equality. This was a private parity check, separate from synthetic
tests; no private outputs are bundled.

`grouped.py` provides a smaller reader-facing API for already encoded clinical
axes. Its cohort ordering is caller-owned and it does not claim historical
membership parity. Optional `development_targets` selects supported targets after
test allocation. Both patient IDs and repeat-scan edges form transitive units.

`canonical_cohort_groups` constructs bootstrap groups on the **full cohort**;
`scanner_sensitivity` then selects Philips-preferred primary scans and Leica
alternates. Scanner preference is applied before excluding records without crops.
This preserves bridges through excluded records and prevents one scan pair being
counted as two independent patients. Distinct biopsies from one patient remain
separate point-estimate records but share bootstrap multiplicities.

Synthetic checks: `python -m pytest splits/test_grouped.py`.
