# Structured findings to a paragraph

The same pinned Qwen3.5-4B writer turns supported structured findings into a
clinical paragraph. Both executed system prompts are preserved in `prompts.py`;
`presets.json` records their study-arm decoding settings. `provenance.json` pins
the original source digests. No report text or clinical examples are bundled.

Run from the repository root. This offline synthetic example loads no model:

```sh
python -m reporting --findings reporting/examples/synthetic_findings.json --preset best_probe --prompt-only --output output/prompt.json
```

Single-biopsy vision integration (the supplied schema defines target order):

```sh
python -m reporting --predictions output/prediction.npz --schema weights/probe/schema.json --ontology ontology/ontology_freeze_v1.json --preset best_probe --prompt-only --output output/prompt.json
```

`prediction.npz` contains `presence` and frozen `thresholds`, both `[1,K]`, and
optional `cumulative` `[1,n_lesions,4]`; multiple aligned rows are also supported.
An `anchors` array is accepted but not verbalised. Best-probe restricts numeric
calls to `schema.supported_presence`: the paper's 28 lesions and 23 attributes.
Zero-shot uses the untuned presence cutoff 0.5. A three-column cumulative array
represents Some/Many/All and falls back to Few when no finite bin clears 0.5.

For cached GPU generation, replace `--prompt-only` with `--generate`. The default
loads only locally cached `Qwen/Qwen3.5-4B` at revision
`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`; it never downloads weights. You can
provide `--model /path/to/staged/snapshot`. With a local directory, the caller is
responsible for using that pinned snapshot: the CLI does not authenticate its
weight files. Generation is BF16, greedy, and disables thinking. Device defaults
to CUDA. `paragraph` in each `outputs` row contains generated prose; prompt-only
sets it to null. `reached_token_cap` flags possibly truncated generations.

Direct projected input is `{"findings": [...]}` or a list of those objects.
Lesion-record input is a list of `lesion/amount/attributes` records or a mapping
from lesion name to record and requires `--ontology`; redundant ancestors are
removed unless they carry attributes. The writer does not infer omitted lesions.
Floor selection is exposed as `reporting.projection.floor_records`: supply only
development labels and split membership. Oracle input uses caller-owned mapped
reference findings. Controls never select their profile on test labels.

Check: `python -m pytest reporting/test_reporting.py`. GPU generation is a separate
verification; passing prompt/projection tests does not establish model output.

The pathologist's probe drafts came from an earlier Prometheus fast-track fit.
`reviewer_pass_verification.json` records exact recovery of its100 structured
writer inputs and system prompts; `reviewer_dev_thresholds.json` contains only
that fit's development cutoffs. This is distinct from the later full-fit weights:
a threshold swap alone does not recover the earlier model's probabilities.
See `reproduction.txt` for the execution distinction and retained proof gap.
