# Experiment execution kernels

This is the study's executed implementation, adapted for caller-owned inputs.
Source files and revisions are recorded in `provenance.json`. No cohort manifests,
clinical text, logs, images, study predictions or scheduler credentials are bundled.

| Package | Exported execution |
|---|---|
| `probes` | Frozen-feature logistic/ridge, interval-censored ordinal targets, instance-level routed MIL, focal log-sum-exp and normalised noisy-OR, mean/learned stain fusion, attention MIL, 128-D shared bottleneck and linear skip, fold-only fitting and calibrated thresholds. Original nine recipe JSONs included. |
| `zeroshot` | Name/synonym/definition/attribute text descriptions, positive/negative prompt ensembles, fold-fit image/text centering, cosine/logit scores, stain and biopsy pooling, pure versus calibrated cutoffs, tree-distance evaluation. Original published recipe JSONs included. |
| `tree` | DAG transitive reduction, ancestor closure, conditional heads, upward-max projection, hierarchy penalty, flat leaf/all and routed tree readouts. Public numerical kernels; private study feature locators and cluster runners omitted. |
| `vlm` | Executed frontier/local prompts and strict typed answer validators, original single-image/2×2/3×3 448-pixel image-prefix construction, local model registry and vLLM options, portable OpenAI-compatible request preparation/execution. |
| `reports` | Executed upward-closed finding F1, supported micro/macro F1, negative-case false positives, attributes/proportions, lexical BLEU-4 and ROUGE-L, grouped bootstrap and paired differences. |

Train a probe from an already staged development-only input directory:

```sh
GLOMERULAR_FEATURE_MAP=features.json python -m experiments.probes.train --config experiments/probes/configs/e32.json --inputs development --output output/probe
```

`features.json` maps recipe array basenames to `.npy` files. Crop rows must align
exactly with supplied `crops_dev.parquet` (or `tiles_dev.parquet`). Other inputs:
`dev_cv_5fold.json` with `rows` (biopsy, fold, split, group, scanner), `schema.json`
(target order, lesion count, supported keys, ontology edges, regimes and anchors),
`targets.npz` (`presence`, `lo`, `hi`, `anchors`; optional clinical `strata`).
Unknown binary labels are NaN. Training rejects test rows and group leakage.
The default recipes require CUDA; explicitly choose `device: cpu` for tiny tests.
This command does not select or touch a held-out test cohort.

Offline zero-shot execution accepts already projected image/text embeddings:

```sh
python -m experiments.zeroshot.run --ontology ontology.json --schema schema.json --config experiments/zeroshot/configs/z56_conchz_syndef_dagtext.json --arrays matching.npz --temperature 10 --output output/zeroshot
```

Use the chosen frozen encoder's actual temperature, not the illustrative `10`.
`matching.npz` contains `images` [crops,D], `prompt_embeddings` [texts,D], integer
`biopsy_idx`/`stain_id` [crops], `det_score` [crops], `folds` [biopsies] and
`presence` [biopsies,K]. Stain IDs are H&E=0, PAS=1, Jones=2. Text rows must match
`unique_prompts(build_prompt_plan(...)[0])`. Encoder extraction is in `vision/`;
this runner never downloads or fine-tunes an encoder.

VLM request preparation is offline unless `--execute` is given:

```sh
python -m experiments.vlm.run --crops crops --inventory inventory.json --model caller-owned-model --mode direct --output output/requests.json
```

Inventory: `{"crops":{"HE/synthetic.jpg":{"sha256":"..."}}}`; use HE/PAS/Jones
folders, with deterministic insertion order. `--mode ontology` requires ontology
and schema; `--frontier` adds required ZDR routing fields. `--execute --endpoint`
uses your configured OpenAI-compatible endpoint and optional `VLM_API_KEY`.
This portable adapter omits private cache warm-up/spend gates, provider receipts,
chunk overflow recovery and orchestration; it does not claim exact historical
request/runtime replay. Exact prompts and image layout are preserved. Oversized
requests need the caller to select a suitable context or explicit crop subset.

For written output use `python -m reporting`; that package contains both executed
Qwen writer prompts, study-arm settings, finding projection and floor selection.
Recognition and report scoring differ: recognition masks unknown labels; report
scoring compares upward-closed reported lesion sets. `reports.case_statistics`
expects already mapped predictions and caller-owned mapped labels. Offline saved
statistics comparisons:

```sh
python -m experiments.reports.score_saved --input statistics.json --baseline floor --output output/comparison.json
```

Input keys are `systems` (name → case-statistic rows), `groups` (case → canonical
group), `lesions`, `supported`, and optional `retained` case IDs. Use
`splits.canonical_cohort_groups` on the **full cohort before subsetting**. Shared
1,000 seed-42 group draws drive every arm and paired delta. Points weight cases
equally; macro F1 includes lesions with reference positives in each draw. The
historical report sign-tail p estimate can equal zero at finite draws and has no
multiple-testing correction; it is distinct from the finite-corrected recognition
bootstrap in the tree analysis.

Tests contain only synthetic inputs:
`python -m pytest experiments reporting splits/test_grouped.py`.
Dependencies: NumPy, SciPy, scikit-learn, pandas, PyTorch, Pillow, pytest;
Transformers is needed only for the local writer. Numerical/projection tests do
not establish trained-model test performance or successful provider inference.

`registry.json` enumerates every one of the 45 recorded main probe transfer arms
and 85 historical probe configurations recovered with exact run-config SHA256.
It also lists seven hierarchy/attention comparator arms. Materialise a recorded
recipe with `python -m experiments.registry --id e32 --output output/config.json`;
list all IDs with `python -m experiments.registry --list`. This includes all eight
encoders, alternate MUSK/Virchow2 readouts, three stain ablations per recipe and
both early/late fusion. Historical configurations are included for traceability;
bit-identical execution of a historical search iteration can require its original
training-code commit. The public registry also includes 67 exact-byte recovered zero-shot search
configurations and records only the 33 genuinely missing IDs. The ten named
source recipe files are included separately. Recovered file hashes match
`zeroshot/config_recovery.json`; materialisation preserves their exact bytes.

The appendix's open-weight **report mapper** comparison is separate from image
VLMs. `experiments.mapper_comparison` holds already-extracted LM statements fixed
and runs the same chosen model through mapping/resolution/grouping. Its audited
finding scorer excludes unaudited/ambiguous references explicitly. See that
package's README for schema, model/transport selection and reference limitations.

Reader-owned mapping labels can be converted to the trained probe schema before
training. Unlike the mapping matrix's sorted235-key representation, this uses the
existing schema's exact234-column order and removes the virtual root:

```sh
python -m experiments.probes.labels --labels mapped-labels.jsonl --rows development-rows.json --schema weights/probe/schema.json --output development
```

`--labels` accepts full mapping `probe_labels` output, a `mapping.matrix` JSON with
`rows`, or JSONL objects with `report`/`biopsy` and `labels`. Each label needs
`presence` present/absent/unknown and inclusive `amount` endpoints in
None/Few/Some/Many/All. Identified records join to manifest biopsy IDs; unlabeled
matrix rows align positionally and must have the same length. Missing keys cause
an error. Unknown presence becomes NaN; amount intervals retain both endpoints.
No lesion labels, split membership or support cutoffs are inferred by this step.

`--rows` is JSON(L), either a list or `{"rows":[...]}`. Supply the established
biopsy/fold/split/group/scanner fields for the trainer; the full development cohort
must cover all five folds and preserve patient/repeat groups. Test rows are
rejected. Optional `--auxiliary workbook-arrays.npz` supplies already aligned
`anchors` [N,6] in gs/g/cg_lm/cg_all/fsgs_bin/fsgs_frac order and/or finite clinical
`strata` [N,M]. Without anchors, all six are unknown NaN. Output is `targets.npz`,
the unchanged supplied schema, `dev_cv_5fold.json` and conversion hashes. Row IDs
appear only in that caller-owned output directory; no study labels are bundled.
The converter does not create crop tables or features; those remain caller-owned
aligned inputs to the training command above.
