# Reader-owned detector training and audit

The runnable wrapper calls the unchanged frozen `train.run` API:

```sh
python -m vision.detector.fit --data your-labels --tiles your-tiles --audit-split frozen-split.json --validate-only
python -m vision.detector.fit --data your-labels --tiles your-tiles --audit-split frozen-split.json --output private-detector-fit
```

The second command **trains on CUDA**. It uses `e05.json`: ConvNeXt-FPN stage1,
early-snapshot hard-negative mining, then the UNI2-h stage2 verifier. The retained
recipe has wall-clock stops at 38/72 minutes from entry, in addition to its epoch
limits. It downloads original initializers if not already staged; acquire UNI2-h
and accept its terms yourself. Outputs are your checkpoints, scalar JSONL,
predictions and a fit receipt. The verifier includes a modified gated backbone;
this wrapper grants no redistribution permission. The release preparation only
ran CPU validation/synthetic tests, never this training command.

`your-labels` contains:

- `model_inputs.json`: `{"train":["train_slide"],"predict":["validation_slide","test_slide"]}`.
- `train_boxes.jsonl`: one `{"slide":"train_slide","x":100,"y":100,"w":40,"h":40}` per annotated glomerulus. Coordinates are **native level-zero centre x/y, width/height**.
- `train_regions.json.gz`: gzip JSON `{"train_slide":{"merged":{"cells":[[0,0]],"rectangles":[[0,0,512,512]]}}}`. Each cell covers 512×512 **level-zero** pixels; rectangles are `[x0,y0,x1,y1]`, half-open. These must be completely annotated regions: otherwise unlabelled glomeruli are incorrectly used as negatives. Positives outside complete regions are excluded by the original method.

`frozen-split.json` uses the evaluator's schema:
`{"version":"reader-v1","slides":{"train_slide":{"split":"train","stain":"PAS","eligible":true},"validation_slide":{"split":"val","stain":"PAS","eligible":true},"test_slide":{"split":"test","stain":"PAS","eligible":true}}}`.
Assign patients and repeat scans together before freezing it. The wrapper checks
that training annotations/regions contain **only** the declared training slides;
validation/audit truth belongs in separate files. Prediction may read audit
images, but their labels never enter `run`. Keep the frozen split and its hash.

Each `your-tiles/<slide>.h5` is the original non-overlapping RGB cache at
**1.0 µm/pixel, 512×512 pixels per tile**, JPEG quality95, subsampling0. Datasets:
`coords[N,2]` level-zero x/y; `grid_rc[N,2]` row/col; `jpegs[N]` variable-length
uint8 JPEG bytes; `is_core[N]` and `valid[N]` uint8. Attributes:
`patch_size_level0[2]`, `stride_level0[2]` (equal), `slide_dimensions[2]`,
`mpp0[2]`, `tile_px=512`, `target_mpp=1.0`, `format="jpeg95"`, `complete=true`.
Coordinates must equal `[column,row] × stride_level0`. Include the one-tile
context ring around core tissue tiles. `vision.detector.tiles.write_rgb_tiles`
constructs this format using native-slide windows and a foreground mask, as
used by `vision.detect`; the label-region mask and tissue foreground gate serve
different purposes.

## Recall, localisation and false positives

The original evaluator is callable and has a standard-library self-test:

```sh
python -m vision.detector.evaluate --self-test
python -m vision.detector.evaluate --predictions val-predictions.jsonl --boxes val-boxes.jsonl --regions complete-regions.json --split frozen-split.json --subset val --out validation.json
python -m vision.detector.evaluate --predictions test-predictions.jsonl --truth test-human-truth.jsonl --regions complete-regions.json --split frozen-split.json --subset test --thresholds validation.json --out audit.json
```

Predictions add `score` to the centre-format box schema. Regions are keyed by
slide; validation uses the `merged` complete region and test uses `human`.
Stain/scanner strata may be supplied in split metadata. Matching is descending
score, greedy one-to-one, at IoU 0.1 and 0.5; AP, recall, precision, FROC and FP per
eligible complete slide follow the frozen evaluator. Thresholds are selected on
validation and frozen for test, including negative complete slides in the FP
per-slide denominator. The test API refuses to choose its own threshold.
This CLI does not reproduce Appendix D's later grouped/bootstrap audit intervals.
Appendix D separates the original threshold-selection audit from a prospective
extension: never use the extension to retune the published operating point.

Count/adequacy analysis is a separate deterministic route in
[`experiments/counts`](../../experiments/counts/README.md). Counts use stricter
thresholds than the high-recall crop selection; they are omitted from the writer.

## Reader checkpoint and licensed-base compatibility

Pass the native `private-detector-fit/stage1.pt` directly to `vision.detect
--stage1`. The loader accepts both this native `{state_dict, config}` checkpoint
and the released flat tensor dictionary. Native configuration must match the
frozen e05 configuration; both paths use `torch.load(weights_only=True)` and
strict model state loading. Native `stage2.pt` likewise carries its e05 config.
A flat stage1 file has no configuration field: retain/check its release hash and
use it only with its associated recipe.

During **training**, `UNI2Verifier(pretrained=True)` requests
`hf-hub:MahmoodLab/UNI2-h` through timm. It uses the reader's Hugging Face
credentials and standard cache (`HF_HOME`/`HF_HUB_CACHE`), not a study machine
path or private cache. The reader must first accept UNI2-h access conditions,
authenticate locally, and acquire its model config and base weights into that
cache. Set `HF_HUB_OFFLINE=1` for an already complete cache; a missing/unaccepted
base must fail, never silently start from random initialization. Record the
resolved upstream revision and file hashes with your fit. The paper's retained
UNI2-h base revision is `d517a8dd47902dd7c308b3c36f63bce47e7b9a43` (see the
encoder provenance template); using another base is a different initialization.
During **inference**, the fully fitted stage2 checkpoint is loaded into the
local architecture with `pretrained=False`, so no licensed base download or
private study cache is consulted.
