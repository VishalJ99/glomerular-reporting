# Vision pipeline

The winning paper arm concatenates **CONCH-Z (768), GloPath (768), CONCH v1
unprojected (512)** embeddings for each glomerulus, in that order. It applies
three stain-specific e32 probes with a shared 128-dimensional bottleneck,
endpoint-specific pooling, mean fusion across available stains, then averages
five development-fold models. Thresholds maximise development out-of-fold F1.
The writer restricts output to the supported 28 lesions and 23 attributes.

## Inference

Run from the release repository root, with dependencies installed in an isolated
environment. No entrypoint downloads gated weights or uses a hosted model.
Obtain each encoder through its official provider, accept its terms yourself,
and populate a copy of `encoders.template.json` with the local paths. Pinned
revisions, file hashes, released readouts and preprocessing are checked by the
encoder adapter. GloPath needs permission from its authors. No encoder weights
are redistributed here.

For glomerulus boxes you have reviewed:

```sh
python -m vision.embed --input reviewed-boxes.json --models-lock encoders.local.json --output embeddings.npz --device cuda
python -m vision.predict --embeddings embeddings.npz --models weights/probe --output predictions.npz --device cuda
```

`reviewed-boxes.json` has `slides`, each with `path`, `stain` (`H&E`, `PAS`, or
`Jones`), and `boxes` (`[x0,y0,x1,y1]`, native level-zero pixels). It may instead
have `crops`, each with `path` and `stain`; prepared crops must already have the
study physical field of view. WSI boxes are grown to at least 206 µm per side,
then a centred square of side `1.10 × max(width,height)` is read at 0.5 µm/pixel,
with white padding and the original nearest-finer-level Lanczos resampling.
The original model-specific released transform follows this crop operation.

To run the original two-stage detector, supply your **lawfully obtained trained
UNI2-h verifier checkpoint** and the original foreground mask:

```sh
python -m vision.detect --input slides-and-masks.json --stage1 weights/detector-stage1.pt --licensed-stage2 trained-stage2.pt --work private-work --output detected-boxes.json
python -m vision.embed --input detected-boxes.json --models-lock encoders.local.json --output embeddings.npz
```

For an archived native foreground grid, set each slide's `foreground_grid`
instead of `tissue_mask`. The converter accepts the original PER-545
`foreground_probability_maps.npz` (`slide_dimensions`, scalar
`grid_step_level0=512`, boolean `evaluated[rows,cols]`,
`probabilities[rows,cols,3]`), uses evaluated general-channel probabilities,
and applies the original threshold ≥0.5, 3×3 closing with padded borders,
hole filling and 3×3 dilation. It also accepts the original complete-grid
`fg` format with `slide_w`/`slide_h` or `slide_dimensions`.

```sh
python -m vision.foreground --grid foreground_probability_maps.npz --output mask.json
```

The original foreground scorer was a frozen DINOv3-small backbone plus trained
general/SV40/blur logistic probes (PER-545); its archived script SHA-256 is
`69e665570ee20b06f641d86f249348841b532f30a46c453b0f0dc262a186e612`.
This pipeline uses only the general channel. [Download the fitted general classifier](../weights/README.md#foreground-gate) and obtain DINOv3 separately. The SV40 and blur classifiers are not needed to convert a general probability grid.

Alternatively, `vision.detect --full-slide` scans every slide cell without a
gate; no mask or foreground model is required. This is an explicit ungated
alternative, not the paper operating point. It processes slide whitespace as
well as tissue, can change globally capped proposals, and its JPEG cache,
stitched heatmaps and GPU/RAM use grow with the entire slide area. Use a
machine with sufficient memory; large slides may exhaust memory. The kept
box thresholds and subsequent embedding/probe code are otherwise identical.

The detector uses the frozen ConvNeXt-FPN proposals, UNI2-h verification,
original TTA/fusion/NMS and stain thresholds **0.44 / 0.50 / 0.82**. The gated paper route requires its native probability grid or tissue
mask; the foreground classifier alone does not extract DINOv3 features. A mask has
`rule.cell_px_l0=512` and `checked_regions`, each with `[row,col]` `cells`.
Only the [classifier head](../weights/README.md#glomerulus-detection) is distributed for stage 2.
It does not contain the fitted UNI2-h backbone and cannot be used as `--licensed-stage2`.
**Stage 1 alone is not paper-equivalent.** Reviewed boxes are a supported
alternative input, with their different selection source stated explicitly.

`predict` writes one-row NPZ arrays `presence`, `thresholds`, `cumulative`, and
`anchors`; `weights/probe/schema.json` defines their columns. No identifier or
path enters this NPZ. Feed it and the schema to `reporting` using the
`best_probe` preset. Recovered released models default to `--thresholds original`:
the independently retained original development-frozen cuts, identical across
all 100 archived prediction rows. `--thresholds refit` selects cuts calibrated
on the recovered development OOF predictions. Both are provided and named in
`operating_points.json`; neither is fitted or selected using test outcomes.
Scores come from regenerated fitted states and may differ from the paper.
For your own newly trained models use `--thresholds refit`. An empty biopsy is rejected for explicit handling rather
than generating an unsupported normal report.

## Training and recovery

`probe/train.py`, `probe/models/` and `probe/configs/e32.json` preserve the winning
recipe at commit `c3e567244506ca6925c5aa2344754a75483b8237`. `probe/prepare.py`
contains only its original grouped inner-validation splitter, not dataset access
or download logic. The added `probe/export.py` persists final outer-refit states,
normalisation moments, active target indices, priors and pooling regimes as
tensor-only files; no optimizer or training examples are saved. Five folds ×
three stains produce 15 checkpoints. The only training change is this export
hook after selection and final refit; it does not consume random numbers.

Train on your own development inputs:

```sh
python -m vision.train --inputs your-dev-inputs --features features.json --output your-models --private-work private-fit
```

The prepared inputs are `dev_cv_5fold.json` (rows with `biopsy`, `fold` 0–4,
`group`, `scanner`, and development `split`), `targets.npz` (`presence`, `lo`,
`hi`, `anchors`; NaN means unknown), `schema.json`, and `crops_dev.parquet`
(`det_id`, `biopsy`, `stain`, `kept`, aligned row-for-row with each feature
array). `features.json` maps the three original readout basenames to your
aligned NumPy array paths. All five folds must keep patient/repeat groups
together. The original code chooses grouped inner validation and fits only
outer-train labels. `your-models` contains numeric-only states, schema,
OOF-calibrated `thresholds_refit.npz` and hashes; `private-fit` contains cohort metadata
and predictions and must remain private.

A recovered fit is **not the original discarded fitted state**. The original
fast GPU kernels were nondeterministic; aggregate and per-decision differences
must be reported in the recovered weight verification record. Do not substitute
old prediction NPZ files for models or claim bitwise paper reproduction.

## Checks and provenance

`source_provenance.json` records original source hashes. Changes to the detector
wrapper are packaging imports and an explicit local architecture when loading a
fully supplied verifier, avoiding a hub configuration download. WSI IO remains
windowed. `test_pipeline.py` checks tensor-only export, strict reload,
normalisation/forward parity, physical crop geometry and native foreground-grid
coverage/geometry on synthetic input. It ran on Cradle CPU using its
existing torch 2.15.0 environment; it does not establish CUDA, WSI, detector or
encoder parity. Actual recovery and round-trip evidence belongs beside the
weights, and unavailable upstream/verifier checks must remain explicit.

The ConvNeXt initializer is identified as Apache-2.0 by the [official model
card](https://huggingface.co/timm/convnext_base.fb_in22k_ft_in1k_384). Keep required
upstream notices with any downstream distribution. UNI2-h and the embedding
backbones have separate terms; no license for them is granted by this code.

Reader-owned **detector** fitting and partition-safe evaluation are documented in
[`detector/TRAINING.md`](detector/TRAINING.md); the CLI is `python -m vision.detector.fit`.
The frozen serial-section count/adequacy rule is in
[`experiments/counts`](../experiments/counts/README.md).

`vision.detect --stage1` accepts the released flat tensor state or the native
`{state_dict, config}` saved by detector fitting; native config must match e05.
Both use weights-only loading. Reader-owned licensed UNI2-h acquisition/cache
requirements for training are in `detector/TRAINING.md`.
