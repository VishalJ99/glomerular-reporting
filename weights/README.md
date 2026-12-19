# Study-trained weights

[Download the study files on Hugging Face](https://huggingface.co/vj2212/glomerular-reporting/tree/main). No login is needed for these files. Obtain the [upstream models](UPSTREAM.md) separately for the parts of the pipeline you use.

From the root of a fresh clone, download and verify the files against the repository checksums before unpacking:

```sh
(
  set -e
  cd weights
  for file in detector-stage1.pt early-fusion-probe.tar.gz; do
    curl -fL "https://huggingface.co/vj2212/glomerular-reporting/resolve/main/$file" -o "$file"
  done
  shasum -a 256 -c SHA256SUMS
  tar -xzf early-fusion-probe.tar.gz
)
```

## Glomerulus detection

The actual study-trained first-stage detector is `detector-stage1.pt` (flat
tensor dictionary, no config/optimizer/case identifiers). Source and exported
hashes are in `manifest.json`. Stage 1 alone is not the paper's two-stage
pipeline. The licensed fitted UNI2-h verifier and upstream embedding backbones
are absent; reviewed boxes/crops are supported instead.

## Early-fusion probe

`probe/` contains **15 regenerated fitted models** (five folds × three stains),
normalisation moments, active columns, priors and pooling regimes, plus the
frozen schema. The original training discarded its fitted tensors. One approved
locked-recipe replay used the original software environment on an RTX6000 Ada
rather than the original RTX3090. These are recovered models, not identical
original fit states.

`thresholds_original.npz` retains the original development-frozen operating
point (all 100 archived copies verified identical); it is the default.
`thresholds_refit.npz` contains development-OOF cuts from the replay and is an
explicit optional preset. Neither was fitted or selected on test outcomes.
With original cuts, supported calls agree with the archived scores in 5,022 of
5,100 decisions (98.47%); replay cuts agree in 4,903/5,100 (96.14%). See
[`operating_points.json`](probe/operating_points.json) and [`recovery_verification.json`](probe/recovery_verification.json) for denominators and
continuous-score differences. No identical-paper-output claim is made.

All 15 restored checkpoints passed a single-biopsy round trip (352 crops,
three stains): maximum presence-probability difference 1.75e-5 from the replay
predictions (tolerance 1e-4). Every transferred file hash was checked on the
Mac mini. Per-file hashes are in `probe/manifest.json`.

On the paper's 73 distinct evaluable test biopsies, the regenerated probe agreed with the original final run on 2,008/2,044 supported lesion calls. Lesion micro-F1 was 0.749 for the regenerated weights and 0.746 for the archived final run. The 28-lesion macro-AUROCs were 0.847 and 0.845, respectively. These comparisons use the original development thresholds for binary decisions and exclude unknown reference labels when scoring.

### Quick CPU check

In a [probe environment](../INSTALL.md), use three synthetic embedding rows to exercise all 15 states. This checks that the files load, not the model’s accuracy. For actual slides, use the [vision guide](../vision/README.md).

```sh
mkdir -p runs
python - <<'PYTHON'
import numpy as np
np.savez('runs/smoke.npz', conchz=np.zeros((3,768)), glopath=np.zeros((3,768)), conch=np.zeros((3,512)), stain=np.arange(3))
PYTHON
python -m vision.predict --embeddings runs/smoke.npz --models weights/probe --device cpu --output runs/predictions.npz
```

The output includes `presence` and `thresholds` of shape `(1, 234)`. Use [the schema](probe/schema.json) to interpret columns.

## Other fits and baselines

- **Blinded draft study.** The earlier fit used to generate the drafts is distinct from the final recognition run. Its [development thresholds](../reporting/reviewer_dev_thresholds.json) survive, but changing thresholds cannot reconstruct the unsaved fit.
- **Probe comparisons.** The [training code](../experiments/probes/train.py) saved out-of-fold predictions, cutoffs and fit details rather than reusable model tensors. [Recipes and configuration IDs](../experiments/registry.json) support fitting on your own data. Individual case outputs are not weights and are not shared.
- **Zero-shot and language models.** The [zero-shot](../experiments/zeroshot/), [vision-language](../experiments/visual_benchmark/), [mapper](../experiments/mapper_comparison/) and [writer](../reporting/) paths use external models. They do not add fine-tuned foundation-model weights. The zero-shot writer arm uses a fixed 0.5 cutoff; the [calibration code](../experiments/zeroshot/pooling.py) also supports fold-specific comparisons.
