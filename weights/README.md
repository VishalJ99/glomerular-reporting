# Study-trained weights

[Download the study files on Hugging Face](https://huggingface.co/vj2212/glomerular-reporting/tree/main). No login is needed for these files. Obtain the [upstream models](UPSTREAM.md) separately for the parts of the pipeline you use.

From the root of a fresh clone, download and verify the files against the repository checksums before unpacking:

```sh
(
  set -e
  cd weights
  while read -r checksum file; do
    curl -fL "https://huggingface.co/vj2212/glomerular-reporting/resolve/main/$file" -o "$file"
  done < SHA256SUMS
  shasum -a 256 -c SHA256SUMS
  tar -xzf early-fusion-probe.tar.gz
)
```

## Foreground gate

`foreground-general.npz` contains the fitted logistic classifier used to select tissue, without a pickled estimator or the [DINOv3 ViT-S/16 backbone](UPSTREAM.md).

To prepare features as in the study:

1. Read non-overlapping 512 × 512 RGB cells at level zero, stride 512. Clip at the bottom/right edges without padding. Do not normalize physical resolution or pre-resize.
2. With `DINOv3ViTImageProcessorFast` (processor revision `114c1379950215c8b35dfcd4e90a5c251dde0d32`), resize directly to 224 × 224 using bilinear interpolation, no center crop. Rescale by 1/255; normalize with RGB mean (0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225).
3. Use FP32 model weights in evaluation mode with CUDA FP16 autocast. Take `last_hidden_state[:, 0]` (384-dimensional CLS token), cast to float32 and do not L2-normalize.

Given that feature matrix (one row per evaluated cell), compute foreground probabilities with:

```python
import numpy as np
from scipy.special import expit

def foreground_probability(X):
    with np.load("weights/foreground-general.npz", allow_pickle=False) as w:
        z = (X - w["mean"].astype(X.dtype)) / w["scale"].astype(X.dtype)
        return expit(z @ w["coef"] + w["intercept"][0])
```

The classifier accepts float32 or float64 inputs. Only the general channel was used, not the auxiliary SV40 or blur channels. Place probabilities back on the native grid, keeping unevaluated cells masked. [The original grid conversion](../vision/README.md) thresholds evaluated cells at ≥0.5, then applies closing, hole filling and dilation. These coefficients do not include a slide reader or feature extractor.

## Glomerulus detection

**Stage 1:** `detector-stage1.pt` is a flat tensor-only export of the fitted ConvNeXt-FPN. [Source and export hashes](manifest.json) identify the original and released files. Load with `torch.load(..., map_location="cpu", weights_only=True)`. Stage 1 proposes boxes; it is not the full detector.

**Stage 2:** `detector-stage2-head.safetensors` contains only the six tensors in our [classifier head](../vision/detector/train.py), not UNI2-h parameters or deltas. To load and test it independently with PyTorch and Safetensors:

```python
import torch
from torch import nn
from safetensors.torch import load_file

state = load_file("weights/detector-stage2-head.safetensors")
head = nn.Sequential(nn.LayerNorm(3072), nn.Dropout(0.2), nn.Linear(3072, 256),
                     nn.GELU(), nn.Linear(256, 1))
head.load_state_dict({k.removeprefix("head."): v for k, v in state.items()}, strict=True)
head.eval()
with torch.inference_mode():
    logits = head(torch.zeros(1, 3072))  # synthetic input; shape (1, 1)
```

The input concatenates the fitted verifier’s class token with its mean spatial token, excluding prefix tokens from the mean. The verifier was **not frozen**: compared with the original UNI2-h base, 58 of 343 backbone tensors changed (blocks 20–23 and the final normalization). The [Mahmood Lab terms](UPSTREAM.md) prevent redistribution of that backbone without permission. **Do not pass this head to `--licensed-stage2`** or treat it with the base encoder as the study model. Use an independently authorized fitted verifier, [train your own](../vision/detector/TRAINING.md), or start with [reviewed boxes or crops](../vision/README.md).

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

### Blinded draft study

The earlier fit used to generate the drafts is distinct from the final recognition run. Its [development thresholds](../reporting/reviewer_dev_thresholds.json) survive, but changing thresholds cannot reconstruct the unsaved fit.
