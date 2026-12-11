# Study-trained weights

From the repository root, download the two assets from the study release and verify their SHA-256 digests. During private review, authenticate with a GitHub account that can access the release.

```sh
gh release download v0.1.0 --repo VishalJ99/glomerular-reporting \
  --pattern detector-stage1.pt --pattern early-fusion-probe.tar.gz --dir weights
(cd weights && shasum -a 256 -c SHA256SUMS)
tar -xzf weights/early-fusion-probe.tar.gz -C weights
```

The `probe/` directory holds the 15 fitted stain-specific states, calibration arrays and ordered target schema. [Upstream model terms](UPSTREAM.md)

The actual study-trained first-stage detector is `detector-stage1.pt` (flat
tensor dictionary, no config/optimizer/case identifiers). Source and exported
hashes are in `manifest.json`. Stage 1 alone is not the paper's two-stage
pipeline. The licensed fitted UNI2-h verifier and upstream embedding backbones
are absent; reviewed boxes/crops are supported instead.

`probe/` contains **15 recovered fitted models** (five folds × three stains),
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
