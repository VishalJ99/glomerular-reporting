`detector-stage1.pt` is the actual study-trained ConvNeXt-FPN proposal state,
exported as a flat tensor dictionary with no config, optimizer, paths or case
identifiers. Its source and exported hashes are in `manifest.json`.
It is only the first stage of the two-stage detector.

The fitted UNI2-h verifier and all upstream embedding backbones are absent.
Their terms and any necessary author permission must be satisfied separately.
A reviewed-box/crop path is provided in `vision/README.md`.

The original early-e32 fit discarded its model states after producing prediction
files. An approved recovery is underway; no prediction file is represented as
a fitted checkpoint. `probe/` will contain the recovered 15 states, numerical
normalisation and routing information, schema and OOF thresholds only once fit,
strict reload, prediction drift and privacy checks have completed.
