# One biopsy to a report

Run the standard-library wrapper from the repository root. It chains the actual released detector (when needed), winning three-encoder embedding, fitted probe and pinned local writer CLIs. It downloads nothing. Install the separate environments in `INSTALL.md`, stage your permitted encoders and writer, and use the release's recovered `weights/probe` bundle, or supply your own complete fitted bundle containing `schema.json`, `thresholds_original.npz` (default) or `thresholds_refit.npz` and all 15 `fold{0..4}-stain{0..2}.{pt,json}` states/metadata pairs. The wrapper uses that bundle's actual schema for the writer. `--thresholds refit` explicitly switches to the recovered-fit development cuts; the default `original` retains the published development cuts.

For reviewed glomerulus boxes or prepared crops:

```sh
python biopsy_to_report.py --input biopsy.json --output output/biopsy --models-lock encoders.local.json --probe-models weights/probe --encoders-python /path/to/encoder-env/bin/python --probe-python /path/to/probe-env/bin/python --writer-python /path/to/writer-env/bin/python --writer-model /path/to/staged-Qwen3.5-4B
```

`biopsy.json` is either `{"slides":[{"path":"slide.svs","stain":"PAS","boxes":[[100,200,400,500]]}]}` or `{"crops":[{"path":"glomerulus.png","stain":"PAS"}]}`. Paths inside the manifest resolve relative to the manifest. Stains are exactly `H&E`, `PAS` and `Jones`. Boxes use native level-zero coordinates. Prepared crops must already use the study's physical field of view; `vision.embed` constructs it from WSI boxes using the original model transforms.

For raw WSIs, omit `boxes` and give each slide a foreground source:

```json
{"slides":[{"path":"slide.svs","stain":"PAS","tissue_mask":"mask.json"}]}
```

Use `"foreground_grid":"native-foreground.npz"` instead of `tissue_mask` for the original native grid; `vision.detect` applies its released converter. A mask uses the original 512-pixel level-zero cell convention: `{"rule":{"cell_px_l0":512},"checked_regions":[{"cells":[[0,0],[0,1]]}]}`. Then run the same command with these extra options:

```sh
--licensed-stage2 /path/to/permissioned-trained-verifier.pt --detector-python /path/to/detector-env/bin/python
```

Stage 1 defaults to the [downloaded](../weights/README.md) `weights/detector-stage1.pt`; override it with `--stage1`. Stage 2 must be the trained permissioned UNI2-h verifier, including the matching frozen e05 configuration. The supplied classifier head is not the complete verifier. Combining it with the original base model does not restore the fitted backbone. OpenSlide/iSyntax dependencies and the foreground grid requirements are described in `INSTALL.md` and `vision/README.md`.

`--full-slide` explicitly scans all native cells and removes the mask/grid requirement. This is the released slower **ungated route**, distinct from the study foreground-gated workflow; the wrapper records the choice. Do not combine raw slides and reviewed inputs in one run.

Devices default to CUDA for detector/encoders/writer and CPU for the probe. Set `--detector-device`, `--encoders-device`, `--probe-device` and `--writer-device` separately; the corresponding `--*-python` options select separate interpreters. Omitted interpreter options use the interpreter running the wrapper. `--prompt-only` stops at the writer prompt and never emits `report.txt`.

A fresh caller-provided output directory contains normalized input, optional detected boxes, embeddings, probabilities, `writer.json`, per-stage logs and `run.json` with exact commands/status. A completed generation additionally writes `report.txt`. Empty inputs, invalid boxes, failed commands, zero detected/reviewed crops, and empty/invalid writer prose stop before a final report. **Zero crops means unevaluable; it never becomes a negative biopsy label.** Outputs contain caller paths and potentially clinical content; keep real runs in your governed storage. Nonempty text that reaches the writer token cap is retained as in the research writer; the flag remains in `writer.json` and `run.json`. Existing run artifacts are not overwritten.

This wrapper makes the command chain usable; it does not supply missing fitted models or establish clinical performance. `python -m unittest vision.test_biopsy_command_contract -v` checks contracts using invented manifests and stubs for all expensive commands. It is not model inference. No checkpoint or clinical image is loaded in that test.

## Repeat the actual synthetic WSI smoke

The [fixture generator](examples/make_synthetic_wsi.py) creates three geometric 512px tiled Aperio-style slides with MPP=0.5 and reviewed boxes. It contains no tissue or clinical data and ships no TIFF assets. With `requirements/encoders-smoke-tested.txt` installed, create a new fixture directory:

```sh
python vision/examples/make_synthetic_wsi.py --output output/synthetic-slides --verify
```

Then run the first wrapper command above with `--input output/synthetic-slides/input.json`, a fresh `--output`, your staged model paths, and `--encoders-device cpu --probe-device cpu --writer-device cpu` to match the tested CPU route. The encoder environment uses Python 3.12; the probe and writer use separate Python 3.11 environments from `INSTALL.md`.

[The actual smoke receipt](examples/smoke_verification.json) records a successful Cradle CPU run: real OpenSlide reading/cropping to 453px crops; all three frozen encoders; all five folds across three stains; and actual pinned Qwen generation (44 tokens, no token cap). All embedding/probability arrays were finite. Regenerated fixtures matched all three original smoke TIFFs byte-for-byte. This verifies integration and model loading on synthetic geometry; it does not establish clinical accuracy or exercise the raw detector/verifier route.
