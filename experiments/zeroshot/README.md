# Zero-shot image/text matching

The four study text towers are **CONCH, CONCH-Z, MUSK and KEEP**. `models_vl.py` retains their author tokenizers, text encoders and image-readout projections. It loads only caller-staged, hash-checked checkpoints through the shared eight-encoder loader. It does not substitute a generic CLIP backbone or download any model.

Start with `INSTALL.md` and a private local copy of `vision/encoders.all.template.json`. Prepare the same input form used by `vision.embed`: either crop images already constructed with the study physical field of view, or original WSI paths plus reviewed level-zero boxes. Per-model transforms are applied by `vision.embedding.models`; WSI boxes use the original physical crop builder in `vision.embedding.crops`.

```sh
python -m experiments.zeroshot.encode --ontology ontology/ontology_freeze_v1.json --schema your-schema.json --config experiments/zeroshot/configs/z00_conch.json --models-lock your-local-lock.json --input your-crops.json --metadata your-aligned-labels.npz --output output/conch
python -m experiments.zeroshot.run --ontology ontology/ontology_freeze_v1.json --schema your-schema.json --config experiments/zeroshot/configs/z00_conch.json --arrays output/conch/matching.npz --model-metadata output/conch/model.json --output output/conch-scores
```

Use `z00_conchz.json`, `z00_musk.json` or `z00_keep.json` for the other author baselines. Replace `--input` with `--features original-readout.npy` to reuse original encoder features: CONCH projected 512-D, CONCH-Z features 768-D, MUSK multiscale 2048-D or KEEP image 768-D. Input rows must align exactly with the metadata NPZ: crop-level `biopsy_idx`, `stain_id` and `det_score`, plus biopsy-level `folds` and `presence`. This is a development OOF scoring interface; supplied folds and masked labels must follow the caller's intended split. No private cohort manifest is bundled or inferred.

Projection follows the study: CONCH uses its author contrastive projected readout; CONCH-Z calls `project_image_features`; MUSK selects the first 1024 multiscale channels and applies `vision_head`; KEEP normalizes its author image embedding. Text vectors and projected image vectors must be finite, dimensionally correct and unit-normalized. `model.json` records the actual frozen logit multiplier. CONCH/CONCH-Z/KEEP use learned `exp(logit_scale)`; **MUSK uses the author multiplier 100**, recording its learned multiplier separately. This multiplier is not an inverse temperature. The scorer validates matching encoder and prompt-plan digest before accepting the metadata.

Existing `pooling.py` preserves positive/negative prompt contrasts (`softmax2` and other source recipe modes), prompt ensembling, stain/biopsy pooling and fold-fit calibration. Pure zero-shot decisions use 0.5; calibrated OOF outputs are a separate analysis. The supplied recipe controls which is used. `z07`, `z41` and `z56` are included alongside the four author baselines and other saved source configurations.

## Historical search recovery

`historical_run_hashes.json` records the exact config SHA-256 and available author-temperature metadata for all **100** historical run directories. A bounded read-only search of all Git blobs ≤4096 bytes recovered **67 exact config byte sequences**, now in `configs/recovered/`; `config_recovery.json` records Git blob identities and matching SHA-256. The original source branch also supplies ten named recipe files. Recovered files are matched against raw file hashes used by the original runner, not reconstructed from result scores.

**33 exploratory configs were not recovered** in this pass. Their historical hashes remain auditable, but a hash alone cannot regenerate their settings. Ninety-one referenced historical reproduction paths no longer existed at the time of the read-only check. No unknown recipe was fabricated. Scientific claim coverage should distinguish the released core recipes from the incompletely recoverable exploratory search.

## Verification

`test_models_vl.py` checks all four image projection paths with fake encoder heads and real Torch arithmetic, correct dimensions, unit normalization and the learned-versus-fixed MUSK scale distinction. All three tests passed on Cradle CPU with Python 3.11.18, Torch 2.15.0 and NumPy 2.4.6. Lightweight Mac tests passed the two non-Torch cases and explicitly skipped the projection case. No checkpoint was downloaded or loaded, so author checkpoint parity and actual tokenizer execution remain unverified in release preparation. The original projection source's frozen-array parity audit required private arrays and is not claimed here.
