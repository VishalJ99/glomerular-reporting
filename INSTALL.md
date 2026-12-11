# Installation and available checks

Use separate environments for historical image encoders and the tested Qwen writer: they use different Transformers generations. No installation command below downloads checkpoints, clinical data or study model outputs. Acquire permitted model weights/source packages separately under each model's terms, then stage them locally using the released hashes.

## Numerical, report-mapping and offline experiment tools

On Python 3.13, install the pinned CPU/synthetic environment:

```sh
python -m venv .venv-core
. .venv-core/bin/activate
python -m pip install -r requirements/core.txt
python -m pytest experiments/zeroshot/test_zeroshot.py experiments/zeroshot/test_models_vl.py reporting/test_reporting.py
python -m unittest discover -s mapping/tests -v
```

These package versions were installed and exercised on the Mac mini. The PyTorch projection check skips in this lightweight environment; it passed separately on Cradle with Python 3.11.18 / torch 2.15.0. Numerical tests and fake towers establish implementation checks, not parity with unavailable checkpoints or clinical outputs.

## Tested three-encoder WSI-to-report route

`requirements/encoders-smoke-tested.txt` pins the Python 3.12 encoder environment that actually read three synthetic tiled Aperio-style WSIs, constructed crops, and ran the three real winning encoders on Cradle CPU. Use it with the separate probe and writer interpreters in `vision/biopsy_to_report.md`; the complete wrapper then reloaded all 15 fitted fold/stain states and generated a real 44-token Qwen draft. The fixture generator and sanitized result receipt are in `vision/examples/`. This alternate tested stack uses torch 2.14/torchvision 0.29 with the original Transformers 4.57.6/timm 1.0.26; it does not claim all eight checkpoint parity.

## Image encoders and whole-slide readers

Use Python 3.11 in a separate environment and `requirements/encoders-historical.txt`. It pins packages recovered from the actual original encoder manifests: torch 2.9.0, torchvision 0.24.0, timm 1.0.26 and Transformers 4.57.6. Reader extras without recovered original pins are explicitly unpinned. Full installation/model loading of this historical environment was not repeated during release preparation.

OpenSlide's shared system library is required in addition to `openslide-python`: on macOS install `brew install openslide`; on Debian/Ubuntu install `libopenslide0` and the matching development package if your binding build needs it. Philips iSyntax additionally uses `pyisyntax>=0.1.7`, checked by the reader for correct physical metadata. Its package/native runtime must be installed for your platform. Prepared image crops require Pillow but do not need OpenSlide or iSyntax.

`vision/encoders.all.template.json` records all eight original staged configurations: UNI2-h, Virchow2, H-optimus-1, MUSK, CONCH, CONCH-Z, KEEP and GloPath. Replace only the `ENCODER_ROOT` placeholder with the directory containing your matching snapshots and pinned source checkouts, and save your private local lock. Do not replace hashes to conceal a checkpoint change. `vision.embedding.models` verifies staged files before model construction and uses the original per-model transforms, including the H-optimus full-field transform and GloPath affine normalization.

```sh
python -m vision.embed_all --input your-crops-or-slide-boxes.json --models-lock your-local-lock.json --encoders uni2h virchow2 hoptimus1 musk conch conchz keep glopath --output your-embeddings.npz
```

This exports every original readout as `encoder__readout` plus stain IDs, preserving crop order. It does not identify glomerular entities across serial sections. The existing `vision.embed` remains the three-backbone winning probe integration; `embed_all` exposes the complete eight-encoder panel. Source CONCH, MUSK and GloPath checkouts must match the `sources` hashes in the local lock; loading them is not replaced with a generic CLIP implementation.

## Zero-shot image and text adapters

See `experiments/zeroshot/README.md` for four-tower extraction and scoring commands. The four image/text models are CONCH, CONCH-Z, MUSK and KEEP; the other four image encoders have no study text tower and are used for probes. Learned `exp(logit_scale)` values are extracted from the staged models, while MUSK retains the author multiplier 100 (separately recording its learned value). The adapters preserve each author's tokenizer, image projection and normalization.

## Writer generation

Use the separate Python 3.11 environment in `requirements/writer-tested.txt`. Its installed versions were read from the Cradle environment that successfully ran the released pinned Qwen3.5-4B writer on CPU: torch 2.15.0, Transformers 5.22.1, Accelerate 1.15.0, Hugging Face Hub 2.4.0 and tokenizers 0.23.3. Model revision and decoding settings are in `reporting/README.md` and `reporting/presets.json`. `python -m reporting --help` exposes prompt-only and actual local-generation modes. No vLLM is required for this Transformers writer. GPU generation remains a separate verification.

## Detector/probe training and optional VLM serving

`requirements/vision-training.txt` lists the separate PyTorch numerical/training environment and image-reader extras. Torch 2.15.0 numerical tensor/export tests passed on CPU; training on new data, GPU kernels and detectors were not rerun during release preparation. CUDA-enabled Torch wheels and compatible drivers must be selected for the reader's system.

Visual benchmark payloads/replay need the core environment. Actual local VLM inference requires a separately installed server; the study recorded vLLM 0.34.0 / torch 2.14.0 / Transformers 5.22.2 with CUDA 13.0, which is distinct from both the image-encoder and writer environments. These recorded serving versions are not represented as newly tested release installation pins. Use the model configuration helpers in `experiments.vlm.models`, matching locally staged model revisions and context capacity checks.
