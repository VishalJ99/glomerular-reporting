# Visual benchmark

This is an executable, portable counterpart of the paper's visual inference workflows. It shares the released `experiments.vlm` prompts and strict validators. It does not include private crop inventories, patient splits, model outputs or accounts.

Both arms accept the same multi-stain glomerulus crops:

- `direct`: the model writes a native paragraph using the minimal clinical prompt. When chunks are used, their paragraphs are concatenated with chunk labels; no new synthesis model is introduced.
- `ontology`: one presence question per supported lesion, followed by attribute questions only when that lesion is positive. Chunk results use the original aggregator: any-positive presence, maximum confidence, crop-count-weighted amount-bin midpoints, maximum attribute-value confidence, and canonicalized evidence IDs. Ontology predictions are structured outputs; the study's separately released writer produces the ontology arm's prose.

From the repository root, install Pillow, then run:

```sh
python -m experiments.visual_benchmark.make_synthetic experiments/visual_benchmark/example.local
python -m experiments.visual_benchmark.cli experiments/visual_benchmark/example.local/input.json --recipe sol --chunk-max-crops 4 --output experiments/visual_benchmark/example.local/plan.json
python -m experiments.visual_benchmark.cli experiments/visual_benchmark/example.local/input.json --recipe gemma --arm ontology --keys experiments/visual_benchmark/example.local/keys.json --chunk-max-crops 4 --replay experiments/visual_benchmark/example.local/ontology_replay.json --output experiments/visual_benchmark/example.local/replay.json
python -m unittest discover -s experiments/visual_benchmark/tests -v
```

The default CLI **only builds a plan**. `--replay` consumes supplied answer strings without inference. `--run --api-url http://127.0.0.1:8000/v1 --model your-served-model` explicitly invokes a locally served model. `--api-format openrouter --key-env YOUR_KEY_VARIABLE` enables the supplied endpoint's ZDR-required API contract. For Opus use `--recipe opus --api-format anthropic --api-url https://api.anthropic.com/v1 --key-env YOUR_KEY_VARIABLE`; the source direct request uses adaptive thinking, medium effort and 10,240 output tokens. The operator must have authorization for their data and endpoint. No inference was performed in release verification.

Input JSON is `{"crops":{"HE":[{"file":"relative-or-absolute-image.png","slide":"caller-slide-group"}],"PAS":[],"Jones":[]}}`. Each file is a glomerulus crop; slide groups drive deterministic stain/slide-stratified ordering and are caller supplied. Basenames must be unique within a stain. These are schema fields, not study IDs. `input.schema.json` validates this form. A `--keys` file is a list of supported lesion keys and `lesion|attribute|value` keys; default `supported_keys.json` holds the study's 28 supported lesions plus 23 supported attribute values. It contains names only, with no patient support records. `make_synthetic` writes geometric coloured rectangles and invented responses, never tissue or clinical results.

## Method coverage

`payload.py` selects actual frontier JPEG encoding, single/2×2 visual-prefix construction, payload limits, stain/slide-stratified round-robin chunk planner and canonical evidence handling. `opus_payload.py` selects the actual direct-Anthropic planner and message bytes; normal Opus planning uses those native payload-byte limits. `local_payload.py` adapts the original local protocol's 448-pixel JPEG quality-85 rendering, 4-pixel grid gaps and single/2×2/3×3 prefixes to explicit caller crop files. `aggregate.py` retains the original chunk combination. Provenance and source SHA-256 hashes are in `provenance.json`.

`presets.json` records the paper's five model/arm pairs: GPT-6.2-sol, Opus 5.5, Gemma 4 26B, MedGemma 2 26B and Qwen3.5 35B. Local presets use Gemma 2×2 grids, MedGemma 3×3 grids and Qwen individual crops, with reasoning disabled, seed zero and temperature zero. Checkpoint/quantization registry and server argument builder are shared in `experiments.vlm.models`. The Neon preset is retained as an earlier frontier protocol option; it is not one of the paper's final five visual models.

Local limits in this portable runner are explicit approximations, **not the study's processor-token/context-fit audit**. The original local runs used frozen engine manifests, measured tokenizer/image-processor contexts, capacity gates and saved chunk assignments. Those private artifacts are not fabricated here. `--chunk-max-crops` explicitly controls crop partitions using the study's stratified ordering; a deployed model's context fit must be verified with its own processor. Historical local chunk receipts and the later PER-708 native single-pass regeneration are different evidence paths; this portable runner does not claim that rerunning a model reconstructs either set of historical outputs. It preserves the native-versus-ontology distinction and emits the actual chosen chunk geometry.

New integration code supplies a compact CLI and non-streamed explicit transport. Personal CLI login, private crop ownership/allowlists, spend gates, prefix-cache warmup/acceptance, provider failover, scheduler orchestration and retry loops are omitted. Their absence means a successful run demonstrates model inference, not original cost, runtime, cache-hit acceptance or a reproduction of the paper's scores. Saved cohort outputs and private audit receipt chains remain required to reproduce numerical results exactly. An intentionally forced `--chunk-max-crops` geometry is a caller override, not a historical run claim.

## Verification

Three offline tests exercise all six visual layout recipes, complete chunk coverage, payload construction, direct-paragraph concatenation, strict ontology parsing, the source chunk aggregator and malformed-response rejection. CLI planning and ontology replay are additionally executed on the supplied geometric generator. No model calls, GPU jobs or report uploads are needed.

The appendix's open-weight report-mapper comparison is conditional on identical upstream extracted statements. The mapping lane's local backend makes user-data inference runnable, but repeating raw-report extraction with each model would change that comparison. This visual lane therefore does not claim a reproduced appendix mapper experiment or introduce a confounded comparison driver.
