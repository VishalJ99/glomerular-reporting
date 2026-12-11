# Report mapping

This portable lane implements the paper's report → light-microscopy blocks → glomerular statements → frozen ontology mapping → flagged-item resolution → glomerulus groups → contradiction resolution → deterministic targets → biopsy labels. It uses the 75-node frozen vocabulary (74 non-root lesions, 66 attributes, 160 attribute values). No archive reports, IDs, case splits or reference annotations are included.

From the repository root, with Python 3.10+ and `jsonschema` installed:

```sh
python -m unittest discover -s mapping/tests -v
python -c 'from mapping.probe_labels import selftest; selftest()'
python -m mapping.pipeline mapping/examples/report.txt --replay mapping/examples/replay.json --output mapping/examples/result.local.json
python -m mapping.matrix mapping/examples/targets.jsonl --output mapping/examples/matrix.local.json
```

The supplied case and replay answers are invented; replay tests code plumbing, not clinical extraction accuracy. The full local adapter is usable with a running OpenAI-compatible inference server that supports strict JSON schemas:

```sh
export MAPPING_LOCAL_URL=http://127.0.0.1:8000/v1
export MAPPING_MODEL=your-served-model-id
python -m mapping.pipeline your-report.txt --backend mapping.local_backend:call --references your-reference-directory --output your-private-result.json
```

The adapter only accepts loopback addresses. `MAPPING_MODEL_SMALL` and `MAPPING_MODEL_LARGE` optionally select different local models for extraction/mapping/grouping and flagged resolution. `MAPPING_LOCAL_TOKEN` is optional server authentication. An alternative consented transport can implement `call(stage, system, user, schema)` and be passed as `--backend module:function`. The original operational mapper used Haiku 5.5 with Opus 5.5 on flagged items; running other models is a method change, not exact recovery of the paper's outputs. No model was invoked during release verification. Parsed responses are validated with the released schemas; malformed/refused/truncated calls stop rather than producing negative labels.

**Reference dependency:** the flagged resolver historically appended RPS, KBC and Banff tables. Those third-party excerpts are not redistributed here. Supply `rps.md`, `kbc.md`, `banff.md` under `--references` using appropriately licensed copies matching the study. If flags need resolution and references are missing, the run stops explicitly. Without those inputs the historical full prompt cannot be reconstructed. The archived discovery findings prompt is included as `prompts/pass1_structure_report.md`; its reference sections additionally require `kbc_diseases.md`. Discovery findings were used to build the vocabulary, while frozen inference maps the extracted statements directly; the portable inference does not rerun vocabulary discovery.

**Data handling:** results and traces contain the supplied report evidence and complete prompts. Keep real runs in a governed private location. Do not commit them. Local model hosting does not itself establish the operator's permissions to process clinical data.

## Output contracts

`pipeline` writes `targets` (groups, findings, cleared/flagged decisions and consistency count), `probe_labels` (N, labels, partitions, rule version, diagnostics), full request/parsed-answer `trace`, residual off-scale values and resolver errors. Group-target fields preserve the source names: `presence` is `present`, `absent` or `not assessable`; `values` entries include `attribute`, `value`, `assumed`; `from` records mapper, Opus check, contradiction resolver, tree inference or not mentioned.

`matrix` consumes JSONL group target objects. It writes the complete label dictionary for each row and ordered matrices with sorted `keys`. Presence is 1 (present), 0 (absent), or JSON null (unknown). Ordered amount bounds use integer indices into `[None, Few, Some, Many, All]`; **the string None is a bin, whereas JSON null is an unknown presence mask**. Keys are lesion names or `lesion|attribute|value`. The complete freeze has 235 columns including the root; reported lesion metrics exclude the root, and supervised supported-target subsets must come from the study's separate locked support selection. This converter does not claim to reproduce unavailable patient splits or fitted probe weights.

## Deterministic choices retained

A1 is disabled: unstated grades remain unknown. A3 propagates positive children up and unqualified absent parents down within groups. A2 assigns other unmentioned lesions absent when glomeruli were sampled; unnamed subtypes and related uncertain ancestors remain unknown beneath an unspecified positive parent. No sampled glomeruli prevents silence-based negatives. Root normality in a group with specific positive subgroups is moved to the remainder before model contradiction resolution.

`probe_labels.py` retains the study's `ranges-2026-11-30` rules, numeric/qualitative counts, group inheritance/disjointness, independent-group sum assumption, score constraints and value-key unknown masks. Few is (0,25%], Some is (25%,50%), Many is [50%,100%), All is 100%; zero is None. Banff score denominators differ from the all-sampled-glomeruli label denominator; the source did not correct this and neither does this release. Inconsistent residuals and unmapped words are returned, not silently repaired.

## Provenance and sanitization

`PROVENANCE.json` gives relative private-source locations, hashes and the export transformation. Scientific functions were selected from source using Python AST; their logic is retained, while private data-loading CLIs and personal model routes were removed. The portable orchestration/CLI is new integration code. All lesion definitions, attributes, scale values, parent links, short clinical synonyms and coding notes are retained. Raw recorded-value examples, report evidence, internal provenance/rationale and private routes are excluded.

Section/block prompts were recovered from stored run system strings, which differ from the current splitter source. A stock IF example in the stored block prompt overlapped corpus wording; it was replaced with an explicitly synthetic processing sentence. This prompt change is disclosed and means public raw-report extraction is not byte-identical to the historical prompt. No report-level few-shot exemplars were fabricated as scientific assets or silently substituted. Full private input reports and stored model outputs remain unavailable, so synthetic passing checks do not reproduce published metrics.

`schemas/` contains the statement, mapper and flagged-resolver schemas, plus one-finding instances of the dynamic group and contradiction schemas. Generate per-case finding-ID enums with `map_groups.schema(n)` and `resolve_contradictions.schema(ontology, ids)`. `examples/expected.json` records the synthetic case's expected N, label width and global-sclerosis label. The row order in the matrix is the input JSONL order; no clinical or archive identifiers are introduced.

## Historical model backend

`mapping.study_backend:call` is an optional concrete transport for the frozen
Haiku/Opus mapping stages. It adapts the original `tools/discovery/llm.py` Claude
subscription command. Routing is explicit, never automatic:

| Stage | Claude model | Effort | Output cap |
|---|---|---|---:|
| mapper, groups | claude-haiku-5-5 | xhigh | 64000 |
| lacking, contradictions | claude-opus-5-5 | high | 32000 |

For already extracted LM text and immutable statements, use the frozen inference
path directly. `statements.json` is a JSON list of verbatim statement strings:

```sh
mkdir -p runs/runtime
MAPPING_STUDY_ROUTE=claude_p MAPPING_STUDY_TMPDIR="$PWD/runs/runtime" \
python -m mapping.pipeline your-lm.txt --statements statements.json \
  --backend mapping.study_backend:call --references your-reference-directory \
  --output runs/mapped.json
```

This uses the caller's existing Claude CLI subscription login, disables tools,
MCP configuration, repository instructions, auto-memory and session persistence,
and passes the model/effort/schema explicitly. System-prompt files exist only in
a private temporary directory and are removed after the request. The subscription
route is **not ZDR**; it was separately authorised in the study. Do not substitute
it for a route that requires zero retention. No credentials are distributed.

For raw-report input, omit `--statements` and explicitly select reconstruction
settings for the early extraction stages, for example:

```sh
MAPPING_STUDY_ROUTE=claude_p MAPPING_STUDY_TMPDIR="$PWD/runs/runtime" \
MAPPING_EXTRACTION_MODEL=claude-haiku-5-5 MAPPING_EXTRACTION_EFFORT=low \
MAPPING_STATEMENTS_MODEL=claude-opus-5-5 MAPPING_STATEMENTS_EFFORT=medium \
python -m mapping.pipeline your-report.txt --backend mapping.study_backend:call \
  --references your-reference-directory --output runs/mapped.json
```

That early-stage configuration is reader-selected reconstruction, not a claim of
historical extraction equivalence: the original cut splitter used OpenRouter
Haiku5.5 with reasoning disabled, and historical extraction prompts differ as
noted above. The optional statements model/effort overrides the extraction model
for that stage only. Defaults for early-stage caps are 4000 for cuts and 64000 for
statements; `MAPPING_EXTRACTION_MAX_TOKENS`/`MAPPING_STATEMENTS_MAX_TOKENS` override
them explicitly. Frozen mapping/resolution roles retain the table settings.

An explicitly selected `MAPPING_STUDY_ROUTE=openrouter_zdr` instead uses the
caller-supplied `OPENROUTER_API_KEY`. Frozen reasoning stages use the OpenRouter
Messages API with effort and JSON schema, system-prefix caching, required
`zdr:true`, `data_collection:deny`, `require_parameters:true`, and
`allow_fallbacks:false`. Raw-cut reconstruction can select effort `off`, which
uses the historical chat-completions splitter payload with reasoning disabled.
There is no subscription/API/provider fallback. The public Messages adapter uses
nonstreaming responses, unlike the historical streaming SDK/receipt workflow;
this preserves request semantics, not exact operational billing/runtime replay.
No paid call is made unless this route is explicitly chosen and the pipeline run.

Transport errors are generic, provider bodies are discarded, and transport adds
no logs. The pipeline's requested output still contains private evidence and
prompts in its trace, as documented above. Tests mock both transports; they do
not establish a successful current provider call or subscription availability.

Live transport checks differed by host: the Mac CLI reported logged in but rejected
generation because its OAuth credential had expired. A separate Cradle subscription
successfully ran the full raw pipeline on the exact bundled invented example.
It returned N=4, 235 label keys, global sclerosis present with All/All involvement,
zero pipeline errors, and excluded IF from the extracted statements and mapper.
Matching replay/tests verify the same deterministic expectations.

The example explicitly states that the biopsy contains 4 glomeruli in total and
all 4 are affected. An earlier wording only counted affected glomeruli; its unknown
N in a prior live check was valid. `verification.json` distinguishes the successful
Cradle generation from the Mac credential block and from mocked transport tests.
