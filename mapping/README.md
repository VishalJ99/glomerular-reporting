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
