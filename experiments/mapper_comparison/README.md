# Open-weight mapper comparison

This is the PER-713 experiment: every candidate receives **identical, already
extracted** light-microscopy text and statements. It does not re-extract sections
or statements. The same model runs ontology mapping, flagged-item resolution,
grouping and contradiction resolution; deterministic target building follows.
Greedy requests disable thinking, use strict JSON schema, and cap output at
16,000 tokens for hosted 9B/397B and 8,000 for local 4B/35B. The study compared Qwen3.5 4B, 9B, 35B-A3B GPTQ-Int4 and 397B-A17B.
Model selection and hosting belong to the caller; model names are not permission
to download or invoke a provider.

```sh
python -m experiments.mapper_comparison --input experiments/mapper_comparison/examples/shared_statements.json --replay mapping/examples/replay.json --output output/comparator.json
```

Input is `{"lm_text":"caller-owned LM text","statements":["verbatim statement"]}`.
Replays use the mapping package's parsed stage answers (`mapper`, `lacking`,
`groups`, `contradictions`), with lists for repeated stage calls. For actual
execution replace `--replay` with `--model SERVED_MODEL --endpoint EXPLICIT_V1_URL`;
`MAPPER_API_KEY` supplies optional authentication. OpenRouter requests require
ZDR/data collection denial. Flagged resolution needs caller-supplied licensed
reference tables through `--references`, exactly as documented by `mapping/`.

`scoring.reviewed_report_metrics(ids, verdicts, reports, predictions)` preserves
the executed audit eligibility, multiset finding-thread recovery, direct lesion
PRF, missing-output handling and exact audited N endpoints. Supply your own frozen
review findings and audit ratings; none are bundled. This scores accepted audited
mappings and cannot measure raw-report extraction completeness. The accepted
frozen baseline is selected by the audit and therefore has reference-selection
bias. Thread recovery does not penalise extra predictions; direct lesion PRF does.
Inference schemas and prompt composition are reused from `mapping/`, without
changing its raw-report workflow. Private response stores and resume logs are
excluded. The portable transport/orchestration is new integration code.
