# Glomerular reporting in kidney transplant biopsies

Research code for *Benchmarking Foundation Models for Ontology-Guided Glomerular Reporting in Kidney Transplant Biopsies*.

The study maps the light-microscopy glomerular findings in a biopsy report onto a frozen ontology. In the image experiments, a detector locates glomeruli across H&E, PAS and Jones sections. Frozen encoders represent each crop, a probe predicts biopsy-level findings, and a local language model writes a glomerular paragraph from those findings. This is a benchmark for draft generation. A renal pathologist reviewed the study drafts, and most required substantial editing.

## Choose an entry point

| Starting material | Task | Guide |
| --- | --- | --- |
| Clinical report text | Extract the light-microscopy findings and map them to biopsy-level targets | [Report mapping](mapping/) |
| An ontology term or target key | Inspect lesion definitions, parent relations, attribute values and target construction | [Ontology](ontology/) |
| Multi-stain biopsy slides or reviewed crops | Detect and embed glomeruli, then predict structured findings | [Vision pipeline](vision/) |
| Predicted glomerular findings | Generate a glomerular paragraph using the study writer | [Report writer](reporting/) |
| A cohort with patient and scanner information | Rebuild grouped splits on your own data | [Data splitting](splits/) |
| Labelled biopsy features or model predictions | Train and compare probes, zero-shot and VLM baselines, or score reports | [Experiments](experiments/) |

The experiment guides cover [zero-shot matching](experiments/zeroshot/README.md), [visual language models](experiments/visual_benchmark/README.md), the [open-weight report-mapper comparison](experiments/mapper_comparison/README.md), [glomerulus counting and adequacy](experiments/counts/README.md), and the [blinded reader study](experiments/reader_study/README.md).

## Data access

The clinical dataset is outside this software release. A separate paper covers part of the dataset. Requests for access to source reports or whole-slide images must go through the relevant institution and are subject to its governance and approval. The repository contains synthetic examples.

## Software, ontology and model terms

The project-authored software is available under the [MIT licence](LICENSE). The team-authored ontology is available under [CC BY 4.0](ontology/LICENSE.txt). Credit the paper and its authors when reusing the ontology, and indicate any changes. For the terms that apply to study checkpoints and external encoders, see [Weights](weights/) and [upstream model terms](weights/UPSTREAM.md). These grants cover the indicated software and ontology only.

[Installation instructions](INSTALL.md) cover the mapping, image and report-writing environments.

The [29 supplementary appendix tables](supplementary_appendix_tables.json) contain aggregate study results. The frozen ontology contains 74 lesions, 66 attributes and 160 values. [Ontology definitions and target order](ontology/README.md) · [Reproduction and verification](reproduction.txt)

## Try the report mapper

From a clone, install `jsonschema` in a Python 3.11 environment and run the invented example:

```sh
mkdir -p runs
python -m mapping.pipeline mapping/examples/report.txt \
  --replay mapping/examples/replay.json --output runs/mapped.json
python -m mapping.matrix mapping/examples/targets.jsonl --output runs/targets.json
```

The replay uses saved synthetic model answers so you can inspect the resulting labels offline. The [mapping guide](mapping/README.md) gives the command for a live inference backend and explains when the flagged-item resolver needs reference tables.

## Write a paragraph

With the upstream Qwen snapshot cached locally, turn supplied findings into a writer input, then generate a paragraph:

```sh
python -m reporting --findings reporting/examples/synthetic_findings.json \
  --prompt-only --output runs/prompt.json
python -m reporting --findings reporting/examples/synthetic_findings.json \
  --generate --model /path/to/Qwen3.5-4B --device cuda --output runs/paragraph.json
```

Read the generated text from `outputs[0].paragraph`. To start with a biopsy, use the [biopsy-to-report command](vision/biopsy_to_report.md). It takes a biopsy manifest and writes the findings, predictions and paragraph to a directory you choose. The full two-stage slide detector needs a separately authorised fitted UNI2-h verifier. Readers with their own reviewed boxes or prepared glomerular crops can start at embedding extraction. The complete reviewed-box command was exercised on three synthetic tiled slides with the real encoders, regenerated five-fold probe and pinned Qwen writer.
