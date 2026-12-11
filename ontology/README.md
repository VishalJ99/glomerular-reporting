# Glomerular ontology

The frozen vocabulary describes light-microscopy findings in kidney transplant biopsies. It contains **74 reportable lesions**, a root named *Glomerular abnormality*, **66 lesion-specific attributes**, and **160 attribute values**. The 90 parent links encode “is a kind of”. A lesion can have several parents.

| File | What it contains |
| --- | --- |
| [ontology_freeze_v1.json](ontology_freeze_v1.json) | One record per node. Read `definition` and `coding_notes` for its meaning, `synonyms` for alternative names, and `parents` for links to broader lesions. Each attribute has a name, definition, type, unit and allowed values. |
| [score_shares.json](score_shares.json) | Rules that translate explicit scores into biopsy-share intervals where the score supports that inference. |
| [aliases.json](aliases.json) and [dropped_attributes.json](dropped_attributes.json) | Alias and deprecated-attribute lookup material used during mapping and resolution. |
| [Ordered model schema](../weights/probe/schema.json) | Output order for 234 scores: 74 non-root lesions followed by 160 attribute values. `supported_presence` selects the 28 lesions and 23 values used for the primary recognition benchmark. |

The mapping label table includes the root and therefore has 235 columns. Attribute-value keys use `lesion|attribute|value`. The mapper preserves *unknown* where the text leaves an assessment unresolved. A positive finding can carry a range over the five biopsy-share levels (*None, Few, Some, Many, All*); within-glomerulus extent is a separate attribute. The [mapping guide](../mapping/README.md) explains how evidence spans and glomerulus groups become biopsy-level targets.

The vocabulary was developed on the 995 light-microscopy reports before freezing. The supervised target-support rule and probe fits used development data. The team-authored ontology is licensed under [CC BY 4.0](LICENSE.txt); credit the study and indicate modifications.

Historical ontology-building templates and standalone schemas are documented in
[development/README.md](development/README.md), with source digests and disclosed
redaction; they are separate from frozen inference prompts.
