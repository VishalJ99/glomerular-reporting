# Historical ontology development prompts

These templates document how candidate glomerular findings were standardised and
reviewed while building the ontology. They are separate from the frozen
report-to-ontology inference prompts in `mapping/`.

- `stage2_standardise_family.md` and `stage2_schema.json`: standardise one candidate family into lesions, synonyms and attribute scales.
- `stage2_critic.md` and `stage2_critic_schema.json`: independently critique that family standardisation.
- `stage2_cross_family.md`: reconcile concepts that overlap or moved between families.
- `stage3_parents.md`, `stage3_parents_review.md` and `stage3_parents_schema.json`: propose and review parent relations.
- `stage3_granularity_review.md`: review specificity, merging and splitting in the developing hierarchy.

`prompt_parts/` contains only the authored definitions, lesion/attribute and
parent rules, and descriptions of reference sources. Source descriptions do not
include the third-party reference tables themselves. Template placeholders for
families, candidate names, model answers, assumptions and tree state remain
unresolved. Private compiled prompts, reports, findings databases and licensed
reference excerpts are not distributed. These files therefore do **not** provide
an exact reconstruction of any historical compiled prompt or ontology-building
run.

The standardisation template originally contained illustrative SQL using a real
source report identifier. The complete example block and associated clinical
wording were removed, rather than replacing only the identifier.
`provenance.json` records every source/export SHA256, role and redaction.
