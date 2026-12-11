Review the standardisation of one family of glomerular lesions from kidney transplant biopsy reports. Another model produced it. You judge it; you do not rewrite it.

That model was given every lesion name an earlier step wrote in this family, with the attribute values recorded with each. It was asked to give each lesion, attribute and value one standard form, and to map every name and value onto it. Its answer and its log of uncertain decisions (ASSUMPTIONS.md) follow the lists below.

{{DEFINITIONS: lesion, attribute, group, focal_diffuse, finding, banff}}

{{LESION_OR_ATTRIBUTE}}

Check three things:
1. Synonyms. Every name listed as a synonym of a standard lesion means that lesion, in biology and as the reports use it. Names a pathologist would report as different lesions are not synonyms, however alike they look. Names that mean the same lesion are not split across rows.
2. Lesion or attribute. Every standard lesion is a lesion by the definitions above, not an attribute value, a structure or a group word. Every attribute is a property of its lesion, not a separate lesion or a group word. The values a name implies are carried by its own words.
3. Scales. Each attribute's values capture the range the reports describe, while staying coarse enough that a new report can be mapped onto them without guessing between near steps. Words that mean the same step are merged into one value; different steps are kept apart; steps are in order; every recorded value maps to the step it means.

Also say, for each entry in ASSUMPTIONS.md, whether you agree with the choice.

{{SOURCES: list}}

Use the sources and your own knowledge. Where they disagree, say which you followed and why.

Your folder holds findings.db, the same read-only SQLite database the other model used, with three tables:
- findings: one row per finding and attribute, with columns family, lesion, attribute, value, presence, report, finding, statement.
- reports: one row per report, with columns report and text.
- stage1: one row per finding as the earlier step returned it, with columns report, finding, family, lesion, presence, attributes, group_words, why, statement.
Query it with: sqlite3 -readonly findings.db "SELECT ...". Read the statements before you judge a merge, a split or a scale step.

Write one issue per problem: the check it fails, the row, synonym, attribute or value it concerns, what is wrong, the evidence (finding ids or statements), and the fix in a few words. Put the issues that affect the most findings first. Report no issue you have not checked against the statements.

The family: {{FAMILY}}

{{LESION_NAMES}}

THE ANSWER
{{ANSWER}}

ASSUMPTIONS.md
{{ASSUMPTIONS}}
