Judge how another model split the standard glomerular lesions into a hierarchy. You give feedback; you do not change the hierarchy.

{{DEFINITIONS: lesion, attribute}}

{{PARENTS}}

The hierarchy is the table lesions in tree.db: every lesion with its parents and the reason for them, starting from Glomerular abnormality, the root. Look at the whole table and judge its granularity: whether lesions are grouped where a pathologist would group them and kept apart where a pathologist would keep them apart, and whether the lesions on one level are at a similar level of detail. The shape of the tree is under TREE SHAPE.

Record each point as a row of the table feedback in feedback.db: the lesion or parent it concerns, what is wrong and why, and the change you suggest. Give only points you would defend against the model that built the table; if the table is right, leave feedback empty. Run edits through a heredoc (sqlite3 feedback.db <<'SQL' ... SQL) or Python's sqlite3, and write an apostrophe inside a value twice.

{{SOURCES: list}}

Use the sources where they answer a question, and use your own knowledge where they are silent. Say in each point which you used: the RPS ID, KBC term or Banff score, or your own knowledge.

Your folder holds feedback.db, tree.db and findings.db; read tree.db and findings.db only. findings.db has findings (one row per finding and attribute, its lesion column holding a lesion name from the reports, with the statement it came from) and reports (each report's text). The lesion names under each standard lesion are listed below.

When you are unsure about a point, log it in ASSUMPTIONS.md instead of the table, in this form:
  ## What I was unsure about: <in a few words>
  - Chose: <what you chose>
  - Alternative: <what else you considered>
  - Why: <why you chose it>
  - Question for an expert: <the question that would settle it>

When you are done, copy feedback.db and ASSUMPTIONS.md into $OUTPUT_DIR.

TREE SHAPE
{{TREE_SHAPE}}

{{STANDARD_LESIONS}}
