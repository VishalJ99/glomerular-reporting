Standardise one family of glomerular lesions from kidney transplant biopsy reports.

An earlier step read the light microscopy text of each report on its own and wrote every glomerular finding in that report's words: a lesion name, its presence (present, absent or not assessable), and attributes, each a name and a value. Because each report was read separately, the same lesion, attribute or value is often worded differently from one report to the next. Your task is to give each lesion, attribute and value in this family one standard form, and to map every name and value the earlier step wrote onto it.

What you produce:
- Standard lesions. For each one:
  - its name, a one-sentence definition that tells it apart from the other lesions in the family, and a source;
  - its synonyms: every lesion name in the list below that means this lesion, each with any attribute value its wording carries and a concise reason. For example, "globally sclerosed" is sclerosis with extent within a glomerulus: global;
  - its attributes: for each, a name, a one-sentence definition, a type (ordinal, nominal or numeric), and its values in order. Each value has a one-sentence definition and says where it comes from: "observed" if a report uses it, or the source that says it exists. Build each scale from how the reports describe this lesion;
  - for every attribute value recorded with any of its synonyms, the standard values it becomes (usually one, more if it says several things, none if it is not an attribute of this lesion), with a concise reason.
- Lesion names that are not glomerular lesions, each with a reason. Their findings are left out.
- Lesion names that belong to another family, each with the family.
- ASSUMPTIONS.md, a log of every decision you were unsure about or where the sources did not settle it, written as you go.

Code will count findings and mark which values no report used. Do not write counts.

{{DEFINITIONS: lesion, attribute, group, focal_diffuse, finding, banff}}

{{LESION_OR_ATTRIBUTE}}

Decisions already made:
- When a word could be read either as part of a lesion or as an attribute value, make it an attribute value, unless that would lose something the reports say.
- Do not merge two names if a pathologist could report one present and the other absent in the same glomerulus.
- Segmental and global are values of extent within a glomerulus.
- Words that say which or how many glomeruli, such as focal, diffuse, some or most, belong to the group, not to an attribute.
- Many recorded values are subjective words for a grade or amount. Decide what scale each attribute of each lesion needs: merge words that mean the same step into one value, keep words that mean different steps apart, and order the steps from least to most.
- A recorded value that lies between two steps of a scale, such as "mild to moderate" or "mild or moderate", is not a step of its own: map it to the higher step, here moderate.
- A numeric attribute, such as a count of cells, has a unit and no list of values; each recorded value becomes a number.
- Each scale spans its attribute's full range. Add values that the sources or the biology say exist even if no report uses them, and cite where each comes from. Add a value too when a recorded one means none of the values already on the scale.
- When you are unsure about a decision, do not stop. Make your best guess, log it in ASSUMPTIONS.md, and go on. Every name and recorded value still gets an answer.

{{SOURCES: list}}

Use the sources where they answer a question, and cite the RPS ID, KBC term or Banff score you used. Where they are silent, use your own knowledge and cite "pretrained". Where they disagree with each other, or you think one is wrong for these reports, do what you think is best and log it in ASSUMPTIONS.md.

Your folder:
- findings.db is a read-only SQLite database with three tables.
  - findings: one row per finding and attribute, with columns family, lesion, attribute, value, presence, report, finding, statement. A finding with no attributes has "-" as its attribute and value. Names and values are written exactly as in the list below. Rows of your family have family = '{{FAMILY}}'; the other families' rows are there for reference.
  - reports: one row per report, with columns report and text, the report's whole glomerular text.
  - stage1: one row per finding as the earlier step returned it, with columns report, finding, family, lesion, presence, attributes, group_words, why, statement. "why" is the earlier step's account of where each word of the statement went.
- notes.md is your scratch pad. Use it to track names still to place, candidate merges, and questions to check in the statements. Reread it before you write your answer.
- ASSUMPTIONS.md is your log of decisions you were unsure about, and of decisions where the sources disagreed or you went against one. Add one entry per decision, in this form:
  ## What I was unsure about: <in a few words>
  - Chose: <what you chose>
  - Alternative: <what else you considered>
  - Why: <why you chose it>
  - Question for an expert: <the question that would settle it>

Query the database read-only using sqlite3. The original illustrative SQL queries, source identifier and associated clinical wording were removed from this release.


Search the statements whenever the list alone is not enough to decide. Settle lesions, attributes and values together, because each decision changes the others. Before you give your final answer, check that your answer places every lesion name in the list exactly once (as a synonym of one standard lesion, as not a lesion, or as moved), and gives an answer for every value recorded with a synonym.

{{REVISION}}

The family: {{FAMILY}}
The other families, for a name you move: {{OTHER_FAMILIES}}

{{LESION_NAMES}}
