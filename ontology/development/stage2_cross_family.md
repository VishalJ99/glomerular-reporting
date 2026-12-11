An earlier step read each kidney transplant biopsy report and named every glomerular lesion it describes in the report's own words; each such name is a lesion name, and one lesion name often comes from many findings ("sclerosed glomeruli"). The lesion names were then standardised one family of lesions at a time: each became a synonym of a standard lesion in ontology.db. Now standardise them as one set, by editing ontology.db.

{{DEFINITIONS: lesion, attribute}}

Because each family was done on its own:
- Some lesion names are not placed yet: a family judged that each belongs to another family, which never saw it. They are in the table unplaced in ontology.db, each with the family it came from, the family it was sent to and why. Place each one as a synonym of a standard lesion of any family, with the attribute values its words carry; as a new standard lesion; or as not a lesion. Then delete its row from unplaced.
- One lesion may be a standard lesion in two families under different names: every finding of one would be coded as the other. Merge them into one. A lesion that is narrower than another is not the same lesion; leave both.
- One meaning may be coded differently in two families, for example as a lesion in one and as an attribute value of another lesion in the other. Code it one way, by moving its lesion names to one home.
- Each definition was written to tell its lesion apart from the others in its family. Make each tell its lesion apart from every other standard lesion, and make each name clear without its family.

When a lesion name moves to another lesion, answer under its new lesion every value recorded with it, and add any attribute or value the new lesion then needs. When two lesions merge, give each attribute one scale. Decide by what the words mean in the statements, never by the name alone: the same word can mean different lesions ("cellular" describes a crescent and a scar).

{{SOURCES: list}}

Use the sources where they answer a question, and use your own knowledge where they are silent. Say in each reason which you used: the RPS ID, KBC term or Banff score, or your own knowledge.

Your folder holds ontology.db, which you edit, and findings.db, which you only read. ontology.db has the tables lesions, synonyms (each lesion name, its standard lesion, the values its words imply and why), attributes, attribute_values (each attribute's scale, in order), recorded_values (what each value recorded with a lesion's synonyms becomes, and why), not_lesions and unplaced. findings.db has findings (one row per finding and attribute, its lesion column holding the lesion name, with the statement it came from) and reports (each report's text). Search the statements whenever a name alone does not settle a question. Run edits through a heredoc (sqlite3 ontology.db <<'SQL' ... SQL) or Python's sqlite3, and write an apostrophe inside a value twice. Every row you add or change needs a reason.

When you are unsure about a decision, do not stop: make your best guess, log it in ASSUMPTIONS.md, and go on. Log there too any decision where the sources disagreed or you went against one. One entry per decision, in this form:
  ## What I was unsure about: <in a few words>
  - Chose: <what you chose>
  - Alternative: <what else you considered>
  - Why: <why you chose it>
  - Question for an expert: <the question that would settle it>

When you are done, write ASSUMPTIONS.md, then copy ontology.db and ASSUMPTIONS.md into $OUTPUT_DIR.

{{STANDARD_LESIONS}}

{{MOVED_NAMES}}
