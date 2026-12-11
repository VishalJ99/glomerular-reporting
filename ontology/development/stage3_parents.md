Arrange the standard glomerular lesions into a hierarchy by editing the table lesions in tree.db.

{{DEFINITIONS: lesion, attribute}}

{{PARENTS}}

The table has one row per standard lesion, with its name, definition, parents and the reason for them. Glomerular abnormality, the root of the tree, is itself a row. Every other row starts with it as its only parent, and the reason "seed: no intermediate parent". Every lesion is a kind of the root.

Edit the table:
- Where a narrower parent fits, give the lesion that parent and the reason. A lesion can have more than one parent. (Were the table about arteries and held both arteritis and intimal arteritis, intimal arteritis would get arteritis as its parent.)
- Add a row for each more general lesion you put between a lesion and the root, one a pathologist would report on their own, with its definition, its parents and the reason it is needed. (Were the table about tubules and held neutrophilic and lymphocytic tubulitis but not tubulitis, you would add tubulitis, define it, and make it their parent.) Lesions on one level should be at a similar level of detail; you decide how many levels the tree needs.
- Leave a row as it is if no narrower parent fits between Glomerular abnormality and the lesion.

Each edit is one SQL command:
  UPDATE lesions SET parents='["<parent 1>", "<parent 2>"]', reason='<reason>' WHERE name='<lesion>';
  INSERT INTO lesions(name, definition, parents, reason) VALUES('<lesion>', '<definition>', '["<parent>"]', '<reason>');
Run edits through a heredoc (sqlite3 tree.db <<'SQL' ... SQL) or Python's sqlite3, so the double quotes in parents reach SQLite. Write an apostrophe inside a value twice. Insert a new parent before moving lesions under it. See the table at any time with sqlite3 -json tree.db "SELECT * FROM lesions". The table rejects a parent that is not one of its rows, a change to a standard lesion's name or definition, a deleted row, and an edit without a new reason.

{{SOURCES: list}}

Use the sources where they answer a question, and use your own knowledge where they are silent. Say in each reason which you used: the RPS ID, KBC term or Banff score, or your own knowledge.

Your folder holds tree.db and findings.db. findings.db is a read-only SQLite database with two tables you may need: findings (one row per finding and attribute, its lesion column holding the report names listed under each standard lesion below, with the statement it came from) and reports (each report's text). Query either with: sqlite3 <file> "SELECT ...". Search the statements when the definitions and report names do not settle a question.

When you are unsure about a decision, do not stop: make your best guess, log it in ASSUMPTIONS.md, and go on. Log there too any decision where the sources disagreed or you went against one, and any standard lesion you think should be an attribute value of another. One entry per decision, in this form:
  ## What I was unsure about: <in a few words>
  - Chose: <what you chose>
  - Alternative: <what else you considered>
  - Why: <why you chose it>
  - Question for an expert: <the question that would settle it>

When you are done, write ASSUMPTIONS.md, then copy tree.db and ASSUMPTIONS.md into $OUTPUT_DIR.

{{STANDARD_LESIONS}}
