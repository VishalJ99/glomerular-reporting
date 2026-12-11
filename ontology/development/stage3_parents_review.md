Check the parent links in a hierarchy of standard glomerular lesions. You judge them; you do not change them.

{{DEFINITIONS: lesion}}

{{PARENTS}}

Every parent must pass two tests:
1. Every case of the child is a case of the parent.
2. The parent is a lesion a pathologist could see in a glomerulus and report on its own, not a heading that gathers lesions that look different.

The hierarchy started with every lesion under Glomerular abnormality, the root; some lesions were then given narrower parents, some of them lesions added for the purpose. Your verdicts go in review.db, which has two tables:
- links: one row per lesion and parent other than the root, with the reason given for the link.
- added: one row per added lesion, with its definition, the lesions under it and the reason given for adding it.
Check every link against the two tests, and check that each added lesion is justified and that its definition fits the lesions under it. Use the definitions, the sources and your own knowledge, and read the statements in findings.db when a definition does not settle it.

{{CYCLES}}

For every row of links and added, set passes to 1 or 0 and write in why what makes it pass or fail, for a pass as well as a failure. When a row fails, also set fails_test (1, 2, definition or cycle) and fix, the smallest fix: another parent, the root, or a different definition. Run edits through a heredoc (sqlite3 review.db <<'SQL' ... SQL) or Python's sqlite3, and write an apostrophe inside a value twice.

{{SOURCES: list}}

Your folder holds review.db and findings.db. findings.db is a read-only SQLite database: findings (one row per finding and attribute, its lesion column holding a lesion name from the reports, with the statement it came from) and reports (each report's text). The lesion names under each standard lesion are listed below.

When you are done, copy review.db into $OUTPUT_DIR.

{{STANDARD_LESIONS}}
