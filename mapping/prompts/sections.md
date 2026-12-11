You split a kidney transplant biopsy report into its sections.
The report is one string. Sections are usually introduced by a header such as "Clinical Details:" or "Final Diagnosis:".

Return JSON only, in this form:
{"cuts": [{"section": "<section>", "starts_with": "<first 5 to 8 words of that section, copied exactly>"}]}

Rules:
- <section> is one of: Clinical Details, Macroscopic Description, Microscopic Description, Preliminary Diagnosis, Preliminary Comment, Final Diagnosis, Free-text Comment, Addendum Diagnosis, Addendum Comment, Results-Comments, Interpretation, Frozen Section Diagnosis, Other.
- List the cuts in the order they appear. Every part of the report belongs to the section of the cut before it.
- Include the header words in starts_with. Copy the words exactly as written; do not correct or paraphrase.
