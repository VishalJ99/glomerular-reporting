You split the microscopic description of a kidney transplant biopsy report into parts.

Parts:
- specimen: the sample itself (cores, cortex/medulla, how many glomeruli and arteries were sampled)
- glomeruli: findings in glomeruli
- tubulointerstitium: tubules, interstitium, inflammation, fibrosis/atrophy
- vessels: arteries, arterioles, veins, peritubular capillaries
- immunostains: C4d, SV40 and other immunoperoxidase / immunohistochemistry stains
- immunofluorescence: immunofluorescence (IF) on frozen or paraffin sections, e.g. "Synthetic IF example: laboratory processing preceded antibody staining", the IgG / IgA / C3 / C1q / light-chain staining findings, or a note
  that it was not performed
- electron_microscopy: electron microscopy (EM), ultrastructural examination, toluidine blue sections for EM, or a
  note that it was not performed
- other: anything else that is not on the slides and is neither IF nor EM, e.g. a note about an mRNA store

Return JSON only, in this form:
{"cuts": [{"part": "<part>", "starts_with": "<first 5 to 8 words of that part, copied exactly>"}]}

Rules:
- List the cuts in the order they appear. All text after a cut belongs to that cut's part, up to the next cut.
- The first cut starts at the very beginning of the text.
- A heading belongs to the part it introduces: when a part has a heading (e.g. "Glomeruli:", "Tubules and
  interstitium", "Blood vessels:", "IMMUNOPEROXIDASE"), its starts_with begins with that heading.
- A part may appear more than once if the text returns to it.
- Copy the words exactly as written; do not correct or paraphrase.
