Turn the glomerular findings in one kidney transplant biopsy report into structured findings. Split the attribute words off each lesion; a later step standardises the names, and another says which glomeruli each finding is about.

You get the light microscopy text and the statements an earlier step extracted from it, each with an id. A KBC DISEASES section after the sources lists disease names, so you can recognise a diagnosis and record nothing for it.

{{DEFINITIONS}}

{{LESION_OR_ATTRIBUTE}}

{{MATCHING_RULES}}

{{SOURCES}}

Follow this step, and give your reasoning in `reason`:
For each statement, extract its findings: each lesion with its presence and attributes. Name each lesion with its words joined, including any it takes from the rest of the sentence. Name each attribute by what it measures, in plain words (such as severity, extent within a glomerulus or location), and give its value in the report's words. For each finding, go through its words one by one in `why`, and say whether each went into the lesion, an attribute value, the group or nowhere, and why. A statement that only says how certain the report is, which glomeruli, or what the sample holds gives no finding of its own.

Return:
- findings: id, statement ids, lesion name, presence, attributes (each a name for what it measures, and its value in the report's words), group (the report's words for which or how many glomeruli, if any), why
