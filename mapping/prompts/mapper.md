Map the glomerular findings in one kidney transplant biopsy report onto the standard lesions below.

You get the light microscopy text and the glomerular statements an earlier step extracted from it, each with an id.

{{DEFINITIONS: lesion, attribute, focal and diffuse, banff}}

In the rules below, a Yes example is a case the rule applies to; a No example is a similar case it does not apply to, or a reading to avoid.
{{MATCHING_RULES}}
- If the statement offers alternative lesions ("X or Y"), record the nearest lesion that every option is or is a kind of (each lesion's "a kind of" in the list), keeping only the values they all share.
  Yes: "a cellular crescent or a pseudocrescent" gives Extracapillary hypercellularity.
  No: "no glomerulitis or double contours" is not a choice; both are absent.
- A statement that says glomeruli are normal gives Glomerular abnormality absent, unless that same statement also gives a present lesion; then its normal words give nothing.
  Yes: "the others are normal" gives Glomerular abnormality absent.
  No: "mild ischaemic change, otherwise normal" gives only Glomerular ischaemic change present.
- "No acute lesions" or "no active lesions" means each active lesion is absent: Glomerulitis (endocapillary hypercellularity), Glomerular fibrinoid necrosis, Glomerular karyorrhexis, Cellular crescent and Fibrocellular crescent. "Acute" here means active.
- Exception, glomerulitis: when no g score is written, "mild glomerulitis" gives g1, "moderate" g2 and "severe" or "marked" g3 (the pathologist's grade). A grade of endothelial enlargement or luminal narrowing alone gives no g score.

For each statement, give its findings. Use the standard lesion that fits what the words describe: the most specific one the words support, or a more general one (such as Glomerular ischaemic change or Glomerular abnormality) when the report names only that. Give an attribute value only when the report states it. If a statement describes a glomerular lesion that no standard lesion fits, give its words under unplaced. If it states something about a lesion that none of that lesion's attributes holds, give the finding without it and those words under unplaced; this does not apply to which or how many glomeruli, or to how certain the report is. Words that report electron microscopy or immunofluorescence give no finding and do not go under unplaced: what the report says either method showed, also when a heading or an earlier sentence names the method, and what only they can show (such as electron-dense deposits or foot process effacement). Map the rest of the statement as usual. When glomeruli differ in a value of a lesion, give one finding per value; a stated value and no stated value count as two values. If all glomeruli share one value, give one finding. Presence is not assessable when the report says the lesion cannot be judged. A statement that only says which glomeruli, or what the sample holds, gives no finding of its own. A count of zero gives the lesion absent. An absent finding takes the values its words name and denies only those; with none named, it denies the whole lesion.

Return:
- findings: statement ids, lesion, lesion words (the words that name the lesion, copied exactly from the statement, or from its sentence when recovered there), presence, attributes (each an attribute of that lesion and a value from its scale), why (the words that gave the lesion and each value). Which glomeruli each finding is in is read by a later step.
- unplaced: statement id, the words, why the list cannot hold them

THE STANDARD LESIONS
Each lesion: its name and what it is a kind of (parents separated by ";"); its definition; its coding notes (how report wording is coded for it); the wordings reports use for it; its attributes, each with its type and its scale, a value per line with its definition.

{{ONTOLOGY}}
