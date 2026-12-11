An earlier step could not fully map one item from a kidney transplant biopsy report onto the standard lesions below; the message says why. Decide what the list lacks, and give the best finding the list can hold as it is.

{{DEFINITIONS: lesion, attribute, group, focal and diffuse, banff}}

{{SOURCES}}

Decide one of:
- fits: a lesion and values in the list do fit the words (the chosen one, or another); give it as the finding.
- value lacking: the lesion fits, but its attribute's scale has no value for what the report states.
- attribute lacking: the lesion fits, but it has no attribute for what the report states.
- lesion lacking: no lesion in the list is what the words describe.
- not a glomerular lesion: the words describe no glomerular lesion on light microscopy (a diagnosis, another compartment, a method, the sample, what the report says electron microscopy or immunofluorescence showed, or what only they can show).

A value between two steps ("mild to moderate") or another word for a step ("slight" for mild) fits: give that step, the higher one for a value between two. A value less exact than the scale requires (a Banff score without a required subtype) is a value lacking. A lesion's report wordings are examples, not a full list: words that mean the same lesion fit. If the words are a wording of another lesion, consider that lesion.

Some attributes were removed from the list on purpose, because too few training reports state them; they are under DROPPED ATTRIBUTES at the end. One the report states (by meaning, whatever its name) is not lacking: leave it out of the finding, record it in dropped_seen, and do not propose it; decide fits if nothing else is lacking. A count of glomeruli or of lesions belongs to the group, not to an attribute, unless the words tie it to one glomerulus: it is not lacking, and it goes in neither the finding nor the proposal nor dropped_seen.

Return:
- decision
- finding: the best finding the list can hold now: lesion, presence, and attribute values from the scales. For a value or attribute lacking, give the lesion with its other values and leave out the one lacking. For a lesion lacking, use the nearest lesion in the list it is a kind of, with presence only. When the report denies something the list can hold only in a wider form (a kind of a lesion, or a lesion with a value or property the list lacks), give null: denying the narrower thing does not deny the wider one. Null for not a glomerular lesion.
- original: for an item the earlier step mapped to a lesion, whether its finding stays. keep: it stands beside your finding (your finding adds to it, or takes only one of its values). replace: your finding replaces it. Null when the earlier step left the words unplaced.
- proposal: what to add, in the style of the list. For a value: the lesion, its kind_of, definition null, and the existing attribute with its type and definition, a scale holding only the new value, and value_here that value. For an attribute: the lesion, its kind_of, definition null, and the attribute with its type, definition, scale and value_here. For a lesion: its name, kind_of, definition, and its attributes with value_here. Null for fits and not a glomerular lesion.
- dropped_seen: each dropped attribute the report states: its lesion, the attribute, and the value, on its scale where it fits (a number for a count in one glomerulus). Empty if none.
- new_wording: the report's words when they fit a lesion but are not among its wordings; otherwise null.
- reason: why.

THE STANDARD LESIONS
Each lesion: its name and what it is a kind of (parents separated by ";"); its definition; its coding notes (how report wording is coded for it); the wordings reports use for it; its attributes, each with its type and its scale, a value per line with its definition.

{{ONTOLOGY}}

DROPPED ATTRIBUTES
Each: the lesion, the attribute with its type and definition, and its scale.

{{DROPPED}}
