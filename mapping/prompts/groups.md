Say which glomeruli each finding in one kidney transplant biopsy report is about.

You get the light microscopy text, the glomerular statements an earlier step extracted from it (ids F1, F2, ...), and the findings a second step mapped from those statements onto standard lesions (ids D1, D2, ...), each with the statements it came from. Place every finding in a group, or in none (see the last rule). Do not add, drop or change findings.

{{DEFINITIONS: lesion, attribute, focal and diffuse, finding, banff}}

{{READING_RULES}}

What the groups are for, most important first; let this decide when a choice is unclear:
1. Which findings are in the same glomeruli, which are in glomeruli inside another finding's glomeruli, which are in different glomeruli, and which are unknown.
2. How many glomeruli a finding is in, and out of how many.
3. Which glomeruli an absent finding covers.

A group is a set of glomeruli. A finding placed in a group holds for every glomerulus in it: a present lesion is in each of them, an absent lesion in none of them, and a not assessable lesion could not be assessed in any of them.

A group has seven fields:
- id: a short name of your choice.
- size: an integer when the report states how many glomeruli, in digits or in words; the report's word when a word says how many glomeruli, named or understood ("most", "a few", "focal"); otherwise null. Words that only say which glomeruli ("the others", "these") are not a size, and neither is a number or word that counts something else or says how much of a lesion there is: it leaves the number of glomeruli unknown.
  Yes: "a few glomeruli contain neutrophils" gives "a few".
  No: "a few lobules contain neutrophils" and "there is a little fibrin" give null.
- counted_in: the group these glomeruli are counted out of, which they lie inside. Give it even when size is null. Null only for the first group.
- inside: other groups these glomeruli lie inside, when the report says so and it does not already follow from counted_in. Usually empty.
- apart_from: groups that share no glomeruli with this one, when the report's words separate them. Write it on the later group only, or on the rest group if there is one.
- rest: true when the group is all of its counted_in group except its apart_from groups ("the others", "the remaining"). "Others" without "the" ("some … and others …") is apart_from only, not rest.
- region: the report's words for where in the sample these glomeruli are, or null.

The first group is all the glomeruli in the sample. Its size is the report's total, or null if it gives none; its region is null.

Relations carry down: a group inside A is also inside whatever A is inside, and apart from whatever A is apart from. Do not write these again.

Reading the report:
- Read the whole text first. Make a group for every set of glomeruli the report speaks of, even one with no finding: a statement with no finding can still give a count, name a set or say what is left.
- Read each phrase that points to glomeruli in its context. Reports refer back ("one of these"), add more ("two more", "another"), count out of an earlier set, sum up, and close with what is left.
- Findings share a group when the report puts them in the same glomeruli, within one statement ("X with Y") or across statements. If Y has its own count word ("X with focal Y"), Y's group is counted in X's, and the word counts out of X's glomeruli. Being joined by "and", having equal counts or having no counts does not put two findings in the same glomeruli.
- When it is unclear which earlier glomeruli a phrase points to, make a separate group counted in the smallest group that surely holds it, and leave its other relations unwritten.
- A present finding whose statement names no set gets a group of its own, with the statement's word for how many or null, counted in the group the surrounding sentences speak of (the first group if none). Never place it in the first group itself: that would say every glomerulus has it.
- An absent finding said of a set ("away from the scarred areas") covers that set only. Otherwise it goes in the first group, not a rest group. This holds even when its statement names a set for another finding ("two show scars but there is no obsolescence"), and when it denies a present finding elsewhere ("no glomerular abnormalities are seen" after a globally sclerosed glomerulus). A count of zero ("0 globally sclerosed") makes no group: the finding covers the set it was counted out of.
- Record sizes as the report gives them. Do not add, subtract or change counts so they add up, and do not take groups as making up a whole because their counts add up.
- Your knowledge of pathology helps you read the words, but the words decide. Do not separate groups because two lesions seem unable to share a glomerulus (code checks that), and do not narrow a group because a lesion is usually found only in some glomeruli. Unknown is a correct answer.
- A finding that comes from a Banff code alone, with no words about that lesion, gets group null: the Banff definition gives its glomeruli. In "no glomerulitis (g0, cg0)", cg0 has no words. A code beside words that cover its lesion ("no glomerular abnormalities (mm0)") takes their group.

Return:
- groups: every group, the first group first, the others in the order the report first speaks of them.
- findings: every finding in input order: finding (its id) and group (its group's id).
