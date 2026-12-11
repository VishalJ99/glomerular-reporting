import re
def cuts_schema(label_key, labels):
    """JSON schema of the cut list: an array of {<label_key>: one of labels, starts_with: short string}."""
    return {'type': 'object', 'additionalProperties': False, 'required': ['cuts'], 'properties': {'cuts': {'type': 'array', 'items': {'type': 'object', 'additionalProperties': False, 'required': [label_key, 'starts_with'], 'properties': {label_key: {'type': 'string', 'enum': list(labels)}, 'starts_with': {'type': 'string', 'maxLength': 80}}}}}}

def cut(text, cuts, label_key):
    """Find each starts_with anywhere in text (whitespace-insensitive), then order the cuts by position in the text, not
    by the order the agent listed them in. Returns (segments, checks).
    segments: [(label, start, end)] covering the text; text before the first found cut is labelled 'unassigned'
    (the first cut is moved to the start of the text, so in practice only a run with no cut at all has it).

    A phrase that occurs more than once is placed at the first occurrence after the previously placed cut in the agent's
    list, else at its first occurrence. If two cuts land on the same position the first listed is kept and the other is
    dropped. Per cut, checks records: found (the words occur in the text), in_order (placed: found and used; False when
    not found or dropped as a duplicate position), at, words_matched / words_given, and agent_order_ok (False when this
    cut stands before an earlier-listed cut in the text, i.e. the agent's list was not in text order)."""
    checks, taken, prev = ([], {}, -1)
    for c in cuts:
        words = (c.get('starts_with') or '').split()
        chk = {'cut': c, 'found': False, 'in_order': False, 'at': None, 'words_matched': 0, 'words_given': len(words), 'agent_order_ok': True}
        checks.append(chk)
        if not words:
            continue
        starts, used = ([], len(words))
        while used >= min(3, len(words)) and (not starts):
            rx = re.compile('\\s*'.join((re.escape(w) for w in words[:used])))
            starts = [m.start() for m in rx.finditer(text)]
            used -= 1
        if not starts:
            continue
        at = next((x for x in starts if x > prev), starts[0])
        chk.update(found=True, at=at, words_matched=used + 1)
        if at in taken:
            continue
        chk['in_order'] = True
        taken[at] = len(checks) - 1
        prev = at
    last = -1
    for chk in checks:
        if chk['found']:
            chk['agent_order_ok'] = chk['at'] > last
            last = max(last, chk['at'])
    found = [(checks[i]['cut'].get(label_key, 'Other'), at) for at, i in sorted(taken.items())]
    segs = []
    if not found:
        segs.append(('unassigned', 0, len(text)))
    elif found[0][1] > 0:
        found[0] = (found[0][0], 0)
    for i, (lab, s) in enumerate(found):
        segs.append((lab, s, found[i + 1][1] if i + 1 < len(found) else len(text)))
    return ([s for s in segs if text[s[1]:s[2]].strip()], checks)
