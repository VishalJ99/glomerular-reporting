"""Portable source-derived scientific functions; see PROVENANCE.json."""
import json, re, collections
from pathlib import Path
T = Path(__file__).parent / "prompts"
from .resolve_contradictions import ancestors, ups

A1 = False
NO_GLOMERULI = re.compile('\\b(?:no|0|zero|nil)\\s+glomeruli\\b(?=\\s*(?:$|[.,;:)]|(?:(?:are|were)\\s+)?(?:seen|present|identified|found|sampled|included|available)\\b))|\\bglomeruli\\s+(?:are\\s+|were\\s+)?(?:not\\s+(?:seen|present|identified|found|sampled)|absent)\\b|\\b(?:not\\s+contain\\s+any|without|lacks?|neither)\\s+(?:any\\s+)?glomeruli\\b|(?:^|\\btotal\\s+(?:number\\s+of\\s+)?)glomeruli\\s*:\\s*(?:0|n/?a|nil|none)\\b', re.I)
ALL = {'id': 'all', 'size': None, 'counted_in': None, 'inside': [], 'apart_from': [], 'rest': False, 'region': None}
CODE = ('not mentioned', 'inferred from the tree')

def not_mentioned(onto, fs, groups, statements, unplaced, stats=None):
    """A2: every lesion with no finding of its own (any presence, any group, A3's included) is absent over the first group, when glomeruli were
    sampled. A not-assessable finding blocks its lesion, its ancestors and its descendants; an unsettled unplaced item blocks the root; a lesion
    stated present (not inferred) with none of its kinds stated present blocks its kinds (they stay unknown)."""
    size = groups[0]['size']
    if isinstance(size, int) and size == 0 or not statements:
        return []
    if any((NO_GLOMERULI.search(x) for x in statements)) and (not any((f['presence'] == 'present' for f in fs))):
        return []
    have = {f['lesion'] for f in fs}
    blocked = set()
    for f in fs:
        if f['presence'] == 'not assessable':
            blocked |= {f['lesion'], *ups(onto, f['lesion']), *(L['name'] for L in onto['lesions'] if f['lesion'] in ups(onto, L['name']))}
    stated = [f for f in fs if f['presence'] == 'present' and f['from'] not in CODE]
    for f in stated:
        kinds = {L['name'] for L in onto['lesions'] if f['lesion'] in ups(onto, L['name'])}
        if kinds and (not any((x['lesion'] in kinds for x in stated))):
            up = {a for k in kinds for a in ups(onto, k)} - have - blocked - kinds
            gone = kinds - have - blocked
            blocked |= kinds | up
            if stats is not None:
                stats['a2 kinds unknown'] += len(gone)
                stats['a2 kind ancestors unknown'] += len(up)
    names = [L['name'] for L in onto['lesions'] if L['name'] not in have | blocked and (not (L['name'] == onto['root'] and unplaced))]
    return [{'id': f'N{i + 1}', 'statement_ids': [], 'lesion': n, 'presence': 'absent', 'values': [], 'group': groups[0]['id'], 'from': 'not mentioned', 'assumption': 'A2 a lesion the report does not mention is absent', 'why': ''} for i, n in enumerate(names)]

def propagate(onto, groups, fs, stats):
    """A3 (5b): inferred findings, presence only, within one group."""
    G = {g['id']: g for g in groups}
    have = {(f['lesion'], f['group']) for f in fs}
    new = []

    def add(lesion, pres, g, src):
        new.append({'id': f'T{len(new) + 1}', 'statement_ids': [], 'lesion': lesion, 'presence': pres, 'values': [], 'group': g, 'from': 'inferred from the tree', 'inferred_from': src['id'], 'assumption': 'A3 presence follows the lesion tree', 'why': ''})
        have.add((lesion, g))
        stats['up' if pres == 'present' else 'down'] += 1
    for f in [f for f in fs if f['presence'] == 'present']:
        for anc in ups(onto, f['lesion']):
            if (anc, f['group']) not in have:
                add(anc, 'present', f['group'], f)
    present = [f for f in fs + new if f['presence'] == 'present']
    for f in [f for f in fs if f['presence'] == 'absent' and (not f['values'])]:
        g = f['group']
        for L in onto['lesions']:
            if f['lesion'] not in ups(onto, L['name']) or (L['name'], g) in have:
                continue
            if any(((p['lesion'] == L['name'] or L['name'] in ups(onto, p['lesion'])) and (p['group'] == g or g in ancestors(G, p['group'])) for p in present)):
                stats['skipped'] += 1
                continue
            add(L['name'], 'absent', g, f)
    return new

def inconsistent(groups, fs):
    """Consistency check: pairs of one lesion present (explicit or inferred) and absent (explicit, inferred or not mentioned) in overlapping groups."""
    G = {g['id']: g for g in groups}
    n = 0
    for p in fs:
        for a in fs:
            if p['presence'] == 'present' and a['presence'] == 'absent' and (p['lesion'] == a['lesion']) and p['group'] and a['group'] and (p['group'] == a['group'] or p['group'] in ancestors(G, a['group']) or a['group'] in ancestors(G, p['group'])):
                n += 1
    return n

def build(onto, grades, findings, groups, placements, statements=(), unplaced=0, cleared=(), flagged=(), stats=None):
    """findings: the live findings in the mapper's form (an "id" if they keep one, else D<position>); placements: {finding id: group}."""
    stats = stats if stats is not None else collections.Counter()
    G = {g['id']: g for g in groups}
    fs = []
    for i, f in enumerate(findings):
        d = f.get('id', f'D{i + 1}')
        fs.append({'id': d, 'statement_ids': f['statement_ids'], 'lesion': f['lesion'], 'presence': f['presence'], 'values': [{'attribute': v['attribute'], 'value': v['value'], 'assumed': False} for v in f['attributes']], 'group': placements.get(d), 'from': {'opus': 'opus check'}.get(f.get('from'), f.get('from', 'mapper')), 'why': f.get('why', ''), **{k: f[k] for k in ('replaces', 'resolved') if k in f}})
    fs += propagate(onto, groups, fs, stats)
    fs += not_mentioned(onto, fs, groups, statements, unplaced, stats)
    for f in fs:
        if f['presence'] != 'present' or f['from'] in CODE:
            continue
        for (les, att), middle in grades.items():
            if les != f['lesion'] or any((v['attribute'] == att for v in f['values'])):
                continue
            inner = [g['group'] for g in fs if g is not f and g['lesion'] == f['lesion'] and g['group'] and f['group'] and any((v['attribute'] == att for v in g['values'])) and (f['group'] in ancestors(G, g['group']))]
            f['values'].append({'attribute': att, 'value': middle, 'assumed': True, 'assumption': 'A1 an unstated grade is the middle step'})
            stats['a1'] += 1
            if inner:
                f.setdefault('assumed_except_groups', {})[att] = sorted(set(inner))
    stats.update(('from ' + f['from'] for f in fs))
    bad = inconsistent(groups, fs)
    stats['inconsistent'] += bad
    return {'groups': groups, 'findings': fs, 'cleared': list(cleared), 'flagged': list(flagged), 'inconsistent': bad}
