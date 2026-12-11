"""Portable source-derived scientific functions; see PROVENANCE.json."""
import json, re, collections
from pathlib import Path
T = Path(__file__).parent / "prompts"
from .map_reports import mapper_definitions as definitions, ontology_text, on_scale

def ancestors(G, k, seen=()):
    """The groups a group lies inside, through counted_in and inside, transitively. G: {id: group}."""
    g = G.get(k)
    if not g:
        return set()
    s = set()
    for p in [g['counted_in']] + g['inside']:
        if p and p in G and (p not in seen):
            s |= {p} | ancestors(G, p, seen + (k,))
    return s

def ups(onto, y):
    """{ancestor lesion: path from y up to it}, through the lesions' parents, transitively (y itself is not in it)."""
    par = {L['name']: [p['parent'] for p in L['parents']] for L in onto['lesions']}
    out, todo = ({}, [[y]])
    while todo:
        path = todo.pop(0)
        for p in par.get(path[-1], []):
            if p not in out:
                out[p] = path + [p]
                todo.append(path + [p])
    return out

def clashes(onto, groups, fs):
    """[(absent id, present id)] for every clash among the live findings fs (dicts with id, lesion, presence, attributes, group)."""
    G = {g['id']: g for g in groups}
    out = []
    for a in fs:
        if a['presence'] != 'absent' or not a['group']:
            continue
        av = {(v['attribute'], v['value']) for v in a['attributes']}
        for p in fs:
            if p['presence'] != 'present' or not p['group']:
                continue
            if p['lesion'] != a['lesion'] and a['lesion'] not in ups(onto, p['lesion']):
                continue
            if not av <= {(v['attribute'], v['value']) for v in p['attributes']}:
                continue
            g, h = (a['group'], p['group'])
            if g == h or g in ancestors(G, h) or h in ancestors(G, g):
                out.append((a['id'], p['id']))
    return out

def compose(onto):
    tpl = (T / 'contradictions.md').read_text()
    m = re.search('\\{\\{DEFINITIONS: ([^}]*)\\}\\}', tpl)
    tpl = tpl.replace(m.group(0), definitions([k.strip() for k in m.group(1).split(',')]))
    tpl = tpl.replace('{{ONTOLOGY}}', ontology_text(onto))
    assert '{{' not in tpl
    return tpl

def schema(onto, present_ids):
    names = [L['name'] for L in onto['lesions']]
    nullable = lambda s: {'anyOf': [s, {'type': 'null'}]}
    vals = {'type': 'array', 'items': {'type': 'object', 'additionalProperties': False, 'required': ['attribute', 'value'], 'properties': {'attribute': {'type': 'string'}, 'value': {'type': 'string'}}}}
    present = {'type': 'object', 'additionalProperties': False, 'required': ['finding', 'action', 'lesion', 'presence', 'attributes', 'group'], 'properties': {'finding': {'type': 'string', 'enum': present_ids}, 'action': {'type': 'string', 'enum': ['keep', 'clear', 'change']}, 'lesion': nullable({'type': 'string', 'enum': names}), 'presence': nullable({'type': 'string', 'enum': ['present', 'absent', 'not assessable']}), 'attributes': nullable(vals), 'group': {'type': ['string', 'null']}}}
    absent = {'type': 'object', 'additionalProperties': False, 'required': ['action', 'group'], 'properties': {'action': {'type': 'string', 'enum': ['keep', 'clear', 'narrow']}, 'group': {'type': ['string', 'null'], 'description': 'narrow only: an existing group id, or "outside" for the glomeruli of its group outside the present findings\' groups; otherwise null'}}}
    return {'type': 'object', 'additionalProperties': False, 'required': ['absent', 'present', 'reason'], 'properties': {'absent': absent, 'present': {'type': 'array', 'items': present}, 'reason': {'type': 'string'}}}

def live(findings, grouped):
    """The mapper's findings with their D id, group and origin; ids follow the mapper's order (as the group step numbered them)."""
    place = {f['finding']: f['group'] for f in grouped['findings']}
    return [{**f, 'id': f'D{i + 1}', 'group': place.get(f'D{i + 1}'), 'from': f.get('from', 'mapper')} for i, f in enumerate(findings)]

def fline(f):
    vals = '; '.join((f"{v['attribute']}: {v['value']}" for v in f['attributes']))
    return f"{f['lesion']}, {f['presence']}" + (f'; {vals}' if vals else '')

def clash_text(onto, groups, fs, a_id, p_ids):
    G = {g['id']: g for g in groups}
    by = {f['id']: f for f in fs}
    a = by[a_id]
    lines = [f"Absent: {a_id}, {fline(a)}, group {a['group']}"]
    for pid in p_ids:
        p = by[pid]
        g, h = (a['group'], p['group'])
        rel = []
        if ancestors(G, h):
            rel.append('inside ' + ', '.join(sorted(ancestors(G, h))))
        if g == h:
            rel.append('same group as the absent finding')
        elif h in ancestors(G, g):
            rel.append("its group holds the absent finding's group")
        path = ups(onto, p['lesion']).get(a['lesion'])
        kind = '; ' + p['lesion'] + ' is a kind of ' + ', which is a kind of '.join(path[1:]) if path else ''
        lines.append(f'Present: {pid}, {fline(p)}, group {h}' + (f" ({'; '.join(rel)})" if rel else '') + kind)
    return '\n'.join(lines)

def user_message(onto, lm, statements, groups, fs, a_id, p_ids):
    gl = '\n'.join((f"{g['id']}: size {(g['size'] if g['size'] is not None else '-')}, counted_in {g['counted_in'] or '-'}, inside {', '.join(g['inside']) or '-'}, apart_from {', '.join(g['apart_from']) or '-'}, rest {('yes' if g['rest'] else 'no')}, region {g['region'] or '-'}" for g in groups))
    fl = '\n'.join((f"{f['id']} (from {', '.join(f['statement_ids'])}): {fline(f)}; group {f['group']}" for f in fs))
    st = '\n'.join((f'F{i + 1}: {s}' for i, s in enumerate(statements)))
    return f'LIGHT MICROSCOPY TEXT\n{lm}\n\nSTATEMENTS\n{st}\n\nGROUPS\n{gl}\n\nFINDINGS\n{fl}\n\nTHE CLASH\n' + clash_text(onto, groups, fs, a_id, p_ids)
OTHERS = 'covers the other glomeruli (Candice, 2026-11-22)'

def cover_others(onto, groups, fs, cl):
    """Addendum 5, a code step before the Opus calls: a root absent finding with no values in the first group, clashing with present findings,
    when no present finding sits in the first group itself, covers "the other glomeruli": it moves to a new group <id>_others (counted in the first
    group, apart from every group holding a present finding, rest). Returns [(absent id, clashing ids, clash text, new group id)]."""
    first = groups[0]['id']
    by = {f['id']: f for f in fs}
    pres = [f for f in fs if f['presence'] == 'present']
    done = []
    if any((f['group'] == first for f in pres)):
        return done
    for a_id in dict.fromkeys((c[0] for c in cl)):
        a = by[a_id]
        if a['lesion'] != onto['root'] or a['attributes'] or a['group'] != first:
            continue
        ids = [c[1] for c in cl if c[0] == a_id]
        text = clash_text(onto, groups, fs, a_id, ids)
        g = f'{a_id}_others'
        groups.append({'id': g, 'size': None, 'counted_in': first, 'inside': [], 'apart_from': sorted({f['group'] for f in pres if f['group']}), 'rest': True, 'region': None})
        a['group'] = g
        a['resolved'] = OTHERS
        done.append((a_id, ids, text, g))
    return done

def apply(onto, groups, fs, a_id, out, p_ids, cleared, errors):
    """Apply one call's decision to the live findings fs and the groups (both changed in place)."""
    G = {g['id']: g for g in groups}
    by = {f['id']: f for f in fs}
    a = by.get(a_id)
    reason = out['reason']
    gone = lambda f, why: (fs.remove(f), cleared.append({'id': f['id'], 'finding': {k: f[k] for k in ('lesion', 'presence', 'attributes', 'group')}, 'reason': why}))
    if a and out['absent']['action'] == 'clear':
        gone(a, reason)
    elif a and out['absent']['action'] == 'narrow':
        g = out['absent']['group']
        if g == 'outside':
            g = f'{a_id}_outside'
            if g not in G:
                apart = sorted({by[p]['group'] for p in p_ids if p in by and by[p]['group'] and (by[p]['group'] != a['group'])})
                groups.append({'id': g, 'size': None, 'counted_in': a['group'], 'inside': [], 'apart_from': apart, 'rest': True, 'region': None})
            a['group'] = g
        elif g in G:
            a['group'] = g
        else:
            errors.append(f'{a_id}: unknown group {g!r}')
    for d in out['present']:
        p = by.get(d['finding'])
        if p is None or p not in fs:
            continue
        if d['action'] == 'clear':
            gone(p, reason)
        elif d['action'] == 'change':
            new = {**p, 'lesion': d['lesion'] or p['lesion'], 'presence': d['presence'] or p['presence'], 'attributes': [dict(v) for v in (p['attributes'] if d['attributes'] is None else d['attributes'])], 'from': 'contradiction resolver', 'replaces': p['id'], 'why': 'contradiction resolver: ' + reason}
            if d['group'] in G:
                new['group'] = d['group']
            elif d['group'] is not None:
                errors.append(f"{p['id']}: unknown group {d['group']!r}")
            on_scale(onto, {'findings': [new]})
            fs[fs.index(p)] = new
            by[p['id']] = new

def tiny_onto():
    L = lambda n, parents, attrs=(): {'name': n, 'definition': 'd', 'synonyms': [], 'parents': [{'parent': p} for p in parents], 'attributes': [{'name': a, 'type': 'ordinal', 'definition': 'd', 'values': [{'value': v, 'definition': 'd'} for v in vs]} for a, vs in attrs]}
    return {'root': 'Root', 'lesions': [L('Root', []), L('Scar', ['Root'], [('severity', ['mild', 'severe'])]), L('Global scar', ['Scar'], [('severity', ['mild', 'severe'])]), L('Other', ['Root'])]}
