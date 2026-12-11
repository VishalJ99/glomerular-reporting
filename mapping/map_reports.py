"""Portable source-derived scientific functions; see PROVENANCE.json."""
import json, re, collections
from pathlib import Path
T = Path(__file__).parent / "prompts"

def definitions(keys):
    DEF_KEYS = {'lesion': '- A lesion is', 'attribute': '- An attribute is', 'group': '- A group is', 'focal and diffuse': '- In kidney pathology, focal', 'finding': '- A finding is', 'banff': '- A Banff code'}
    lines = (T / 'prompt_parts/definitions.md').read_text().strip().split('\n')
    return 'Definitions:\n' + '\n'.join((next((l for l in lines if l.startswith(DEF_KEYS[k]))) for k in keys))

def mapper_definitions(keys):
    """The shared definitions, with focal and diffuse said plainly not to be attributes (the mapper had read "diffuse" as
    global extent within one glomerulus). The shared file, which stages 1 and 2 ran with, is left as it is."""
    old = 'In kidney pathology, focal and diffuse say how many glomeruli show a lesion (under half, more than half);'
    new = 'Focal and diffuse say how many glomeruli show a lesion (under half, over half), so they are not attributes;'
    text = definitions(keys)
    assert 'focal and diffuse' not in keys or text.count(old) == 1
    return text.replace(old, new)

def ontology_text(onto):
    out = []
    for L in onto['lesions']:
        kind = '; '.join((p['parent'] for p in L['parents'])) or 'the root'
        out.append(f"- {L['name']} (a kind of: {kind})")
        out.append(f"  Definition: {L['definition']}")
        if L.get('coding_notes'):
            out += ['  Coding notes:', *[f'    - {n}' for n in L['coding_notes']]]
        if L['synonyms']:
            out.append('  Report wordings: ' + ', '.join((y['name'] for y in L['synonyms'])))
        if L['attributes']:
            out.append('  Attributes:')
        for a in L['attributes']:
            unit = f", unit {a['unit']}" if a.get('unit') else ''
            out.append(f"    {a['name']} ({a['type']}{unit}): {a['definition']}")
            for v in a['values']:
                out.append(f"      - {v['value']}: {v['definition']}")
        if not L['attributes']:
            out.append('  No attributes: presence only.')
    return '\n'.join(out)

def compose(onto, template=None):
    tpl = Path(template or T / 'mapper.md').read_text()
    m = re.search('\\{\\{DEFINITIONS: ([^}]*)\\}\\}', tpl)
    tpl = tpl.replace(m.group(0), mapper_definitions([k.strip() for k in m.group(1).split(',')]))
    rules = re.split('\\n(?=- )', (T / 'prompt_parts/matching_rules.md').read_text().strip())
    rules = [r for r in rules if not r.startswith('- If the finding offers alternative lesions')]
    assert len(rules) == 7, len(rules)
    mapper_rules = {'No: a limit on a grade ("up to moderate") is not a number; keep the words.': 'No: a limit on a grade is not a number; it gives the highest step it allows ("up to moderate" gives "moderate").', 'Yes: "suspicious for X" gives X present; "no convincing X" gives X absent.': 'Yes: "suspicious for X" gives X present; "no convincing X" and "no significant X" give X absent.', 'No: a range of grades ("mild to moderate") is not a number; keep the words.': 'No: a range of grades is not a number; see the next rule.\n- A range or choice of steps of one ordinal attribute gives the higher step, also when it covers several glomeruli.\n  Yes: "mild to moderate" and "mild or moderate" give "moderate".\n  No: "no A or B" is not a choice; both are absent.', 'Use the sentence to recover what a fragment shares with it, such as its subject, place, negation or grade; never take a lesion it does not name.': 'Use the sentence to recover what a fragment shares with it, such as its subject, place, negation or grade; never take a lesion it does not name. A lesion word that names no structure and is joined to another lesion in its clause ("and", "or", "with", "without") is such a fragment: it takes that lesion\'s structure, from its words or its definition, so use the standard lesion for that structure, if one exists. This only places the word; it never makes a finding.'}
    for old, new in mapper_rules.items():
        assert sum((old in r for r in rules)) == 1, old
        rules = [r.replace(old, new) for r in rules]
    tpl = tpl.replace('{{MATCHING_RULES}}', '\n'.join(rules))
    tpl = tpl.replace('{{ONTOLOGY}}', ontology_text(onto))
    assert '{{' not in tpl
    return tpl
TYPE_TAG = re.compile('\\s*\\((?:ordinal|nominal|numeric|binary)(?:\\s*,\\s*unit[^)]*)?\\)\\s*$', re.I)

def on_scale(onto, out):
    """Keep every value inside the ontology: a value off its attribute's scale (or a non-number on a numeric attribute, or an
    attribute the lesion does not have) is taken out of the finding and listed under off_scale, for the optional Opus step.
    A type tag the model copied from the prompt's "<name> (<type>, unit X)" into the attribute name ("Banff g score (ordinal)") is
    stripped first, and the clean name is stored (row 6, 2026-11-22)."""
    scale = {L['name']: {x['name']: x for x in L['attributes']} for L in onto['lesions']}
    off = []
    for f in out['findings']:
        keep = []
        for v in f['attributes']:
            v = {**v, 'attribute': TYPE_TAG.sub('', v['attribute'])}
            at = scale[f['lesion']].get(v['attribute'])
            if at is None:
                ok = False
            elif at['type'] == 'numeric':
                ok = bool(re.fullmatch('\\d+(\\.\\d+)?', v['value'].strip()))
            else:
                ok = v['value'] in {x['value'] for x in at['values']}
            if ok:
                keep.append(v)
            else:
                off.append({'statement_ids': f['statement_ids'], 'lesion': f['lesion'], 'presence': f['presence'], 'attribute': v['attribute'], 'value': v['value'], 'why': f['why']})
        f['attributes'] = keep
        for o in off:
            if o['statement_ids'] is f['statement_ids'] and 'other_values' not in o:
                o['other_values'] = list(keep)
    return off
WNORM = lambda s: re.sub('\\s+', ' ', re.sub('[^a-z0-9 ]', ' ', (s or '').lower().replace('-', ' '))).strip()

def wnorm(s):
    """Case, punctuation, hyphens and a plural s ignored, word by word."""
    return ' '.join((w[:-1] if len(w) > 3 and w.endswith('s') and (not w.endswith('ss')) else w for w in WNORM(s).split()))

def unlisted(onto, out):
    """Present findings whose lesion words contain none of the chosen lesion's report wordings (nor its name), as whole words.
    Containment, not equality, because the mapper copies the words around the name too ("markedly ischaemic"); present only,
    because absent findings are mostly normal-structure wordings that were never collected ("capillary loops are patent"),
    and a forced present finding is the costly error. A wording that belongs to another lesion is named. These go to the
    optional Opus step; the finding stays as mapped. On validation: 239 flags by equality, 65 by containment, 31 present."""
    own = {L['name']: {wnorm(L['name'])} | {wnorm(y['name']) for y in L['synonyms']} for L in onto['lesions']}
    home = {}
    for n, ws in own.items():
        for w in ws:
            home.setdefault(w, set()).add(n)
    flags = []
    for f in out['findings']:
        w = wnorm(f.get('lesion_words'))
        if f['presence'] != 'present' or not w or any((f' {x} ' in f' {w} ' for x in own[f['lesion']])):
            continue
        flags.append({'statement_ids': f['statement_ids'], 'lesion': f['lesion'], 'presence': f['presence'], 'lesion_words': f['lesion_words'], 'attributes': f['attributes'], 'why': f['why'], 'wording_of': sorted(home.get(w, set()))})
    return flags

def schema(onto):
    names = [L['name'] for L in onto['lesions']]
    finding = {'type': 'object', 'additionalProperties': False, 'required': ['statement_ids', 'lesion', 'lesion_words', 'presence', 'attributes', 'why'], 'properties': {'statement_ids': {'type': 'array', 'items': {'type': 'string'}}, 'lesion': {'type': 'string', 'enum': names}, 'lesion_words': {'type': 'string'}, 'presence': {'type': 'string', 'enum': ['present', 'absent', 'not assessable']}, 'attributes': {'type': 'array', 'items': {'type': 'object', 'additionalProperties': False, 'required': ['attribute', 'value'], 'properties': {'attribute': {'type': 'string'}, 'value': {'type': 'string'}}}}, 'why': {'type': 'string'}}}
    unplaced = {'type': 'object', 'additionalProperties': False, 'required': ['statement_id', 'words', 'why'], 'properties': {'statement_id': {'type': 'string'}, 'words': {'type': 'string'}, 'why': {'type': 'string'}}}
    return {'type': 'object', 'additionalProperties': False, 'required': ['findings', 'unplaced'], 'properties': {'findings': {'type': 'array', 'items': finding}, 'unplaced': {'type': 'array', 'items': unplaced}}}
