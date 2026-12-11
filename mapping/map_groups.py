"""Portable source-derived scientific functions; see PROVENANCE.json."""
import json, re, collections
from pathlib import Path
T = Path(__file__).parent / "prompts"
from .map_reports import definitions

READING = ('- Drop hedges on numbers', '- A limit on a number', '- A range of numbers', '- Use the sentence to recover')

def compose(template=None):
    tpl = Path(template or T / 'groups.md').read_text()
    m = re.search('\\{\\{DEFINITIONS: ([^}]*)\\}\\}', tpl)
    tpl = tpl.replace(m.group(0), definitions([k.strip() for k in m.group(1).split(',')]))
    rules = re.split('\\n(?=- )', (T / 'prompt_parts/matching_rules.md').read_text().strip())
    keep = [r for r in rules if r.startswith(READING)]
    assert len(keep) == len(READING), len(keep)
    tpl = tpl.replace('{{READING_RULES}}', 'Reading rules:\n' + '\n'.join(keep))
    assert '{{' not in tpl
    return tpl
SCHEMA = {'type': 'object', 'additionalProperties': False, 'required': ['groups', 'findings'], 'properties': {'groups': {'type': 'array', 'items': {'type': 'object', 'additionalProperties': False, 'required': ['id', 'size', 'counted_in', 'inside', 'apart_from', 'rest', 'region'], 'properties': {'id': {'type': 'string'}, 'size': {'type': ['integer', 'string', 'null']}, 'counted_in': {'type': ['string', 'null']}, 'inside': {'type': 'array', 'items': {'type': 'string'}}, 'apart_from': {'type': 'array', 'items': {'type': 'string'}}, 'rest': {'type': 'boolean'}, 'region': {'type': ['string', 'null']}}}}, 'findings': {'type': 'array', 'items': {'type': 'object', 'additionalProperties': False, 'required': ['finding', 'group'], 'properties': {'finding': {'type': 'string'}, 'group': {'type': ['string', 'null']}}}}}}

def schema(n):
    """SCHEMA with the finding field limited to this report's ids (D1..Dn), so the model cannot write the whole finding line."""
    s = json.loads(json.dumps(SCHEMA))
    s['properties']['findings']['items']['properties']['finding'] = {'type': 'string', 'enum': [f'D{i + 1}' for i in range(n)]}
    return s

def finding_lines(findings):
    out = []
    for i, f in enumerate(findings):
        vals = '; '.join((f"{a['attribute']}: {a['value']}" for a in f['attributes']))
        out.append(f"D{i + 1} (from {', '.join(f['statement_ids'])}): {f['lesion']}, {f['presence']}" + (f'; {vals}' if vals else ''))
    return '\n'.join(out)
