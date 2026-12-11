"""Portable source-derived scientific functions; see PROVENANCE.json."""
import json, re, collections
from pathlib import Path
T = Path(__file__).parent / "prompts"

def dropped_text(dropped):
    scale = lambda a: '; '.join((v['value'] for v in a['values'])) if a['type'] != 'numeric' else 'a number'
    return '\n'.join((f"- {a['lesion']}: {a['attribute']} ({a['type']}{(', unit ' + a['unit'] if a['unit'] else '')}): {a['definition']} Scale: {scale(a)}" for a in dropped['attributes']))

def schema(onto, dropped):
    names = [L['name'] for L in onto['lesions']]
    seen = {'type': 'array', 'items': {'type': 'object', 'additionalProperties': False, 'required': ['lesion', 'attribute', 'value'], 'properties': {'lesion': {'type': 'string', 'enum': sorted({a['lesion'] for a in dropped['attributes']})}, 'attribute': {'type': 'string', 'enum': sorted({a['attribute'] for a in dropped['attributes']})}, 'value': {'type': 'string'}}}}
    vals = {'type': 'array', 'items': {'type': 'object', 'additionalProperties': False, 'required': ['attribute', 'value'], 'properties': {'attribute': {'type': 'string'}, 'value': {'type': 'string'}}}}
    finding = {'type': 'object', 'additionalProperties': False, 'required': ['lesion', 'presence', 'attributes'], 'properties': {'lesion': {'type': 'string', 'enum': names}, 'presence': {'type': 'string', 'enum': ['present', 'absent', 'not assessable']}, 'attributes': vals}}
    attr = {'type': 'object', 'additionalProperties': False, 'required': ['attribute', 'type', 'definition', 'scale', 'value_here'], 'properties': {'attribute': {'type': 'string'}, 'type': {'type': 'string', 'enum': ['ordinal', 'nominal', 'numeric', 'binary']}, 'definition': {'type': 'string'}, 'scale': {'type': 'array', 'items': {'type': 'object', 'additionalProperties': False, 'required': ['value', 'definition'], 'properties': {'value': {'type': 'string'}, 'definition': {'type': 'string'}}}}, 'value_here': {'type': ['string', 'null']}}}
    proposal = {'type': 'object', 'additionalProperties': False, 'required': ['lesion', 'kind_of', 'definition', 'attributes'], 'properties': {'lesion': {'type': 'string'}, 'kind_of': {'type': 'array', 'items': {'type': 'string'}}, 'definition': {'type': ['string', 'null']}, 'attributes': {'type': 'array', 'items': attr}}}
    return {'type': 'object', 'additionalProperties': False, 'required': ['decision', 'finding', 'original', 'proposal', 'dropped_seen', 'new_wording', 'reason'], 'properties': {'original': {'type': ['string', 'null'], 'enum': ['keep', 'replace', None]}, 'decision': {'type': 'string', 'enum': ['fits', 'value lacking', 'attribute lacking', 'lesion lacking', 'not a glomerular lesion']}, 'finding': {'anyOf': [finding, {'type': 'null'}]}, 'proposal': {'anyOf': [proposal, {'type': 'null'}]}, 'dropped_seen': seen, 'new_wording': {'type': ['string', 'null']}, 'reason': {'type': 'string'}}}
