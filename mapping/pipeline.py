"""Portable orchestration around the paper's source-derived mapping functions.

call(stage, system, user, schema) -> parsed JSON. Callers own transport, model
selection and consent. The included replay backend makes no model calls.
"""
import argparse
import copy
import importlib
import json
from pathlib import Path
from . import map_reports as mapper, map_groups as grouping
from . import resolve_contradictions as contradiction, resolve_lacking as lacking
from . import targets
from .sectioning import cut, cuts_schema

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = Path(__file__).parent / 'prompts'
STATEMENT_SCHEMA = {'type': 'object', 'additionalProperties': False, 'required': ['findings'], 'properties': {
    'findings': {'type': 'array', 'items': {'type': 'object', 'additionalProperties': False,
        'required': ['id', 'evidence'], 'properties': {'id': {'type': 'string'}, 'evidence': {'type': 'array', 'items': {'type': 'string'}}}}}}}
SECTIONS = ['Clinical Details', 'Macroscopic Description', 'Microscopic Description', 'Preliminary Diagnosis', 'Preliminary Comment', 'Final Diagnosis', 'Free-text Comment', 'Addendum Diagnosis', 'Addendum Comment', 'Results-Comments', 'Interpretation', 'Frozen Section Diagnosis', 'Other']
PARTS = ['specimen', 'glomeruli', 'tubulointerstitium', 'vessels', 'immunostains', 'immunofluorescence', 'electron_microscopy', 'other']
LM_PARTS = {'specimen', 'glomeruli', 'tubulointerstitium', 'vessels'}


def references(directory, names=('rps.md', 'kbc.md', 'banff.md')):
    if directory is None:
        raise ValueError('Historical resolver requires user-supplied RPS/KBC/Banff reference sections; see README.md')
    return '\n\n'.join((Path(directory) / name).read_text().strip() for name in names)


def lacking_prompt(onto, dropped, reference_dir):
    text = (PROMPTS / 'lacking.md').read_text()
    import re
    match = re.search(r'\{\{DEFINITIONS: ([^}]*)\}\}', text)
    text = text.replace(match.group(0), mapper.mapper_definitions([k.strip() for k in match.group(1).split(',')]))
    text = text.replace('{{SOURCES}}', (PROMPTS / 'prompt_parts/sources.md').read_text().strip())
    text = text.replace('{{ONTOLOGY}}', mapper.ontology_text(onto)).replace('{{DROPPED}}', lacking.dropped_text(dropped))
    return text + '\n\n' + references(reference_dir)


def extract_lm(report, call, trace):
    out = call('sections', (PROMPTS / 'sections.md').read_text(), report, cuts_schema('section', SECTIONS))
    sections, checks = cut(report, out['cuts'], 'section')
    if any(not check['in_order'] for check in checks):
        raise ValueError('Section boundary could not be placed uniquely; review section cuts')
    trace.append({'stage': 'sections', 'out': out, 'checks': checks})
    micro = ''.join(report[s:e] for label, s, e in sections if label == 'Microscopic Description')
    if not micro:
        raise ValueError('No Microscopic Description section recovered; review section cuts')
    out = call('parts', (PROMPTS / 'parts.md').read_text(), micro, cuts_schema('part', PARTS))
    parts, checks = cut(micro, out['cuts'], 'part')
    if any(not check['in_order'] for check in checks):
        raise ValueError('Method boundary could not be placed uniquely; review block cuts')
    trace.append({'stage': 'parts', 'out': out, 'checks': checks})
    lm, previous = '', None
    for label, start, end in sorted(parts, key=lambda x: x[1]):
        if label not in LM_PARTS:
            continue
        if previous is not None and start != previous:
            lm += ' '
        lm += micro[start:end]
        previous = end
    if not lm.strip():
        raise ValueError('No light-microscopy blocks recovered; review block cuts')
    return lm


def resolve_findings(onto, mapped, answers):
    """Adapted from resolve_lacking.main: keep/replace/drop, scale check, duplicate merge."""
    out = copy.deepcopy(mapped)
    settled = set()
    for item, answer in answers:
        source, original = item['source'], item['item']
        finding = answer['finding']
        if source == 'unplaced' and (finding or answer['decision'] == 'not a glomerular lesion'):
            settled.add(original['statement_id'])
        if not finding and not (source != 'unplaced' and answer['decision'] == 'not a glomerular lesion'):
            continue
        new = finding and {**finding, 'statement_ids': item['statement_ids'], 'why': 'optional Opus step: ' + answer['reason'], 'from': 'opus'}
        if source in ('off_scale', 'unlisted'):
            old = next((f for f in out['findings'] if f['lesion'] == original['lesion'] and f['statement_ids'] == original['statement_ids']), None)
            if not new:
                if old:
                    out['findings'].remove(old)
            elif old and answer.get('original') == 'keep':
                out['findings'].append(new)
            elif old:
                out['findings'][out['findings'].index(old)] = new
            else:
                out['findings'].append(new)
        else:
            out['findings'].append(new)
    off = mapper.on_scale(onto, out)
    kept, first = [], {}
    for finding in out['findings']:
        key = (finding['lesion'], finding['presence'], tuple(sorted((v['attribute'], v['value']) for v in finding['attributes'])))
        prior = first.get(key)
        if prior is not None and finding.get('from') == 'opus' and set(finding['statement_ids']) & set(prior['statement_ids']):
            prior['statement_ids'] = sorted(set(prior['statement_ids']) | set(finding['statement_ids']), key=lambda x: int(x[1:]) if x[1:].isdigit() else 0)
            continue
        first.setdefault(key, finding)
        kept.append(finding)
    out['findings'] = kept
    return out, settled, off


def run(report, call, ontology=None, reference_dir=None, statements=None):
    """Raw report -> LM blocks -> statements -> mapping -> resolution -> groups -> targets.

    Records every parsed call in the returned trace. Outputs can contain input
    report evidence and must be kept under the caller's data governance.
    """
    onto = ontology or json.loads((ROOT / 'ontology/ontology_freeze_v1.json').read_text())
    dropped = json.loads((ROOT / 'ontology/dropped_attributes.json').read_text())
    trace = []
    def ask(stage, system, user, schema):
        out = call(stage, system, user, schema)
        # All schema/shape failures stop the run; never convert failed calls to negative labels.
        from jsonschema import validate
        validate(out, schema)
        trace.append({'stage': stage, 'system': system, 'user': user, 'schema': schema, 'out': copy.deepcopy(out)})
        return out
    if statements is None:
        lm = extract_lm(report, ask, trace)
        extracted = ask('statements', (PROMPTS / 'statements.md').read_text(), lm, STATEMENT_SCHEMA)
        statements = []
        for finding in extracted['findings']:
            evidence = finding['evidence']
            if not evidence or any(not e or e not in lm for e in evidence):
                raise ValueError('Statement evidence is empty or not verbatim in LM text')
            # Historical prepare_parts_for_opus used the first evidence span for pass1 input.
            statements.append(evidence[0])
    else:
        lm = report
        if not isinstance(statements, list) or any(not isinstance(item, str) or not item or item not in lm for item in statements):
            raise ValueError('Supplied statements must be verbatim strings in the LM input')
    statement_text = '\n'.join(f'F{i+1}: {s}' for i, s in enumerate(statements))
    user = f'LIGHT MICROSCOPY TEXT\n{lm}\n\nSTATEMENTS\n{statement_text}'
    mapped = ask('mapper', mapper.compose(onto), user, mapper.schema(onto))
    off = mapper.on_scale(onto, mapped)
    unlisted = mapper.unlisted(onto, mapped)
    items = [{'source': 'unplaced', 'statement_ids': [u['statement_id']], 'item': u} for u in mapped['unplaced']]
    items += [{'source': source, 'statement_ids': u['statement_ids'], 'item': u} for source, rows in [('off_scale', off), ('unlisted', unlisted)] for u in rows]
    answers = []
    if items:
        system = lacking_prompt(onto, dropped, reference_dir)
        for item in items:
            u = item['item']
            if item['source'] == 'unplaced':
                what = f'The earlier step found no place in the list for {u["statement_id"]}: "{u["words"]}" (its reason: {u["why"]}).'
            elif item['source'] == 'unlisted':
                vals = '; '.join(v['attribute'] + ': ' + v['value'] for v in u['attributes']) or 'none'
                other = f' They are a report wording of {", ".join(u["wording_of"])}.' if u['wording_of'] else ''
                what = f'The earlier step mapped {", ".join(u["statement_ids"])} to {u["lesion"]}, {u["presence"]} (values: {vals}), from the words "{u["lesion_words"]}", which are not among that lesion\'s report wordings.{other} Its reason: {u["why"]}'
            else:
                vals = '; '.join(v['attribute'] + ': ' + v['value'] for v in u.get('other_values', [])) or 'none'
                what = f'The earlier step mapped {", ".join(u["statement_ids"])} to {u["lesion"]}, {u["presence"]}, but gave the value "{u["value"]}" for "{u["attribute"]}", which is not on that lesion\'s scale (its reason: {u["why"]}). Its other values: {vals}.'
            answer = ask('lacking', system, user + '\n\nWHAT COULD NOT BE MAPPED\n' + what, lacking.schema(onto, dropped))
            answers.append((item, answer))
    mapped, settled, resolve_off = resolve_findings(onto, mapped, answers)
    fs = mapped['findings']
    if fs:
        grouped = ask('groups', grouping.compose(), user + '\n\nFINDINGS\n' + grouping.finding_lines(fs), grouping.schema(len(fs)))
    else:
        grouped = {'groups': [dict(targets.ALL)], 'findings': []}
    if not grouped['groups']:
        raise ValueError('Group output has no all-glomeruli group')
    live = contradiction.live(fs, grouped)
    groups = copy.deepcopy(grouped['groups'])
    # Ensure each finding is placed or explicitly null, and references are real.
    ids = {g['id'] for g in groups}
    if len(ids) != len(groups) or len(grouped['findings']) != len(fs) or {p['finding'] for p in grouped['findings']} != {f'D{i+1}' for i in range(len(fs))}:
        raise ValueError('Group IDs/placements are duplicated or incomplete')
    if any(f['group'] is not None and f['group'] not in ids for f in live):
        raise ValueError('Unknown finding group')
    contradiction.cover_others(onto, groups, live, contradiction.clashes(onto, groups, live))
    clashes = contradiction.clashes(onto, groups, live)
    cleared, errors = [], []
    # Original runner prepares all decisions against this state before applying them.
    decisions = []
    for absent in dict.fromkeys(a for a, _ in clashes):
        present = [p for a, p in clashes if a == absent]
        answer = ask('contradictions', contradiction.compose(onto), contradiction.user_message(onto, lm, statements, groups, live, absent, present), contradiction.schema(onto, present))
        decisions.append((absent, present, answer))
    for absent, present, answer in decisions:
        contradiction.apply(onto, groups, live, absent, answer, present, cleared, errors)
    flagged = [{'absent': a, 'present': p} for a, p in contradiction.clashes(onto, groups, live)]
    result = targets.build(onto, {}, live, groups, {f['id']: f['group'] for f in live}, statements, sum(u['statement_id'] not in settled for u in mapped['unplaced']), cleared, flagged)
    from .matrix import labels_for
    return {'targets': result, 'probe_labels': labels_for(onto, result), 'trace': trace, 'resolve_off_scale': resolve_off, 'errors': errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument('--replay', type=Path, help='JSON object: stage -> list of parsed answers; no model calls')
    backend.add_argument('--backend', help='Importable module:function implementing call(stage, system, user, schema)')
    parser.add_argument('--references', type=Path)
    parser.add_argument('--statements', type=Path, help='Optional JSON statement list; input file is then already extracted LM text')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.replay:
        answers = json.loads(args.replay.read_text())
        def call(stage, system, user, schema):
            if not answers.get(stage):
                raise ValueError('Replay has no answer for ' + stage)
            return answers[stage].pop(0)
    else:
        module, function = args.backend.split(':', 1)
        call = getattr(importlib.import_module(module), function)
    statements = json.loads(args.statements.read_text()) if args.statements else None
    result = run(args.report.read_text(), call, reference_dir=args.references, statements=statements)
    args.output.write_text(json.dumps(result, indent=2) + '\n')

if __name__ == '__main__':
    main()
