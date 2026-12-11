"""PER-713 comparator: hold extracted LM statements fixed across every model."""
import copy
import json
from pathlib import Path
from mapping import map_reports as mapper, map_groups as grouping
from mapping import resolve_contradictions as contradiction, resolve_lacking as lacking, targets
from mapping.pipeline import lacking_prompt, resolve_findings
ROOT = Path(__file__).resolve().parents[2]

def run_statements(lm, statements, call, ontology=None, reference_dir=None):
    """Shared LM text and statements -> mapping -> resolution -> groups -> targets.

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
    if not isinstance(lm, str) or not isinstance(statements, list) or any(not isinstance(s, str) or not s or s not in lm for s in statements):
        raise ValueError('Supply unchanged extracted statements with verbatim evidence in the shared LM text')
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
    from mapping.matrix import labels_for
    return {'targets': result, 'probe_labels': labels_for(onto, result), 'trace': trace, 'resolve_off_scale': resolve_off, 'errors': errors}
