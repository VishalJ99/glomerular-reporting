import json
from types import SimpleNamespace
import numpy as np
from .__main__ import main, prepare_payloads, render
from .projection import build_findings_json, numeric_records
from .prompts import build_system_prompt


def synthetic_schema():
    return {'keys': ['Synthetic parent', 'Synthetic child', 'Synthetic unsupported', 'Synthetic child|severity|mild'],
            'n_lesions': 3, 'supported_presence': ['Synthetic parent', 'Synthetic child', 'Synthetic child|severity|mild']}


def test_numeric_threshold_scope_unknown_and_amounts():
    records = numeric_records([[.8, .7, 1, .9]], synthetic_schema(), thresholds=[.5, .7, .5, .5],
                              cumulative=[[[.1, .1, .1], [.8, .6, .1], [.9, .9, .9]]], supported_only=True)
    assert 'Synthetic unsupported' not in records[0]
    assert records[0]['Synthetic child']['amount'] == 'Many'
    assert records[0]['Synthetic parent']['amount'] == 'Few'
    assert records[0]['Synthetic child']['attributes'] == [('severity', 'mild')]
    unknown = numeric_records([[np.nan, .8, .2, .1]], synthetic_schema(), thresholds=[.5, np.nan, .5, .5])
    assert unknown == [{}]


def test_projection_omits_parent_and_preserves_attribute_notes():
    ontology = {'lesions': [{'name': 'Synthetic parent', 'parents': []},
                            {'name': 'Synthetic child', 'parents': ['Synthetic parent']}]}
    out = build_findings_json({'Synthetic parent': {}, 'Synthetic child':
                              {'amount': 'Few', 'attributes': [('extent within a glomerulus', 'segmental')]}}, ontology)
    assert [row['lesion'] for row in out['findings']] == ['Synthetic child']
    original = build_system_prompt(out, 'original')
    revised = build_system_prompt(out, 'revised')
    assert 'never merge into ranges' not in original and 'never merge into ranges' in revised
    assert 'not how many glomeruli' in revised


def test_cli_prompt_only_and_single_row_vision_npz(tmp_path):
    schema = synthetic_schema()
    ontology = {'lesions': [{'name': key, 'parents': []} for key in schema['keys'][:3]]}
    (tmp_path/'schema.json').write_text(json.dumps(schema))
    (tmp_path/'ontology.json').write_text(json.dumps(ontology))
    np.savez(tmp_path/'prediction.npz', presence=[[.1, .9, .9, .9]], thresholds=[[.5]*4],
             cumulative=np.full((1, 3, 4), .7), anchors=np.zeros((1, 6)))
    main(['--predictions', str(tmp_path/'prediction.npz'), '--schema', str(tmp_path/'schema.json'),
          '--ontology', str(tmp_path/'ontology.json'), '--preset', 'best_probe',
          '--prompt-only', '--output', str(tmp_path/'result.json')])
    artifact = json.loads((tmp_path/'result.json').read_text())
    row = artifact['outputs'][0]
    assert artifact['mode'] == 'prompt-only' and row['paragraph'] is None
    assert row['settings']['max_new_tokens'] == 512
    assert [f['lesion'] for f in row['findings']] == ['Synthetic child']
    assert 'All' not in row['messages'][1]['content']  # amount uses lower case


def test_all_key_cumulative_axis_and_supported_zeroshot():
    schema = synthetic_schema()
    cumulative = np.zeros((1, len(schema['keys']), 4))
    cumulative[0, 1] = [.9, .8, .7, .1]
    records = numeric_records([[.1, .9, .99, .9]], schema, cumulative=cumulative, supported_only=True)
    assert 'Synthetic unsupported' not in records[0]
    assert records[0]['Synthetic child']['amount'] == 'Many'
    from .__main__ import load_json
    from pathlib import Path
    assert load_json(Path(__file__).with_name('presets.json'))['arms']['best_zeroshot']['supported_only']
