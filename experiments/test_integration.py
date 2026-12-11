import hashlib
import io
import json
import numpy as np
from PIL import Image
from experiments.vlm.prefix import Prefix
from experiments.vlm.run import build_request
from experiments.reports.scoring import bleu4, bleu_counts, text_tokens, patient_weights, sample_f1
from experiments.reports.score_saved import compare_systems
from experiments.tree.dag import build_dag
from reporting.projection import floor_records


def test_actual_vlm_prefix_and_no_secret_or_network(tmp_path):
    (tmp_path/'HE').mkdir()
    image = Image.new('RGB', (32, 32), 'white')
    out = io.BytesIO(); image.save(out, format='JPEG')
    data = out.getvalue(); (tmp_path/'HE/synthetic.jpg').write_bytes(data)
    inventory = {'synthetic': {'crops': {'HE/synthetic.jpg': {'sha256': hashlib.sha256(data).hexdigest()}}}}
    prefix = Prefix(tmp_path, 'synthetic', inventory, 'grid2x2')
    assert prefix.crop_map == {'HE#001': 'HE/synthetic.jpg'}
    assert prefix.meta['n_crops'] == prefix.meta['n_images'] == 1
    request = build_request(prefix, 'Synthetic question', 'caller-owned-model', local=False)
    assert request['provider']['zdr'] is True
    assert request['messages'][-1]['content'][-1]['text'] == 'Synthetic question'
    assert 'TL: HE#001' in json.dumps(request)


def test_report_kernel_and_shared_patient_draws():
    assert bleu4(bleu_counts(text_tokens('synthetic sample'), text_tokens('synthetic sample'))) == 1
    assert sample_f1(set(), set()) == 1
    rows = [{'case_id': 'a'}, {'case_id': 'b'}, {'case_id': 'c'}]
    weights = patient_weights(rows, {'a':'patient-one', 'b':'patient-one', 'c':'patient-two'}, draws=20)
    np.testing.assert_array_equal(weights[:, 0], weights[:, 1])
    statistics = [dict(row, has_crops=True, lesions={'Synthetic lesion': [1,0,0]},
                       counts={}, bleu_counts=None) for row in rows]
    result = compare_systems({'one': statistics, 'two': statistics},
                             {'a':'patient-one', 'b':'patient-one', 'c':'patient-two'},
                             ['Synthetic lesion'], ['Synthetic lesion'], draws=20, baseline='one')
    metric = result['paired_minus_one']['two']['finding_micro_f1_sup28']
    assert result['n_groups'] == 2 and metric['estimate'] == 0 and metric['ci95'] == [0,0]


def test_dag_unsupported_intermediate_and_conditional_probabilities():
    schema = {'keys': ['Synthetic parent', 'Synthetic intermediate', 'Synthetic child'], 'n_lesions':3,
              'supported_presence':['Synthetic parent','Synthetic child'],
              'edges':[['Synthetic parent','Synthetic intermediate'],['Synthetic intermediate','Synthetic child']]}
    dag = build_dag(schema)
    assert dag.edges == ((0,1),)
    np.testing.assert_allclose(dag.upward_max(np.array([[.2,.9]])), [[.9,.9]])
    np.testing.assert_allclose(dag.conditional_to_marginal(np.array([[.2,.9]])), [[.2,.18]])


def test_typical_floor_uses_only_development():
    rows = [{'report':'synthetic-a','labels': {'Synthetic lesion': {'presence':'present', 'amount':'Few'}}},
            {'report':'synthetic-b','labels': {'Synthetic lesion': {'presence':'present', 'amount':'Some'}}}]
    floor = floor_records(rows, {'synthetic-a':'train','synthetic-b':'validation'}, {'Synthetic lesion'})
    assert floor == {'Synthetic lesion': {'amount':'Few','attributes':[]}}
