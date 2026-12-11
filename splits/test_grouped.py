import numpy as np
import pytest
from .grouped import make_split, preferred_scans


def test_transitive_grouping_tuning_and_determinism():
    rows = [{'biopsy': f'synthetic-{i}', 'patient_group': f'patient-{i // 2}'} for i in range(40)]
    pairs = [('synthetic-1', 'synthetic-2')]
    kwargs = dict(pairs=pairs, tuning=['synthetic-0'], test_count=4, validation_count=4)
    axes = np.c_[np.ones(40), np.arange(40) % 2]
    first = make_split(rows, axes, **kwargs)
    assert first == make_split(rows, axes, **kwargs)
    assert {first['split'][f'synthetic-{i}'] for i in range(4)} == {'train'}
    for group in set(first['groups'].values()):
        ids = [key for key, value in first['groups'].items() if value == group]
        assert len({first['split'][key] for key in ids}) == 1
        assert len({first['folds'].get(key) for key in ids}) == 1
    assert sum(value == 'test' for value in first['split'].values()) == 4


def test_infeasible_counts_fail():
    rows = [{'biopsy': str(i), 'patient_group': str(i // 2)} for i in range(20)]
    with pytest.raises(ValueError, match='whole connected units'):
        make_split(rows, np.ones((20, 1)), test_count=3, validation_count=3)


def test_scanner_dedup_keeps_separate_patient_biopsies():
    rows = [{'physical_biopsy': 'synthetic-a', 'scanner': 'Leica'},
            {'physical_biopsy': 'synthetic-a', 'scanner': 'Philips'},
            {'physical_biopsy': 'synthetic-b', 'scanner': 'Leica'}]
    selected = preferred_scans(rows)
    assert len(selected) == 2 and selected[0]['scanner'] == 'Philips'


def test_full_cohort_components_before_scanner_and_crop_selection():
    from .grouped import scanner_sensitivity
    rows = [dict(biopsy='synthetic-a', patient_group='one', scanner='Leica', has_crops=True),
            dict(biopsy='synthetic-b', patient_group='two', scanner='Philips', has_crops=False),
            dict(biopsy='synthetic-c', patient_group='two', scanner='Leica', has_crops=True)]
    out = scanner_sensitivity(rows, pairs=[['synthetic-a', 'synthetic-b']])
    assert out['primary'] == ['synthetic-c']  # choose preferred before excluding missing crops
    assert out['alternate'] == ['synthetic-a', 'synthetic-c']
    assert len(set(out['groups'].values())) == 1  # bridge remains even after b is excluded
