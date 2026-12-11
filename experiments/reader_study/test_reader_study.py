import pytest
from .aggregate import aggregate,blind_order


def fixture():
    cohort={'rows':[{'biopsy':'synthetic-a','patient_group':'p1','scanner':'Leica','split':'test','has_crops':True},
                    {'biopsy':'synthetic-b','patient_group':'p1','scanner':'Philips','split':'test','has_crops':True},
                    {'biopsy':'synthetic-c','patient_group':'p2','scanner':'Leica','split':'test','has_crops':True}],
            'pairs':[['synthetic-a','synthetic-b']]}
    rows=[];preferences=[]
    for biopsy in ['synthetic-a','synthetic-b','synthetic-c']:
        for sid,tier in [('probe',2),('zero',4),('vlm',3)]:
            rows.append({'biopsy':biopsy,'system_id':sid,'verdict':tier,'contradictory':sid=='vlm','deck':'structured'})
        preferences.append({'biopsy':biopsy,'system_id':'probe','deck':'structured'})
    return {'rows':rows,'preferences':preferences},cohort


def test_tiers_preferences_and_scanner_sensitivity_keep_groups():
    state,cohort=fixture();out=aggregate(state,cohort,systems=['probe','zero','vlm'],draws=30)
    primary=out['cohorts']['primary_philips'];all_scans=out['cohorts']['all_scan_entries']
    assert primary['n_cases']==2 and all_scans['n_cases']==3 and all_scans['n_groups']==2
    assert primary['systems']['probe']['ready_plus_minor']['count']==2
    assert primary['systems']['vlm']['contradictory']['proportion']==1
    assert primary['preferences']['probe']['ci95']==[1,1]
    assert sum(x['count'] for x in primary['preferences'].values())==2
    assert 'synthetic-a' not in str(out)


def test_blind_label_resolution_and_cleared_preferences_are_not_none():
    state,cohort=fixture();assignments={row['biopsy']:{'A':'probe','B':'zero','C':'vlm'} for row in cohort['rows']}
    for row in state['rows']:row['system_id']={'probe':'A','zero':'B','vlm':'C'}[row['system_id']]
    for row in state['preferences']:row['system_id']='A'
    out=aggregate(state,cohort,systems=['probe','zero','vlm'],assignments=assignments,draws=20)
    assert out['cohorts']['primary_philips']['preferences']['probe']['count']==2
    state['preferences'][1]['system_id']=None
    with pytest.raises(ValueError,match='Missing or invalid preference'):
        aggregate(state,cohort,systems=['probe','zero','vlm'],assignments=assignments,draws=20)


def test_original_blind_order_is_reproducible():
    assert blind_order('synthetic-reader','synthetic-case',['a','b','c'])==blind_order('synthetic-reader','synthetic-case',['c','a','b'])
