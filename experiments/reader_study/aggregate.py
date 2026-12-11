"""Portable reconstruction of the paper's blinded reader-study aggregation.

Rubric/storage/blind ordering come from the original review app. Grouped draws
reuse the released held-out report scorer. This is not the original UI service.
"""
import hashlib
import numpy as np
from experiments.reports.scoring import patient_weights
from splits.grouped import scanner_sensitivity

SYSTEMS=('best_probe','best_zeroshot','best_vlm_ont')
TIERS={1:'Sign-out ready',2:'Minor edits',3:'Major edits',4:'Start over'}


def blind_order(rater, biopsy, systems):
    """Original build_data.candidates ordering, without clinical content."""
    return sorted(systems,key=lambda sid:hashlib.sha256(f'{rater}|{biopsy}|{sid}'.encode()).hexdigest())


def normalize(state, *, deck='structured', assignments=None):
    """Read original snapshot or JSON export; optionally resolve private A/B/C maps."""
    records=state.get('records',state.get('rows',[]))
    records=list(records.values()) if isinstance(records,dict) else records
    preferences=state.get('preferences',[])
    if isinstance(preferences,dict):
        preferences=[row for key,row in preferences.items() if key.startswith(deck+'|')]
    def system(biopsy,sid):
        return assignments[biopsy][sid] if assignments and sid!='none' else sid
    ratings={}
    for row in records:
        if row.get('deck',deck)!=deck:
            continue
        biopsy=row['biopsy'];sid=system(biopsy,row['system_id'])
        if (biopsy,sid) in ratings:
            raise ValueError('Duplicate rating for one case/system')
        ratings[biopsy,sid]={'verdict':row.get('verdict'), 'contradictory':row.get('contradictory',False)}
    picks={}
    for row in preferences:
        if row.get('deck',deck)!=deck or row.get('system_id') is None:
            continue
        biopsy=row['biopsy']
        if biopsy in picks:
            raise ValueError('Duplicate preference for one case')
        picks[biopsy]=system(biopsy,row['system_id'])
    return ratings,picks


def _rate(values,weights):
    samples=weights@np.asarray(values,dtype=float)/weights.sum(1)
    return {'count':int(np.sum(values)),'denominator':len(values),'proportion':float(samples[0]),
            'ci95':np.percentile(samples[1:],[2.5,97.5]).tolist()}


def aggregate(state, cohort, *, systems=SYSTEMS, deck='structured', assignments=None, draws=1000):
    """Full-cohort components first; primary, alternate-scanner and all-scan views.

    Every selected crop-bearing case must have all system tiers and exactly one
    preference. Cleared/missing values cause an error, not a negative verdict.
    """
    if draws<1:
        raise ValueError('At least one bootstrap draw required')
    rows=cohort['rows'];split={row['biopsy']:row['split'] for row in rows}
    sensitivity=scanner_sensitivity(rows,pairs=cohort.get('pairs',()),split=split)
    ratings,picks=normalize(state,deck=deck,assignments=assignments)
    subsets={'primary_philips':sensitivity['primary'],'alternate_leica':sensitivity['alternate'],
             'all_scan_entries':sorted(row['biopsy'] for row in rows if row['split']=='test' and row.get('has_crops',True))}
    results={}
    for name,ids in subsets.items():
        if not ids:
            raise ValueError('No crop-bearing selected test cases')
        for biopsy in ids:
            if picks.get(biopsy) not in (*systems,'none'):
                raise ValueError('Missing or invalid preference in selected cohort')
            for sid in systems:
                row=ratings.get((biopsy,sid),{})
                if type(row.get('verdict')) is not int or row['verdict'] not in TIERS:
                    raise ValueError('Missing or invalid editing tier in selected cohort')
                if type(row.get('contradictory')) is not bool:
                    raise ValueError('Contradictory flag must be boolean')
        weights=patient_weights([{'case_id':biopsy} for biopsy in ids],sensitivity['groups'],draws=draws,seed=42)
        per_system={}
        for sid in systems:
            grades=np.array([ratings[biopsy,sid]['verdict'] for biopsy in ids])
            per_system[sid]={'tiers':{str(tier):_rate(grades==tier,weights) for tier in TIERS},
                             'ready_plus_minor':_rate(grades<=2,weights),
                             'contradictory':_rate([ratings[biopsy,sid]['contradictory'] for biopsy in ids],weights)}
        preferences={sid:_rate([picks[biopsy]==sid for biopsy in ids],weights) for sid in (*systems,'none')}
        results[name]={'n_cases':len(ids),'n_groups':len({sensitivity['groups'][biopsy] for biopsy in ids}),
                       'n_draft_verdicts':len(ids)*len(systems),'systems':per_system,'preferences':preferences}
    return {'cohorts':results,'method':{'bootstrap_draws':draws,'seed':42,'unit':'full-cohort connected patient/repeat group',
                                      'point_weight':'one per selected scan record','ci':'unadjusted percentile95',
                                      'aggregation':'portable reconstruction; original rubric/storage/order retained'}}
