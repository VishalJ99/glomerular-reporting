import json
from pathlib import Path
from .pipeline import run_statements
from .scoring import reviewed_report_metrics


def test_shared_statements_skip_extraction_and_reuse_mapping_stages():
    root=Path(__file__).resolve().parents[2]
    replay=json.loads((root/'mapping/examples/replay.json').read_text())
    statement=replay['statements'][0]['findings'][0]['evidence'][0]
    calls=[];offsets={}
    def call(stage, system, user, schema):
        assert stage not in ('sections','parts','statements')
        calls.append(stage)
        index=offsets.get(stage,0);offsets[stage]=index+1
        return replay[stage][index]
    result=run_statements(statement,[statement],call)
    assert calls==['mapper','groups']
    assert result['probe_labels']['N']==4


def test_audited_direct_finding_metric_does_not_upward_close():
    lesion='Synthetic lesion'
    shown={'lesion':lesion,'presence':'present','attrs':[]}
    verdict={'report':True,'mapped_statements':{'F1':{'done':True}},
             'f':{'thread':{'shown':shown,'lesion':'exact','presence':'exact'}}}
    report={'stmts':[{'id':'F1'}], 'threads':[{'kind':'finding','k':'thread','final':shown,'sids':['F1']}]}
    prediction={'findings':[{'lesion':lesion,'presence':'present','values':[],
                              'statement_ids':['F1'],'from':'mapper'}], 'groups':[]}
    out=reviewed_report_metrics(['synthetic'],{'synthetic':verdict},{'synthetic':report},{'synthetic':prediction})
    assert out['clinical_reviewed_complete_report_subset']['lesion_prf']['micro']['f1']==1
    assert out['verified_exact_thread_recovery']['recall']==1
