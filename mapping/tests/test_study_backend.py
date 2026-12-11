import io
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from mapping import study_backend as backend
from mapping.pipeline import run

SCHEMA={'type':'object','additionalProperties':False,'properties':{'ok':{'type':'boolean'}},'required':['ok']}


@pytest.mark.parametrize('stage,model,effort,cap',[
    ('mapper','claude-haiku-5-5','xhigh',64000),('groups','claude-haiku-5-5','xhigh',64000),
    ('lacking','claude-opus-5-5','high',32000),('contradictions','claude-opus-5-5','high',32000)])
def test_subscription_flags_and_private_prompt_cleanup(monkeypatch,tmp_path,stage,model,effort,cap):
    monkeypatch.setenv('MAPPING_STUDY_ROUTE','claude_p')
    monkeypatch.setenv('MAPPING_STUDY_TMPDIR',str(tmp_path))
    monkeypatch.setenv('ANTHROPIC_API_KEY','invented-test-key')
    captured=[]
    def fake(cmd,**kwargs):
        assert cmd[cmd.index('--model')+1]==model and cmd[cmd.index('--effort')+1]==effort
        assert kwargs['env']['CLAUDE_CODE_MAX_OUTPUT_TOKENS']==str(cap)
        assert 'ANTHROPIC_API_KEY' not in kwargs['env']
        assert '--no-session-persistence' in cmd and '--strict-mcp-config' in cmd
        path=Path(cmd[cmd.index('--system-prompt-file')+1]);captured.append(path)
        assert path.read_text()=='invented system' and path.stat().st_mode&0o777==0o600
        return SimpleNamespace(returncode=0,stderr='',stdout=json.dumps({'subtype':'success','structured_output':{'ok':True},'modelUsage':{model:{}}}))
    monkeypatch.setattr(backend.subprocess,'run',fake)
    assert backend.call(stage,'invented system','invented user',SCHEMA)=={'ok':True}
    assert all(not path.exists() for path in captured)


def test_router_zdr_schema_effort_and_no_fallback(monkeypatch):
    monkeypatch.setenv('MAPPING_STUDY_ROUTE','openrouter_zdr');monkeypatch.setenv('OPENROUTER_API_KEY','invented-test-key')
    def fake(request,**kwargs):
        body=json.loads(request.data)
        assert request.full_url.endswith('/messages')
        assert body['provider']==backend.PROVIDER and body['provider']['allow_fallbacks'] is False
        assert body['output_config']=={'effort':'xhigh','format':{'type':'json_schema','schema':SCHEMA}}
        assert body['model']=='anthropic/claude-haiku-5.5' and body['max_tokens']==64000
        return io.StringIO(json.dumps({'model':body['model'],'stop_reason':'end_turn','content':[{'type':'text','text':'{"ok":true}'}]}))
    monkeypatch.setattr(backend,'urlopen',fake)
    assert backend.call('mapper','invented system','invented user',SCHEMA)=={'ok':True}


def test_raw_stage_configuration_and_historical_off_transport(monkeypatch):
    monkeypatch.setenv('MAPPING_STUDY_ROUTE','openrouter_zdr');monkeypatch.setenv('OPENROUTER_API_KEY','invented-test-key')
    monkeypatch.delenv('MAPPING_EXTRACTION_MODEL',raising=False);monkeypatch.delenv('MAPPING_EXTRACTION_EFFORT',raising=False)
    with pytest.raises(ValueError,match='explicit MAPPING_EXTRACTION'):
        backend.call('sections','','',SCHEMA)
    monkeypatch.setenv('MAPPING_EXTRACTION_MODEL','claude-haiku-5-5');monkeypatch.setenv('MAPPING_EXTRACTION_EFFORT','off')
    def fake(request,**kwargs):
        body=json.loads(request.data)
        assert request.full_url.endswith('/chat/completions') and body['reasoning']=={'enabled':False}
        assert body['provider']['zdr'] and body['provider']['data_collection']=='deny'
        return io.StringIO(json.dumps({'model':body['model'],'choices':[{'finish_reason':'stop','message':{'content':'{"ok":true}'}}]}))
    monkeypatch.setattr(backend,'urlopen',fake)
    assert backend.call('parts','','',SCHEMA)=={'ok':True}


def test_provider_failure_does_not_expose_response_or_retry(monkeypatch,tmp_path):
    monkeypatch.setenv('MAPPING_STUDY_ROUTE','claude_p');monkeypatch.setenv('MAPPING_STUDY_TMPDIR',str(tmp_path))
    calls=[]
    def fake(*args,**kwargs):
        calls.append(1);return SimpleNamespace(returncode=1,stderr='invented-sensitive-provider-body',stdout='')
    monkeypatch.setattr(backend.subprocess,'run',fake)
    with pytest.raises(RuntimeError) as failure:backend.call('mapper','invented system','invented user',SCHEMA)
    assert 'invented-sensitive' not in str(failure.value) and len(calls)==1


def test_preextracted_entrypoint_skips_early_stages():
    root=Path(__file__).resolve().parents[2]
    replay=json.loads((root/'mapping/examples/replay.json').read_text())
    evidence=replay['statements'][0]['findings'][0]['evidence'][0];calls=[]
    def call(stage,system,user,schema):
        calls.append(stage);return replay[stage][0]
    result=run(evidence,call,statements=[evidence])
    assert calls==['mapper','groups'] and result['probe_labels']['N']==4


@pytest.mark.parametrize('returncode,error',[
    (1,{'result':'API Error: OAuth token has expired. invented-sensitive-provider-body'}),
    (0,{'error':{'type':'authentication_error','message':'invented-sensitive-provider-body'}}),
])
def test_explicit_cli_auth_failure_has_sanitized_distinct_diagnostic(monkeypatch,tmp_path,returncode,error):
    monkeypatch.setenv('MAPPING_STUDY_ROUTE','claude_p');monkeypatch.setenv('MAPPING_STUDY_TMPDIR',str(tmp_path))
    payload={'is_error':True,'subtype':'error_during_execution',**error}
    calls=[]
    def fake(*args,**kwargs):
        calls.append(1);return SimpleNamespace(returncode=returncode,stderr='',stdout=json.dumps(payload))
    monkeypatch.setattr(backend.subprocess,'run',fake)
    with pytest.raises(backend.AuthenticationError) as failure:
        backend.call('mapper','invented system','invented user',SCHEMA)
    assert str(failure.value)=='Claude CLI authentication failed or expired; refresh the CLI login and retry. No fallback used.'
    assert 'invented-sensitive-provider-body' not in str(failure.value) and len(calls)==1
    assert not list(tmp_path.iterdir())
