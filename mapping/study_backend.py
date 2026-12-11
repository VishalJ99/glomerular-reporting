"""Optional historical frozen-mapping transport; no import-time calls or logs.

Claude subscription routing is adapted from tools/discovery/llm.py. OpenRouter
Messages routing preserves required ZDR/schema/effort fields from the recorded
fallback. Raw-extraction stages require explicit user-selected model settings.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

FROZEN={
    'mapper':('claude-haiku-5-5','anthropic/claude-haiku-5.5','xhigh',64000),
    'groups':('claude-haiku-5-5','anthropic/claude-haiku-5.5','xhigh',64000),
    'lacking':('claude-opus-5-5','anthropic/claude-opus-5.5','high',32000),
    'contradictions':('claude-opus-5-5','anthropic/claude-opus-5.5','high',32000),
}
PROVIDER={'zdr':True,'data_collection':'deny','require_parameters':True,'allow_fallbacks':False}


def stage_settings(stage):
    if stage in FROZEN:
        return FROZEN[stage]
    if stage not in ('sections','parts','statements'):
        raise ValueError('Unknown mapping stage')
    prefix='MAPPING_STATEMENTS' if stage=='statements' and os.environ.get('MAPPING_STATEMENTS_MODEL') else 'MAPPING_EXTRACTION'
    model=os.environ.get(prefix+'_MODEL');effort=os.environ.get(prefix+'_EFFORT')
    if not model or effort not in ('off','low','medium','high','xhigh'):
        raise ValueError('Raw extraction requires explicit MAPPING_EXTRACTION_MODEL/EFFORT (and optional MAPPING_STATEMENTS_MODEL/EFFORT)')
    router={'claude-haiku-5-5':'anthropic/claude-haiku-5.5','claude-opus-5-5':'anthropic/claude-opus-5.5'}.get(model,model)
    cap=int(os.environ.get(prefix+'_MAX_TOKENS','64000' if stage=='statements' else '4000'))
    return model,router,effort,cap


def _validate(value,schema):
    try:
        from jsonschema import validate
        validate(value,schema)
    except Exception:
        raise RuntimeError('Structured mapping response failed schema validation') from None
    return value



class AuthenticationError(RuntimeError):
    """The CLI explicitly rejected its authentication; provider text is withheld."""


def _auth_failure(result):
    if not isinstance(result,dict):
        return False
    diagnostic=json.dumps({key:result.get(key) for key in ('error','errors','result')},ensure_ascii=True)
    return bool(re.search(r'oauth.{0,60}(?:expired|invalid)|authentication[ _-](?:error|failed|failure)|invalid_api_key|invalid_grant|expired_token|token_expired|unauthenticated',diagnostic,re.I))


def _claude(settings,system,user,schema):
    model,_,effort,max_tokens=settings
    if effort=='off':
        raise ValueError('Claude CLI cannot reproduce reasoning-off splitter routing; choose a supported effort or OpenRouter off')
    runtime=os.environ.get('MAPPING_STUDY_TMPDIR')
    if not runtime:
        raise ValueError('Set MAPPING_STUDY_TMPDIR to a private temporary directory')
    Path(runtime).mkdir(parents=True,exist_ok=True,mode=0o700)
    env={k:v for k,v in os.environ.items() if k not in ('CLAUDECODE','CLAUDE_CODE_ENTRYPOINT','ANTHROPIC_API_KEY','ANTHROPIC_AUTH_TOKEN')}
    env.update(CLAUDE_CODE_DISABLE_AUTO_MEMORY='1',CLAUDE_CODE_DISABLE_CLAUDE_MDS='1',CLAUDE_CODE_MAX_OUTPUT_TOKENS=str(max_tokens))
    with tempfile.TemporaryDirectory(prefix='mapping-',dir=runtime) as work:
        path=Path(work)/'system.txt';path.write_text(system);path.chmod(0o600)
        cmd=[os.environ.get('MAPPING_CLAUDE_BIN','claude'),'-p','--model',model,'--effort',effort,
             '--system-prompt-file',str(path),'--tools','','--setting-sources','','--strict-mcp-config',
             '--no-session-persistence','--output-format','json','--json-schema',json.dumps(schema)]
        try:
            response=subprocess.run(cmd,input=user,cwd=work,env=env,capture_output=True,text=True,
                                    timeout=float(os.environ.get('MAPPING_STUDY_TIMEOUT','1200')))
        except (OSError,subprocess.TimeoutExpired):
            raise RuntimeError('Claude CLI unavailable or timed out; no fallback used') from None
        try:
            result=json.loads(response.stdout)
        except (ValueError,TypeError):
            result=None
        if (response.returncode or isinstance(result,dict) and result.get('is_error')) and _auth_failure(result):
            raise AuthenticationError('Claude CLI authentication failed or expired; refresh the CLI login and retry. No fallback used.')
        if response.returncode or re.search(r'unknown.{0,30}--(?:effort|model)',response.stderr or '',re.I):
            raise RuntimeError('Claude CLI rejected the request; no fallback used')
        try:
            stop=result.get('stop_reason') or result.get('subtype')
            if result.get('is_error') or stop not in (None,'success','end_turn','tool_use','stop_sequence') or result.get('terminal_reason')=='refusal':
                raise ValueError()
            used=list((result.get('modelUsage') or {}).keys())
            if used and any(not (value==model or value.startswith(model+'-')) for value in used):
                raise ValueError()
            value=result.get('structured_output')
            if value is None:value=json.loads(result.get('result',''))
        except (ValueError,TypeError,AttributeError):
            raise RuntimeError('Claude CLI response was refused, incomplete or malformed') from None
    return _validate(value,schema)


def _router(settings,system,user,schema):
    _,model,effort,max_tokens=settings
    key=os.environ.get('OPENROUTER_API_KEY')
    if not key:
        raise ValueError('OPENROUTER_API_KEY is required for the explicitly selected OpenRouter route')
    if effort=='off':
        endpoint='https://openrouter.ai/api/v1/chat/completions'
        body={'model':model,'max_tokens':max_tokens,'temperature':0,'reasoning':{'enabled':False},
              'provider':dict(PROVIDER),'messages':[{'role':'system','content':system},{'role':'user','content':user}],
              'response_format':{'type':'json_schema','json_schema':{'name':'mapping_output','strict':True,'schema':schema}}}
    else:
        endpoint='https://openrouter.ai/api/v1/messages'
        body={'model':model,'max_tokens':max_tokens,'stream':False,'provider':dict(PROVIDER),
              'output_config':{'effort':effort,'format':{'type':'json_schema','schema':schema}},
              'system':[{'type':'text','text':system,'cache_control':{'type':'ephemeral'}}],
              'messages':[{'role':'user','content':user}]}
    request=Request(endpoint,data=json.dumps(body).encode(),headers={'Authorization':'Bearer '+key,
                    'Content-Type':'application/json','anthropic-version':'2023-06-01'})
    try:
        with urlopen(request,timeout=float(os.environ.get('MAPPING_STUDY_TIMEOUT','1200'))) as response:
            result=json.load(response)
    except (HTTPError,URLError,OSError,ValueError):
        raise RuntimeError('OpenRouter request failed; provider details discarded and no fallback used') from None
    try:
        observed=result.get('model')
        aliases={model,model.split('/')[-1],settings[0]}
        if model=='anthropic/claude-haiku-5.5':aliases|={model+'-20261007','claude-haiku-5.5-20261007'}
        if observed not in aliases:
            raise ValueError()
        if effort=='off':
            choice=result['choices'][0]
            if choice.get('finish_reason')!='stop' or choice['message'].get('refusal'):raise ValueError()
            text=choice['message']['content']
        else:
            if result.get('stop_reason')!='end_turn':raise ValueError()
            text=''.join(block['text'] for block in result['content'] if block.get('type')=='text')
        value=json.loads(text)
    except (ValueError,KeyError,TypeError):
        raise RuntimeError('OpenRouter response model, completion or structured JSON did not match the request') from None
    return _validate(value,schema)


def call(stage,system,user,schema):
    route=os.environ.get('MAPPING_STUDY_ROUTE')
    if route not in ('claude_p','openrouter_zdr'):
        raise ValueError('Explicitly select MAPPING_STUDY_ROUTE=claude_p or openrouter_zdr')
    settings=stage_settings(stage)
    return (_claude if route=='claude_p' else _router)(settings,system,user,schema)
