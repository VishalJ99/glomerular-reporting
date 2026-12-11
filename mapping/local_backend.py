"""Explicit local OpenAI-compatible model adapter; no import-time requests."""
import ipaddress
import json
import os
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

# Historical roles. Available local model IDs must be explicitly configured by user.
ROLES = {'sections': 'SMALL', 'parts': 'SMALL', 'statements': 'SMALL',
         'mapper': 'SMALL', 'groups': 'SMALL', 'lacking': 'LARGE', 'contradictions': 'LARGE'}

def call(stage, system, user, schema):
    endpoint = os.environ['MAPPING_LOCAL_URL'].rstrip('/')
    parsed = urlsplit(endpoint)
    try:
        local = parsed.hostname == 'localhost' or ipaddress.ip_address(parsed.hostname).is_loopback
    except ValueError:
        local = False
    if not local or parsed.scheme not in ('http', 'https'):
        raise ValueError('MAPPING_LOCAL_URL must be an explicit loopback OpenAI-compatible /v1 URL')
    model = os.environ.get('MAPPING_MODEL_' + ROLES[stage]) or os.environ['MAPPING_MODEL']
    payload = {'model': model, 'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
               'response_format': {'type': 'json_schema', 'json_schema': {'name': 'mapping_response', 'strict': True, 'schema': schema}}}
    headers = {'Content-Type': 'application/json'}
    if os.environ.get('MAPPING_LOCAL_TOKEN'):
        headers['Authorization'] = 'Bearer ' + os.environ['MAPPING_LOCAL_TOKEN']
    request = Request(endpoint + '/chat/completions', data=json.dumps(payload).encode(), headers=headers)
    with urlopen(request, timeout=600) as response:
        choice = json.load(response)['choices'][0]
    if choice.get('finish_reason') not in (None, 'stop') or choice['message'].get('refusal'):
        raise ValueError('Local model output was refused or incomplete')
    content = choice['message'].get('content') or ''
    if content.startswith('```'):
        content = content.split('\n', 1)[1].rsplit('```', 1)[0]
    return json.loads(content)
