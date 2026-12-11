"""Explicit OpenAI-compatible transport; no requests unless called."""
import json
import os
from urllib.request import Request,urlopen

def invoke(body, *, url, key_env=None, api_format='local'):
    request = json.loads(body)
    if api_format == 'anthropic':
        if 'system' in request:
            headers={'Content-Type':'application/json','anthropic-version':'2023-06-01'}
            if key_env:headers['x-api-key']=os.environ[key_env]
            with urlopen(Request(url.rstrip('/')+'/messages',data=json.dumps(request).encode(),headers=headers),timeout=600) as response:result=json.load(response)
            if result.get('stop_reason')!='end_turn':raise ValueError('Incomplete Anthropic visual response')
            return ''.join(block.get('text','') for block in result.get('content',[]) if block['type']=='text')
        parts=[]
        for part in request['messages'][1]['content']:
            if part['type']=='image_url':
                parts.append({'type':'image','source':{'type':'base64','media_type':'image/jpeg','data':part['image_url']['url'].split(',',1)[1]}})
            else:parts.append(part)
        request={'model':'claude-opus-5-5','max_tokens':10240,'thinking':{'type':'adaptive'},'output_config':{'effort':'medium'},'system':[{'type':'text','text':request['messages'][0]['content']}],'messages':[{'role':'user','content':parts}]}
        headers={'Content-Type':'application/json','anthropic-version':'2023-06-01'}
        if key_env:headers['x-api-key']=os.environ[key_env]
        with urlopen(Request(url.rstrip('/')+'/messages',data=json.dumps(request).encode(),headers=headers),timeout=600) as response:
            result=json.load(response)
        if result.get('stop_reason')!='end_turn':raise ValueError('Incomplete Anthropic visual response')
        return ''.join(block.get('text','') for block in result.get('content',[]) if block['type']=='text')
    if api_format == 'local':
        request.pop('provider',None)
        request.pop('usage',None)
        request.pop('reasoning',None)
        for message in request['messages']:
            if isinstance(message['content'],list):
                for part in message['content']: part.pop('cache_control',None)
        request.update(seed=0,temperature=0.0,chat_template_kwargs={'enable_thinking':False})
    else:
        request['provider']={'zdr':True,'data_collection':'deny','allow_fallbacks':False}
    headers={'Content-Type':'application/json'}
    if key_env: headers['Authorization']='Bearer '+os.environ[key_env]
    with urlopen(Request(url.rstrip('/')+'/chat/completions',data=json.dumps(request).encode(),headers=headers),timeout=600) as response:
        result=json.load(response)
    choice=result['choices'][0]
    if choice.get('finish_reason') not in (None,'stop','end_turn') or choice['message'].get('refusal'):
        raise ValueError('Incomplete or refused visual response')
    return choice['message'].get('content') or ''
