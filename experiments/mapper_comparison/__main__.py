"""Run identical pre-extracted statements through an explicitly selected mapper."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen
from .pipeline import run_statements


def backend(model, endpoint, max_tokens, api_key_env):
    def call(stage, system, user, schema):
        body = {'model':model, 'temperature':0, 'max_tokens':max_tokens,
                'messages':[{'role':'system','content':system},{'role':'user','content':user}],
                'response_format':{'type':'json_schema','json_schema':{'name':'output','strict':True,'schema':schema}}}
        if 'openrouter.ai' in endpoint:
            body.update(provider={'zdr':True,'data_collection':'deny','require_parameters':True},
                        reasoning={'enabled':False,'exclude':True})
        else:
            body['chat_template_kwargs'] = {'enable_thinking':False}
        headers = {'Content-Type':'application/json'}
        key = os.environ.get(api_key_env)
        if key:
            headers['Authorization'] = 'Bearer '+key
        with urlopen(Request(endpoint.rstrip('/')+'/chat/completions',data=json.dumps(body).encode(),headers=headers),timeout=600) as response:
            result = json.load(response)
        choice = result['choices'][0]
        if choice.get('finish_reason') != 'stop' or choice['message'].get('refusal'):
            raise ValueError('Mapper response refused or incomplete')
        return json.loads(choice['message']['content'])
    return call


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='JSON lm_text + statements (already extracted)')
    parser.add_argument('--ontology', type=Path)
    parser.add_argument('--references', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replay', type=Path, help='Offline answers by stage; no provider call')
    parser.add_argument('--model')
    parser.add_argument('--endpoint', help='Explicit OpenAI-compatible /v1 endpoint')
    parser.add_argument('--max-tokens', type=int, help='Defaults to study 8000 for local Qwen4B/35B, 16000 for hosted 9B/397B')
    parser.add_argument('--api-key-env', default='MAPPER_API_KEY')
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    args.max_tokens = args.max_tokens or (8000 if args.model in ('Qwen3.5-4B', 'Qwen3.5-35B-A3B-GPTQ-Int4') else 16000)
    if args.replay:
        answers = json.loads(args.replay.read_text());offsets={}
        def call(stage, system, user, schema):
            rows=answers[stage]
            if isinstance(rows,list):
                index=offsets.get(stage,0);offsets[stage]=index+1;return rows[index]
            return rows
    else:
        if not args.model or not args.endpoint:
            parser.error('Supply --replay or --model and --endpoint')
        call=backend(args.model,args.endpoint,args.max_tokens,args.api_key_env)
    result=run_statements(data['lm_text'],data['statements'],call,
                          ontology=json.loads(args.ontology.read_text()) if args.ontology else None,
                          reference_dir=args.references)
    result['comparison_contract']={'same_model_all_stages':True,'extraction_rerun':False,
                                    'input_sha256':hashlib.sha256(args.input.read_bytes()).hexdigest(),
                                    'temperature':0,'thinking':False,'max_tokens':args.max_tokens}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
