"""Portable caller-owned VLM requests using the paper's exact prompts and layouts.

By default prepare requests offline. --execute calls the explicitly supplied
OpenAI-compatible endpoint; configure its model/context yourself. This adapter
omits the private benchmark's scheduling, budget/cache gates and receipt store.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import urllib.request
from . import prompts
from .prefix import Prefix
from .models import thinking_params
from .validators import validate_presence_payload, validate_attributes_payload


def build_request(prefix, suffix, model, *, max_tokens=10240, effort='off', local=True):
    body = {'model': model, 'temperature': 0, 'seed': 42, 'max_tokens': max_tokens,
            'messages': [{'role': 'system', 'content': prompts.SYSTEM_PROMPT},
                         {'role': 'user', 'content': json.loads(prefix.serialized) + [{'type': 'text', 'text': suffix}]}]}
    if local:
        body.update(thinking_params(effort))
    else:
        body['reasoning'] = {'effort': effort if effort != 'off' else 'none'}
        body['provider'] = {'zdr': True, 'data_collection': 'deny', 'require_parameters': True}
    return body


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--crops', type=Path, required=True, help='Root containing HE/, PAS/, Jones/ crop paths')
    parser.add_argument('--inventory', type=Path, required=True, help='JSON crops mapping relpath -> {sha256}')
    parser.add_argument('--ontology', type=Path)
    parser.add_argument('--schema', type=Path)
    parser.add_argument('--model', required=True)
    parser.add_argument('--layout', choices=('single', 'grid2x2', 'grid3x3'), default='grid2x2')
    parser.add_argument('--mode', choices=('direct', 'guided', 'ontology'), default='direct')
    parser.add_argument('--effort', choices=('off', 'low', 'medium', 'high'), default='off')
    parser.add_argument('--frontier', action='store_true', help='OpenRouter-style ZDR/reasoning fields')
    parser.add_argument('--max-tokens', type=int, default=10240)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--endpoint', help='Explicit OpenAI-compatible chat/completions URL')
    parser.add_argument('--api-key-env', default='VLM_API_KEY')
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text())
    prefix = Prefix(args.crops, 'case', {'case': inventory}, args.layout)
    expected_attrs = {}
    if args.mode == 'ontology':
        if args.ontology is None or args.schema is None:
            parser.error('--mode ontology requires --ontology and --schema')
        by_name, lesions, attributes, expected_attrs, _ = prompts.load_ontology_and_schema(args.ontology, args.schema)
        tasks = [('presence', lesion, prompts.build_presence_prompt(by_name[lesion])) for lesion in lesions]
        tasks += [('attributes', lesion, prompts.build_attribute_prompt(by_name[lesion], names))
                  for lesion, names in attributes.items()]
    else:
        tasks = [('direct', '', prompts.FREE_GUIDED_PROMPT if args.mode == 'guided' else prompts.FREE_MINIMAL_PROMPT)]
    results = []
    for kind, target, suffix in tasks:
        body = build_request(prefix, suffix, args.model, max_tokens=args.max_tokens,
                             effort=args.effort, local=not args.frontier)
        row = {'task': kind, 'target': target, 'prefix': prefix.meta, 'request': body}
        if args.execute:
            if not args.endpoint:
                parser.error('--execute requires --endpoint')
            headers = {'Content-Type': 'application/json'}
            key = os.environ.get(args.api_key_env)
            if key:
                headers['Authorization'] = 'Bearer ' + key
            request = urllib.request.Request(args.endpoint, data=json.dumps(body).encode(), headers=headers)
            with urllib.request.urlopen(request, timeout=600) as response:
                result = json.load(response)
            choice = result['choices'][0]
            text = choice['message']['content']
            row.update(text=text, finish_reason=choice.get('finish_reason'), usage=result.get('usage'))
            if kind == 'presence':
                row['validation'] = validate_presence_payload(text, prefix.meta['stain_counts'])
            elif kind == 'attributes':
                row['validation'] = validate_attributes_payload(text, expected_attrs[target])
        results.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
