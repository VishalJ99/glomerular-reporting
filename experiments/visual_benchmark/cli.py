"""Build or execute one biopsy's direct/prose or ontology VLM benchmark arm."""
import argparse
import copy
import importlib
import json
from pathlib import Path
from . import payload
from .local_payload import Prefix as LocalPrefix
from . import opus_payload
from .aggregate import aggregate_chunk_predictions
from .transport import invoke
from experiments.vlm import prompts,validators

HERE=Path(__file__).parent
ROOT=HERE.parents[1]

def prepare(input_path, recipe, arm, ontology_path, keys_path=None, chunk_max_crops=0):
    manifest=json.loads(Path(input_path).read_text())
    by_stain={stain:[] for stain in payload.STAIN_ORDER};inventory={}
    for stain,rows in manifest['crops'].items():
        if stain not in by_stain: raise ValueError('Unknown stain')
        for row in rows:
            file=(Path(input_path).parent/row['file']).resolve()
            if not file.is_file():raise ValueError('Missing crop file')
            relative=stain+'/'+file.name
            if relative in inventory:raise ValueError('Duplicate crop basename within stain')
            by_stain[stain].append(file);inventory[relative]={'slide':row['slide']}
    by_stain={k:sorted(v) for k,v in by_stain.items()}
    if not inventory:raise ValueError('No crops provided')
    from jsonschema import validate
    validate(manifest,json.loads((HERE/'input.schema.json').read_text()))
    config=copy.deepcopy(json.loads((HERE/'presets.json').read_text())['historical_payload_configs'][recipe])
    onto=json.loads(Path(ontology_path).read_text());entries={l['name']:l for l in onto['lesions']}
    keys=json.loads(Path(keys_path or HERE/'supported_keys.json').read_text())
    lesions=[k for k in keys if '|' not in k]
    attrs={}
    for key in keys:
        if '|' in key:
            lesion,attribute,value=key.split('|',2);attrs.setdefault(lesion,[])
            if attribute not in attrs[lesion]:attrs[lesion].append(attribute)
    tasks=[('free_minimal','__free_minimal__',prompts.FREE_MINIMAL_PROMPT)] if arm=='direct' else [('presence',l,prompts.build_presence_prompt(entries[l])) for l in lesions]
    all_suffixes=[t[2] for t in tasks]+[prompts.build_attribute_prompt(entries[l],names,[]) for l,names in attrs.items()]
    suffix=max(all_suffixes,key=len)
    def build(subset=None):
        if recipe=='opus':
            return opus_payload.Prefix(payload.subset_crops(by_stain,subset) if subset is not None else by_stain)
        if recipe in ('local','gemma','medgemma','qwen'):
            return LocalPrefix(payload.subset_crops(by_stain,subset) if subset is not None else by_stain,config['layout'])
        return payload.CachedPrefix('caller-case',config['layout'],by_stain=by_stain,crop_subset=subset,cache_bp=config.get('cache_bp',False))
    prefix=build();full_map=prefix.crop_id_map
    is_local=recipe in ('local','gemma','medgemma','qwen')
    needs_chunks=(chunk_max_crops and len(full_map)>chunk_max_crops) or (prefix.n_imgs>config['limits']['max_images'] if is_local else payload.test_payload_limits(config,config['layout'],by_stain,suffix,prefix))
    if recipe=='opus' and not chunk_max_crops:
        native_plan=opus_payload.plan(by_stain,inventory,suffix)
        geometry=[(list(cmap.values()),{**meta,'chunk_idx':i,'num_chunks':len(native_plan)},cmap) for i,(cmap,meta) in enumerate(native_plan)]
        prefixes=[build(g[0]) for g in geometry]
        return config,entries,attrs,tasks,prefixes,geometry,full_map
    if needs_chunks:
        if is_local:
            import math
            ordered=payload.stratified_crop_order(inventory,full_map.values())
            n=max(2,math.ceil(len(ordered)/(chunk_max_crops or config['limits']['max_images'])))
            geometry=[]
            for i in range(n):
                subset=ordered[i::n];part=build(subset)
                geometry.append((subset,{'chunk_idx':i,'num_chunks':n,'n_crops':part.n_crops,'n_imgs':part.n_imgs,'stain_counts':part.stain_counts,'prefix_sha256':part.prefix_sha256,'crop_map_sha256':payload.prompt_hashes_digest(part.crop_id_map)},part.crop_id_map))
        else:
            geometry=payload.plan_chunks(by_stain,inventory,config,config['layout'],suffix,build,chunk_max_crops=chunk_max_crops)
        payload.validate_chunk_maps(full_map,[g[1] for g in geometry],[g[2] for g in geometry])
        prefixes=[build(g[0]) for g in geometry]
    else:
        geometry=[(list(full_map.values()),{'chunk_idx':0,'num_chunks':1,'n_crops':prefix.n_crops},full_map)]
        prefixes=[prefix]
    return config,entries,attrs,tasks,prefixes,geometry,full_map


def benchmark(input_path, *, recipe='local', arm='direct', ontology_path=ROOT/'ontology/ontology_freeze_v1.json', keys_path=None, chunk_max_crops=0, call=None):
    config,entries,attrs,tasks,prefixes,geometry,full_map=prepare(input_path,recipe,arm,ontology_path,keys_path,chunk_max_crops)
    output={'recipe':recipe,'arm':arm,'model':config['model'],'crop_map':full_map,'chunks':[g[1] for g in geometry],'calls':[],'executed':call is not None}
    predictions=[];paragraphs=[]
    for index,prefix in enumerate(prefixes):
        presence={};attributes={}
        def one(kind,target,suffix):
            body=prefix.build_body_bytes(model=config['model'],provider_tag='caller-selected',effort=config.get('effort','off'),max_tokens=config['max_tokens'],user_suffix=suffix)
            request={'chunk':index,'kind':kind,'target':target,'payload_bytes':len(body),'prefix_sha256':prefix.prefix_sha256}
            if call is None:
                output['calls'].append(request);return None
            text=call(body,request);request['text']=text;output['calls'].append(request);return text
        for kind,target,suffix in tasks:
            text=one(kind,target,suffix)
            if text is None:continue
            if kind=='free_minimal':
                if not text.strip():raise ValueError('Empty native paragraph')
                paragraphs.append((f'chunk {index+1}/{len(prefixes)}\n' if len(prefixes)>1 else '')+text.strip())
            else:
                parsed,valid,error,meta=validators.validate_presence_payload(text,prefix.stain_counts)
                if not valid:raise ValueError(error)
                presence[target]=parsed
        if call is not None and arm=='ontology':
            for lesion,names in attrs.items():
                if not presence[lesion]['present']:continue
                expected={a['name']:[v['value'] for v in a['values']] for a in entries[lesion]['attributes'] if a['name'] in names}
                text=one('attributes',lesion,prompts.build_attribute_prompt(entries[lesion],names,presence[lesion]['evidence_crops'][:12]))
                parsed,valid,error,warnings=validators.validate_attributes_payload(text,expected)
                if not valid:raise ValueError(error)
                attributes[lesion]=parsed['attributes']
        predictions.append((presence,attributes))
    if call is not None:
        if arm=='direct':output['paragraph']='\n\n'.join(paragraphs)
        elif len(predictions)==1:output['presence'],output['attributes']=predictions[0]
        else:output['presence'],output['attributes']=aggregate_chunk_predictions(predictions,[p.n_crops for p in prefixes],[p.crop_id_map for p in prefixes],full_map)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('--recipe',choices=['local','gemma','medgemma','qwen','sol','opus','neon'],default='local')
    parser.add_argument('--arm',choices=['direct','ontology'],default='direct')
    parser.add_argument('--ontology',type=Path,default=ROOT/'ontology/ontology_freeze_v1.json')
    parser.add_argument('--keys',type=Path)
    parser.add_argument('--chunk-max-crops',type=int,default=0)
    parser.add_argument('--replay',type=Path,help='JSON list of response strings, in planned call order')
    parser.add_argument('--run',action='store_true',help='Actually invoke explicit --api-url')
    parser.add_argument('--api-url',help='OpenAI-compatible /v1 base URL')
    parser.add_argument('--api-format',choices=['local','openrouter','anthropic'],default='local')
    parser.add_argument('--key-env',help='Environment variable holding provider key')
    parser.add_argument('--model',help='Model override for caller server')
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    if args.run and args.replay:parser.error('--run and --replay are mutually exclusive')
    call=None
    if args.replay:
        answers=iter(json.loads(args.replay.read_text()));call=lambda body,meta:next(answers)
    elif args.run:
        if not args.api_url:parser.error('--run requires --api-url')
        if args.recipe=='opus' and args.api_format!='anthropic':parser.error('Opus native bytes require --api-format anthropic')
        def call(body,meta):
            if args.model:
                decoded=json.loads(body);decoded['model']=args.model;body=json.dumps(decoded).encode()
            return invoke(body,url=args.api_url,key_env=args.key_env,api_format=args.api_format)
    result=benchmark(args.input,recipe=args.recipe,arm=args.arm,ontology_path=args.ontology,keys_path=args.keys,chunk_max_crops=args.chunk_max_crops,call=call)
    if args.model:result['model']=args.model
    args.output.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
