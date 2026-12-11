"""Stage images and exact prompt-plan text embeddings for the zero-shot scorer.

Requires local pinned model artifacts, never downloads. Crops use the same
physical field of view and model-card transforms as vision.embed.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .models_vl import load_vl,encode_crops,project_images
from .prompts import build_prompt_plan,unique_prompts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ontology',type=Path,required=True)
    parser.add_argument('--schema',type=Path,required=True)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--models-lock',type=Path,required=True)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--input',type=Path,help='vision.embed crop/slide JSON with explicit boxes/stains')
    source.add_argument('--features',type=Path,help='NPY: original encoder readout before zero-shot projection')
    parser.add_argument('--metadata',type=Path,required=True,help='NPZ: biopsy_idx, stain_id, det_score, folds, presence; row-aligned crop metadata')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.batch_size<1:raise ValueError('Batch size must be positive')
    config=json.loads(args.config.read_text());schema=json.loads(args.schema.read_text())
    plan,digest=build_prompt_plan(json.loads(args.ontology.read_text()),schema,config);texts=unique_prompts(plan)
    vl=load_vl(config['encoder'],args.models_lock,args.device)
    if args.features:
        images=project_images(vl,np.load(args.features,allow_pickle=False))
    else:
        from vision.embed import batches
        document=json.loads(args.input.read_text())
        chunks=[];stains=[]
        for crops,ids in batches(document,args.batch_size):chunks.append(encode_crops(vl,crops));stains.extend(ids)
        if not chunks:raise ValueError('No crops supplied')
        images=np.concatenate(chunks)
    prompt_embeddings=vl.encode_text(texts)
    with np.load(args.metadata,allow_pickle=False) as incoming:
        metadata={k:incoming[k] for k in ['biopsy_idx','stain_id','det_score','folds','presence']}
    if len(images)!=len(metadata['biopsy_idx']) or len(images)!=len(metadata['stain_id']) or len(images)!=len(metadata['det_score']):
        raise ValueError('Image rows differ from crop metadata')
    if args.input and not np.array_equal(np.asarray(stains),metadata['stain_id']):raise ValueError('Image stains differ from metadata')
    args.output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output/'matching.npz',images=images,prompt_embeddings=prompt_embeddings,**metadata)
    (args.output/'model.json').write_text(json.dumps({'encoder':config['encoder'],'temperature':vl.temperature,'learned_temperature':vl.learned_temperature,'prompt_digest':digest,'n_prompts':len(texts),'n_images':len(images)},indent=2)+'\n')
    (args.output/'prompt_manifest.json').write_text(json.dumps({'digest':digest,'texts':texts,'plan':plan},indent=2)+'\n')

if __name__=='__main__':main()
