"""Offline zero-shot matching on supplied projected crop and text embeddings.

The prompt-plan order must match the text embedding rows. Text/image encoders
are external frozen inputs; this command performs no downloads or model calls.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from .pooling import score_oof
from .prompts import build_prompt_plan, unique_prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ontology', required=True, type=Path)
    parser.add_argument('--schema', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--arrays', required=True, type=Path,
                        help='NPZ: images, prompt_embeddings, biopsy_idx, stain_id, det_score, folds, presence')
    scale=parser.add_mutually_exclusive_group(required=True)
    scale.add_argument('--temperature',type=float,help='Frozen author model logit multiplier, not its reciprocal')
    scale.add_argument('--model-metadata',type=Path,help='model.json emitted by experiments.zeroshot.encode')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    load = lambda path: json.loads(path.read_text())
    schema, config = load(args.schema), load(args.config)
    plan, digest = build_prompt_plan(load(args.ontology), schema, config)
    texts = unique_prompts(plan)
    temperature=args.temperature
    if args.model_metadata:
        metadata=load(args.model_metadata)
        if metadata['encoder']!=config['encoder'] or metadata['prompt_digest']!=digest:raise ValueError('Encoder/prompt metadata differs from scoring configuration')
        temperature=metadata['temperature']
    if not np.isfinite(temperature) or temperature<=0:raise ValueError('Expected positive finite model logit multiplier')
    with np.load(args.arrays, allow_pickle=False) as arrays:
        result = score_oof(arrays['images'], arrays['prompt_embeddings'], texts, plan, schema,
                           arrays['biopsy_idx'], arrays['stain_id'], arrays['det_score'],
                           arrays['folds'], arrays['presence'], config, temperature)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / 'oof_predictions.npz', **result)
    (args.output / 'prompt_manifest.json').write_text(json.dumps({'digest': digest, 'texts': texts, 'plan': plan}, indent=2) + '\n')


if __name__ == '__main__':
    main()
