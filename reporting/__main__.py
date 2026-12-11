"""Convert structured glomerular predictions to prompts or local Qwen paragraphs."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from .prompts import build_system_prompt
from .projection import build_findings_json, numeric_records


def load_json(path):
    return json.loads(Path(path).read_text())


def prepare_payloads(args, settings):
    if args.predictions:
        if args.schema is None or args.ontology is None:
            raise ValueError('Numeric predictions require --schema and --ontology')
        schema = load_json(args.schema)
        with np.load(args.predictions, allow_pickle=False) as arrays:
            if settings['thresholds'] == 'supplied' and 'thresholds' not in arrays:
                raise ValueError('Probe predictions require frozen thresholds')
            records = numeric_records(arrays['presence'], schema,
                                      thresholds=arrays['thresholds'] if settings['thresholds'] == 'supplied' else None,
                                      cumulative=arrays['cumulative'] if 'cumulative' in arrays else None,
                                      supported_only=settings['supported_only'])
        ontology = load_json(args.ontology)
        return [build_findings_json(row, ontology) for row in records]
    document = load_json(args.findings)
    if isinstance(document, dict) and 'findings' in document:
        return [document]
    if isinstance(document, list) and all(isinstance(row, dict) and 'findings' in row for row in document):
        return document
    if args.ontology is None:
        raise ValueError('Lesion records require --ontology (or supply an already projected findings object)')
    # A list of lesion records describes one biopsy; a mapping is lesion -> record.
    return [build_findings_json(document, load_json(args.ontology))]


def render(payloads, settings, *, generate=False, model_source=None, device='cuda'):
    rows = []
    model = tokenizer = None
    registry = load_json(Path(__file__).with_name('presets.json'))
    if generate:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        source = model_source or registry['model']
        kwargs = dict(revision=registry['revision'], local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
        model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=torch.bfloat16, **kwargs).to(device).eval()
        config = model.generation_config
        config.do_sample, config.temperature, config.top_p, config.top_k = False, None, None, None
    cache = {}
    for payload in payloads:
        messages = [{'role': 'system', 'content': build_system_prompt(payload, settings['prompt'])},
                    {'role': 'user', 'content': json.dumps(payload, indent=2)}]
        row = {'findings': payload['findings'], 'messages': messages, 'paragraph': None,
               'settings': {**settings, 'model': model_source or registry['model'],
                            'revision': registry['revision'], 'dtype': registry['dtype'],
                            'do_sample': False, 'enable_thinking': False}}
        if generate:
            key = json.dumps(messages, sort_keys=True)
            if key not in cache:
                prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                                                       add_generation_prompt=True, enable_thinking=False)
                tokens = tokenizer(prompt, return_tensors='pt', add_special_tokens=False).to(device)
                start = time.perf_counter()
                with torch.inference_mode():
                    output = model.generate(**tokens, do_sample=False, max_new_tokens=settings['max_new_tokens'])
                generated = output[0, tokens['input_ids'].shape[1]:]
                cache[key] = {'paragraph': tokenizer.decode(generated, skip_special_tokens=True).strip(),
                              'output_tokens': len(generated), 'generation_seconds': time.perf_counter() - start,
                              'reached_token_cap': len(generated) == settings['max_new_tokens']}
            row.update(cache[key])
        rows.append(row)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--findings', type=Path, help='Projected findings object or lesion records JSON')
    source.add_argument('--predictions', type=Path, help='Aligned NPZ: presence, thresholds (probe), optional cumulative')
    parser.add_argument('--schema', type=Path)
    parser.add_argument('--ontology', type=Path)
    presets = load_json(Path(__file__).with_name('presets.json'))
    parser.add_argument('--preset', choices=presets['arms'], default='best_probe')
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--generate', action='store_true', help='Load cached local Qwen and generate paragraphs')
    mode.add_argument('--prompt-only', action='store_true', help='Explicit offline mode (the default)')
    parser.add_argument('--model', help='Optional staged local snapshot directory; its weights are caller-owned')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args(argv)
    settings = presets['arms'][args.preset]
    rows = render(prepare_payloads(args, settings), settings, generate=args.generate,
                  model_source=args.model, device=args.device)
    input_path = args.predictions or args.findings
    artifact = {'preset': args.preset, 'mode': 'generated' if args.generate else 'prompt-only',
                'input_sha256': hashlib.sha256(input_path.read_bytes()).hexdigest(), 'outputs': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
