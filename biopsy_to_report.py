#!/usr/bin/env python3
"""One biopsy: reviewed crops/boxes or raw slides -> probe -> local report.

Standard-library command wrapper. No downloads, model execution on import, or
assumption that zero detected crops means an abnormality-negative biopsy.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STAINS = {'H&E', 'PAS', 'Jones'}


def file_path(value, base, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label}: expected a file path')
    path = Path(value).expanduser()
    if not path.is_absolute(): path = base / path
    path = path.resolve()
    if not path.is_file(): raise ValueError(f'{label}: file does not exist: {path}')
    return str(path)


def normalize(document, base, full_slide=False, allow_raw=True):
    if not isinstance(document, dict): raise ValueError('Input must be a JSON object')
    crops, slides = document.get('crops', []), document.get('slides', [])
    if not isinstance(crops, list) or not isinstance(slides, list): raise ValueError('crops/slides must be lists')
    if not crops and not slides: raise ValueError('No crop or slide inputs; no report will be generated')
    out = {'crops': [], 'slides': []}; raw = []
    for entry in crops:
        if not isinstance(entry, dict) or entry.get('stain') not in STAINS: raise ValueError('Invalid crop/stain entry')
        out['crops'].append({'path': file_path(entry.get('path'), base, 'crop'), 'stain': entry['stain']})
    for entry in slides:
        if not isinstance(entry, dict) or entry.get('stain') not in STAINS: raise ValueError('Invalid slide/stain entry')
        row = {'path': file_path(entry.get('path'), base, 'slide'), 'stain': entry['stain']}
        is_raw = 'boxes' not in entry
        raw.append(is_raw)
        if not is_raw:
            boxes = entry['boxes']
            if not isinstance(boxes, list): raise ValueError('boxes must be a list')
            for box in boxes:
                if not isinstance(box, list) or len(box) != 4 or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in box) or box[2] <= box[0] or box[3] <= box[1]:
                    raise ValueError('Invalid level-zero glomerulus box')
            row['boxes'] = boxes
        else:
            if not allow_raw: raise ValueError('Detector did not return reviewed-box form')
            if not full_slide:
                masks = [key for key in ('tissue_mask', 'foreground_grid') if entry.get(key)]
                if len(masks) != 1: raise ValueError('Each raw slide requires exactly one tissue_mask or foreground_grid, or --full-slide')
                key = masks[0]; row[key] = file_path(entry[key], base, key)
                if key == 'tissue_mask':
                    mask = json.loads(Path(row[key]).read_text())
                    if mask.get('rule', {}).get('cell_px_l0') != 512: raise ValueError('Tissue mask requires cell_px_l0=512')
                    regions = mask.get('checked_regions')
                    if not isinstance(regions, list) or not any(isinstance(r, dict) and r.get('cells') for r in regions):
                        raise ValueError('Tissue mask contains no candidate cells')
        out['slides'].append(row)
    raw_mode = any(raw)
    if raw_mode and (crops or not all(raw)): raise ValueError('Use either raw slides or reviewed crops/boxes in one run')
    if full_slide and not raw_mode: raise ValueError('--full-slide applies only to raw slides')
    if not raw_mode and not out['crops'] and not any(s['boxes'] for s in out['slides']):
        raise ValueError('Zero glomerulus crops/boxes; biopsy is unevaluable, not negative; no report generated')
    return out, raw_mode


def executable(value):
    resolved = shutil.which(value)
    if resolved is None: raise ValueError(f'Python interpreter not found: {value}')
    return resolved


def execute(args, runner=subprocess.run):
    input_path = args.input.expanduser().resolve()
    document, detect = normalize(json.loads(input_path.read_text()), input_path.parent, args.full_slide)
    lock = Path(file_path(str(args.models_lock), Path.cwd(), 'encoder lock'))
    models = args.probe_models.expanduser().resolve()
    schema = Path(file_path(str(models / 'schema.json'), Path.cwd(), 'probe schema'))
    file_path(str(models / ('thresholds_' + args.thresholds + '.npz')), Path.cwd(), 'frozen probe thresholds')
    for fold in range(5):
        for stain in range(3):
            for suffix in ('.pt', '.json'):
                file_path(str(models / f'fold{fold}-stain{stain}{suffix}'), Path.cwd(), 'fitted probe state/metadata')
    ontology = Path(file_path(str(args.ontology), Path.cwd(), 'ontology'))
    python = {stage: executable(getattr(args, stage + '_python')) for stage in ('detector', 'encoders', 'probe', 'writer')}
    if detect:
        stage1 = file_path(str(args.stage1), Path.cwd(), 'stage1 detector')
        if args.licensed_stage2 is None: raise ValueError('Raw slides require --licensed-stage2 (the trained, permissioned verifier)')
        stage2 = file_path(str(args.licensed_stage2), Path.cwd(), 'licensed stage2 verifier')
    if args.writer_model is not None and not args.writer_model.expanduser().is_dir():
        raise ValueError('--writer-model must name a locally staged snapshot directory')
    output = args.output.expanduser().resolve()
    reserved = ['input.normalized.json', 'detected-boxes.json', 'embeddings.npz', 'predictions.npz', 'writer.json', 'report.txt', 'run.json']
    if any((output / name).exists() for name in reserved): raise ValueError('Output already contains run artifacts; choose a fresh directory')
    output.mkdir(parents=True, exist_ok=True)
    manifest = {'input': str(input_path), 'route': 'raw-slides' if detect else 'reviewed', 'status': 'running', 'steps': [], 'full_slide': args.full_slide}
    def save(): (output / 'run.json').write_text(json.dumps(manifest, indent=2) + '\n')
    def step(name, command, expected):
        record = {'stage': name, 'command': command}; manifest['steps'].append(record); save()
        with (output / (name + '.log')).open('w') as log:
            result = runner(command, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, check=False)
        record['returncode'] = result.returncode; save()
        if result.returncode: raise RuntimeError(f'{name} failed; see {output / (name + ".log")}')
        if not expected.is_file(): raise RuntimeError(f'{name} did not create its declared output')
    try:
        normalized = output / 'input.normalized.json'; normalized.write_text(json.dumps(document, indent=2) + '\n')
        source = normalized
        if detect:
            source = output / 'detected-boxes.json'
            cmd = [python['detector'], '-m', 'vision.detect', '--input', str(normalized), '--stage1', stage1, '--licensed-stage2', stage2, '--work', str(output / 'detector-work'), '--output', str(source), '--device', args.detector_device]
            if args.full_slide: cmd.append('--full-slide')
            step('detect', cmd, source)
            checked, _ = normalize(json.loads(source.read_text()), output, allow_raw=False)
            source.write_text(json.dumps(checked, indent=2) + '\n')
        embeddings = output / 'embeddings.npz'
        step('embed', [python['encoders'], '-m', 'vision.embed', '--input', str(source), '--models-lock', str(lock), '--output', str(embeddings), '--device', args.encoders_device], embeddings)
        predictions = output / 'predictions.npz'
        step('probe', [python['probe'], '-m', 'vision.predict', '--embeddings', str(embeddings), '--models', str(models), '--thresholds', args.thresholds, '--output', str(predictions), '--device', args.probe_device], predictions)
        writer = output / 'writer.json'
        cmd = [python['writer'], '-m', 'reporting', '--predictions', str(predictions), '--schema', str(schema), '--ontology', str(ontology), '--preset', 'best_probe', '--output', str(writer), '--device', args.writer_device, '--prompt-only' if args.prompt_only else '--generate']
        if args.writer_model is not None: cmd += ['--model', str(args.writer_model.expanduser().resolve())]
        step('writer', cmd, writer)
        artifact = json.loads(writer.read_text()); rows = artifact.get('outputs', [])
        if len(rows) != 1: raise ValueError('Expected exactly one biopsy output from writer')
        if args.prompt_only:
            manifest['status'] = 'prompt-only'
        else:
            paragraph = rows[0].get('paragraph')
            if not isinstance(paragraph, str) or not paragraph.strip():
                raise ValueError('Writer returned empty or invalid prose; no final report emitted')
            (output / 'report.txt').write_text(paragraph.strip() + '\n')
            manifest['writer_reached_token_cap'] = bool(rows[0].get('reached_token_cap', False))
            manifest['status'] = 'complete'
        save()
    except Exception as error:
        manifest['status'] = 'failed'; manifest['error'] = str(error); save(); raise
    return manifest


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--models-lock', type=Path, required=True)
    p.add_argument('--probe-models', type=Path, required=True, help='Fitted states, schema.json and thresholds.npz')
    p.add_argument('--thresholds', choices=['original', 'refit'], default='original', help='Published development cuts or explicitly selected recovered-fit cuts')
    p.add_argument('--ontology', type=Path, default=ROOT / 'ontology/ontology_freeze_v1.json')
    p.add_argument('--stage1', type=Path, default=ROOT / 'weights/detector-stage1.pt')
    p.add_argument('--licensed-stage2', type=Path)
    p.add_argument('--full-slide', action='store_true')
    for stage, device in [('detector', 'cuda'), ('encoders', 'cuda'), ('probe', 'cpu'), ('writer', 'cuda')]:
        p.add_argument('--' + stage + '-python', default=sys.executable)
        p.add_argument('--' + stage + '-device', default=device)
    p.add_argument('--writer-model', type=Path, help='Locally staged pinned Qwen snapshot; otherwise reporting uses its offline cached pinned model')
    p.add_argument('--prompt-only', action='store_true', help='Stop with writer prompts; never emit report.txt')
    return p


def main():
    try:
        result = execute(parser().parse_args())
    except (ValueError, OSError, RuntimeError, json.JSONDecodeError) as error:
        print(str(error), file=sys.stderr); return 1
    print(result['status']); return 0

if __name__ == '__main__': sys.exit(main())
