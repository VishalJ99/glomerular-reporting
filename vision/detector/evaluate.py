#!/usr/bin/env python3
"""Locked PER-648 evaluator, using only the Python standard library.

Boxes use level-0 centre x/y and positive w/h. Region rectangles are half-open;
512px cells are [row, col]. Both predictions and truth are region-filtered.
Matching is incremental greedy, descending score, with deterministic geometric
tie ordering. PR endpoints group equal scores. AP is the area under the
all-points monotonically enveloped precision-recall curve (not COCO 101-point).
Validation chooses each IoU's F1 threshold; ties prefer the higher threshold.
Test requires a validation result and never chooses its own operating threshold.
FROC recall is micro-averaged over truth boxes; FP/slide divides by all eligible
label-complete slides, including negative slides. Cap points use observed score
endpoints without interpolation. Strata use pooled validation thresholds.
"""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

IOUS = (0.5, 0.1)
FP_CAPS = (1, 2, 5, 10)


def key(box):
    return tuple(box[k] for k in ('x', 'y', 'w', 'h'))


def iou(a, b):
    left = max(a['x'] - a['w'] / 2, b['x'] - b['w'] / 2)
    right = min(a['x'] + a['w'] / 2, b['x'] + b['w'] / 2)
    top = max(a['y'] - a['h'] / 2, b['y'] - b['h'] / 2)
    bottom = min(a['y'] + a['h'] / 2, b['y'] + b['h'] / 2)
    area = max(0, right - left) * max(0, bottom - top)
    return area / (a['w'] * a['h'] + b['w'] * b['h'] - area)


def load_boxes(path, predictions=False):
    rows = []
    with open(path) as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            fields = ('x', 'y', 'w', 'h', 'score') if predictions else ('x', 'y', 'w', 'h')
            if not isinstance(row.get('slide'), str):
                raise ValueError(f'{path}:{number}: missing string slide')
            for field in fields:
                value = row.get(field)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f'{path}:{number}: invalid {field}')
            if row['w'] <= 0 or row['h'] <= 0:
                raise ValueError(f'{path}:{number}: box dimensions must be positive')
            rows.append({k: row[k] for k in ('slide',) + fields})
    return rows


def inside(box, region):
    x, y = box['x'], box['y']
    cell = (math.floor(y / 512), math.floor(x / 512))
    return cell in region['cells'] or any(
        x0 <= x < x1 and y0 <= y < y1 for x0, y0, x1, y1 in region['rectangles'])


def prepare_regions(regions, slides, kind):
    result = {}
    for slide in slides:
        if slide not in regions or kind not in regions[slide]:
            raise ValueError(f'{slide}: missing complete-label region {kind}')
        region = regions[slide][kind]
        cells = region.get('cells', [])
        rectangles = region.get('rectangles', [])
        if any(len(c) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in c) for c in cells):
            raise ValueError(f'{slide}: invalid cells')
        for rect in rectangles:
            if (len(rect) != 4 or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in rect)
                    or rect[2] <= rect[0] or rect[3] <= rect[1]):
                raise ValueError(f'{slide}: invalid rectangle')
        if not cells and not rectangles:
            raise ValueError(f'{slide}: empty complete-label region')
        result[slide] = {'cells': set(map(tuple, cells)), 'rectangles': rectangles}
    return result


def ranked_matches(predictions, truths, cutoff):
    """Every prediction gets its match once; lower thresholds preserve matches."""
    used = defaultdict(set)
    result = []
    for prediction in sorted(predictions, key=lambda p: (-p['score'], p['slide'], key(p))):
        slide = prediction['slide']
        available = [(iou(prediction, truth), index) for index, truth in enumerate(truths[slide])
                     if index not in used[slide]]
        overlap, index = max(available, default=(-1, -1), key=lambda pair: (pair[0], -pair[1]))
        match = index if overlap >= cutoff else None
        if match is not None:
            used[slide].add(match)
        result.append((prediction, match, overlap if match is not None else None))
    return result


def pr_curve(ranked, ntruth):
    curve, tp, fp = [], 0, 0
    for index, (prediction, match, _) in enumerate(ranked):
        tp += match is not None
        fp += match is None
        if index + 1 == len(ranked) or ranked[index + 1][0]['score'] != prediction['score']:
            curve.append({'threshold': prediction['score'], 'precision': tp / (tp + fp),
                          'recall': tp / ntruth if ntruth else 0.0, 'tp': tp, 'fp': fp})
    return curve


def average_precision(curve, ntruth):
    if not ntruth:
        return None
    envelope, best = [], 0.0
    for point in reversed(curve):
        best = max(best, point['precision'])
        envelope.append(best)
    previous, area = 0.0, 0.0
    for point, precision in zip(curve, reversed(envelope)):
        area += (point['recall'] - previous) * precision
        previous = point['recall']
    return area


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0


def summarise(ranked, truths, slides, threshold):
    details = {slide: {'tp': [], 'fp': [], 'missed': []} for slide in slides}
    matched = defaultdict(set)
    overlaps = []
    for prediction, match, overlap in ranked:
        if threshold is None or prediction['score'] < threshold:
            continue
        slide = prediction['slide']
        if match is None:
            details[slide]['fp'].append(prediction)
        else:
            truth = truths[slide][match]
            details[slide]['tp'].append({'prediction': prediction, 'truth': truth, 'iou': overlap})
            matched[slide].add(match)
            overlaps.append(overlap)
    for slide in slides:
        details[slide]['missed'] = [truth for i, truth in enumerate(truths[slide]) if i not in matched[slide]]
    tp = sum(len(d['tp']) for d in details.values())
    fp = sum(len(d['fp']) for d in details.values())
    fn = sum(len(d['missed']) for d in details.values())
    errors = [len(details[s]['tp']) + len(details[s]['fp']) - len(truths[s]) for s in slides]
    metrics = {'threshold': threshold, 'precision': tp / (tp + fp) if tp + fp else 0.0,
               'recall': tp / (tp + fn) if tp + fn else 0.0, 'f1': f1(tp, fp, fn),
               'mean_iou': sum(overlaps) / len(overlaps) if overlaps else None,
               'tp': tp, 'fp': fp, 'fn': fn,
               'count_mae': sum(map(abs, errors)) / len(errors) if errors else None,
               'count_bias': sum(errors) / len(errors) if errors else None}
    return metrics, details


def froc(ranked, ntruth, nslides, validation=None, recall_target=None):
    """Descriptive curve plus operating points fixed exclusively on validation.

    A null threshold is an explicit predict-nothing operating point. The pooled
    validation FP budget is not a guarantee for test or individual stains.
    """
    curve = [{'threshold': None, 'precision': 0.0, 'recall': 0.0, 'tp': 0, 'fp': 0}]
    curve.extend(pr_curve(ranked, ntruth))
    for point in curve:
        point['fn'] = ntruth - point['tp']
        point['fp_per_slide'] = point['fp'] / nslides

    def threshold_rank(point):
        return math.inf if point['threshold'] is None else point['threshold']

    def best_at_cap(cap):
        return max((p for p in curve if p['fp_per_slide'] <= cap),
                   key=lambda p: (p['recall'], -p['fp'], threshold_rank(p)))

    def at_threshold(threshold):
        if threshold is not None and (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                                      or not math.isfinite(threshold)):
            raise ValueError('invalid validation FROC threshold')
        chosen = curve[0]
        if threshold is not None:
            for point in curve[1:]:
                if point['threshold'] >= threshold:
                    chosen = point
        return {**chosen, 'threshold': threshold}

    descriptive = {str(cap): dict(best_at_cap(cap)) for cap in FP_CAPS}
    operating = {str(cap): at_threshold(validation['at_fp_per_slide'][str(cap)]['threshold'])
                 if validation is not None else dict(descriptive[str(cap)]) for cap in FP_CAPS}
    phase2 = None
    if validation is not None and validation.get('phase2') is not None:
        selected = validation['phase2']
        phase2 = {'recall_target': selected['recall_target'],
                  'validation_feasible': selected.get('validation_feasible', selected['feasible']),
                  'feasible': False, 'point': None}
        if selected['point'] is not None:
            phase2['point'] = at_threshold(selected['point']['threshold'])
            phase2['feasible'] = phase2['point']['recall'] >= selected['recall_target']
    elif recall_target is not None:
        available = [p for p in curve if p['recall'] >= recall_target]
        selected = min(available, key=lambda p: (p['fp'], -p['recall'], -threshold_rank(p))) if available else None
        phase2 = {'recall_target': recall_target, 'feasible': selected is not None, 'point': selected}
    return {'curve': curve, 'at_fp_per_slide': operating,
            'descriptive_at_fp_per_slide': descriptive, 'phase2': phase2,
            'operating_threshold_source': 'validation', 'slides': nslides, 'truth': ntruth}


def evaluate(predictions, boxes, regions, split, subset, thresholds=None, validation_froc=None, recall_target=None):
    if subset not in ('val', 'test'):
        raise ValueError('subset must be val or test')
    if subset == 'test' and thresholds is None:
        raise ValueError('test requires validation-selected thresholds')
    if subset == 'test' and validation_froc is None:
        raise ValueError('test requires validation-selected FROC thresholds')
    if recall_target is not None and (subset != 'val' or not 0 <= recall_target <= 1):
        raise ValueError('recall target must be in [0,1] and selected on validation')
    partitions = ('val', 'validation') if subset == 'val' else ('test',)
    metadata = {s: m for s, m in split['slides'].items()
                if m['split'] in partitions and m.get('eligible', True)}
    if not metadata:
        raise ValueError(f'split has no {subset} slides')
    for prediction in predictions:
        if prediction['slide'] not in split['slides']:
            raise ValueError(f"prediction slide absent from split: {prediction['slide']}")
    complete = prepare_regions(regions, metadata, 'human' if subset == 'test' else 'merged')
    selected_predictions = [p for p in predictions if p['slide'] in metadata and inside(p, complete[p['slide']])]
    truths = {s: [] for s in metadata}
    for truth in boxes:
        if truth['slide'] in metadata and inside(truth, complete[truth['slide']]):
            truths[truth['slide']].append(truth)
    truths = {s: sorted(rows, key=key) for s, rows in truths.items()}
    output = {'schema_version': 1, 'subset': subset, 'split_version': split.get('version'),
              'evaluator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'ap_method': 'all-points precision-envelope; equal-score endpoints grouped',
              'thresholds': {}, 'metrics': {}, 'curves': {}, 'froc': {}, 'slides': [], 'breakdowns': {}}
    all_details = {}
    rankings = {}
    for cutoff in IOUS:
        name = str(cutoff)
        ranked = ranked_matches(selected_predictions, truths, cutoff)
        rankings[name] = ranked
        ntruth = sum(map(len, truths.values()))
        curve = pr_curve(ranked, ntruth)
        if thresholds is None:
            threshold = max(curve, key=lambda p: (f1(p['tp'], p['fp'], ntruth - p['tp']), p['threshold']))['threshold'] if curve else 1.0
        else:
            threshold = thresholds[name]
            if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
                raise ValueError(f'invalid validation threshold at IoU {name}')
        metrics, details = summarise(ranked, truths, metadata, threshold)
        metrics['ap'] = average_precision(curve, ntruth)
        output['thresholds'][name] = threshold
        output['metrics'][name] = metrics
        output['curves'][name] = curve
        output['froc'][name] = froc(ranked, ntruth, len(metadata),
                                    validation_froc[name] if validation_froc else None, recall_target)
        all_details[name] = details
    for slide, meta in sorted(metadata.items()):
        d = all_details['0.5'][slide]
        count = len(d['tp']) + len(d['fp'])
        output['slides'].append({'slide': slide, **{k: meta.get(k, 'unknown') for k in ('stain', 'scanner', 'group')},
                                 'truth_count': len(truths[slide]), 'prediction_count': count,
                                 'count_error': count - len(truths[slide]),
                                 'matches': {name: details[slide] for name, details in all_details.items()}})
    for field in ('stain', 'scanner'):
        output['breakdowns'][field] = {}
        for value in sorted({str(m.get(field, 'unknown')) for m in metadata.values()}):
            members = {s: m for s, m in metadata.items() if str(m.get(field, 'unknown')) == value}
            metrics = {}
            for name, ranked in rankings.items():
                selected = [r for r in ranked if r[0]['slide'] in members]
                metrics[name], _ = summarise(selected, truths, members, output['thresholds'][name])
                nt = sum(len(truths[s]) for s in members)
                metrics[name]['ap'] = average_precision(pr_curve(selected, nt), nt)
                metrics[name]['froc'] = froc(selected, nt, len(members), output['froc'][name])
            output['breakdowns'][field][value] = metrics
    output['counts'] = {'slides': len(metadata), 'truth': sum(map(len, truths.values())),
                        'predictions_in_region': len(selected_predictions),
                        'predictions_outside_region': sum(p['slide'] in metadata for p in predictions) - len(selected_predictions)}
    return output


def self_test():
    def box(slide='a', x=100, score=None):
        result = {'slide': slide, 'x': x, 'y': 100, 'w': 20, 'h': 20}
        if score is not None:
            result['score'] = score
        return result
    split = {'version': 'synthetic', 'slides': {'a': {'split': 'validation', 'stain': 'PAS'}, 'b': {'split': 'test'}}}
    regions = {s: {k: {'cells': [[0, 0]], 'rectangles': []} for k in ('human', 'merged')} for s in ('a', 'b')}
    truth = [box(), box(x=200), box('b')]
    predictions = [box(score=.9), box(score=.8), box(x=200, score=.7), box(x=700, score=1), box('b', score=.9)]
    result = evaluate(predictions, truth, regions, split, 'val')
    assert math.isclose(result['metrics']['0.5']['ap'], 5 / 6)
    assert result['metrics']['0.5']['tp'] == 2 and result['metrics']['0.5']['fp'] == 1
    assert result['counts']['predictions_outside_region'] == 1
    assert len(result['slides']) == 1 and result['slides'][0]['slide'] == 'a'
    test = evaluate(predictions, truth, regions, split, 'test', result['thresholds'], result['froc'])
    assert test['thresholds'] == result['thresholds'] and test['metrics']['0.5']['ap'] == 1
    try:
        evaluate(predictions, truth, regions, split, 'test')
    except ValueError:
        pass
    else:
        raise AssertionError('test threshold leakage guard failed')
    tied = evaluate([box(score=.5), box(x=300, score=.5)], [box()], regions, split, 'val')
    assert len(tied['curves']['0.5']) == 1 and tied['metrics']['0.5']['ap'] == .5
    shifted = evaluate([box(x=112, score=.5)], [box()], regions, split, 'val')
    assert shifted['metrics']['0.5']['tp'] == 0 and shifted['metrics']['0.1']['tp'] == 1
    empty = evaluate([], [box()], regions, split, 'val')
    assert empty['metrics']['0.5']['ap'] == 0 and empty['metrics']['0.5']['fn'] == 1
    negative = evaluate([box(score=.3)], [], regions, split, 'val')
    assert negative['metrics']['0.5']['ap'] is None and negative['metrics']['0.5']['fp'] == 1
    assert inside(box(x=511), {'cells': {(0, 0)}, 'rectangles': []})
    assert not inside(box(x=512), {'cells': {(0, 0)}, 'rectangles': []})
    assert inside(box(x=100), {'cells': set(), 'rectangles': [[100, 0, 101, 200]]})
    # Highest-score match is retained at every operating threshold, even if a
    # lower-score prediction has greater IoU with the same truth.
    ranked = ranked_matches([box(x=104, score=.9), box(score=.8)], {'a': [box()]}, .5)
    assert ranked[0][1] == 0 and ranked[1][1] is None
    split['slides']['companion'] = {'split': 'test', 'eligible': False}
    assert len(evaluate(predictions, truth, regions, split, 'test', result['thresholds'], result['froc'])['slides']) == 1
    # Score ties cannot be split to sneak beneath a FP cap. Test points retain
    # the validation threshold even when their realised FP rate exceeds the cap.
    val_ranked = ranked_matches([box(score=.9)] + [box(x=300 + i * 30, score=.8) for i in range(3)]
                                + [box(x=200, score=.8)], {'a': [box(), box(x=200)]}, .1)
    vf = froc(val_ranked, 2, 1, recall_target=.9)
    assert vf['at_fp_per_slide']['2']['recall'] == .5
    assert vf['at_fp_per_slide']['5']['recall'] == 1
    assert vf['phase2']['feasible'] and vf['phase2']['point']['fp_per_slide'] == 3
    tf = froc(val_ranked, 2, 1, vf)
    assert tf['at_fp_per_slide']['2']['threshold'] == .9
    test_ranked = ranked_matches([box(score=.9)] + [box(x=300 + i * 30, score=.95) for i in range(3)],
                                 {'a': [box(), box(x=200)]}, .1)
    fixed = froc(test_ranked, 2, 1, vf)
    assert fixed['at_fp_per_slide']['2']['fp_per_slide'] == 3
    assert fixed['descriptive_at_fp_per_slide']['2']['fp_per_slide'] == 0
    assert not froc(val_ranked[:1], 2, 1, recall_target=.9)['phase2']['feasible']
    assert empty['froc']['0.1']['at_fp_per_slide']['10']['threshold'] is None
    print('evaluate.py self-test passed (AP, ties, greedy matching, regions, empty sets, val/test isolation)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--predictions', type=Path)
    parser.add_argument('--boxes', type=Path, help='merged boxes.jsonl; required for validation')
    parser.add_argument('--truth', type=Path, help='human-only truth.jsonl; required for test')
    parser.add_argument('--regions', type=Path)
    parser.add_argument('--split', type=Path)
    parser.add_argument('--subset', choices=('val', 'test'))
    parser.add_argument('--thresholds', type=Path, help='validation metrics JSON; required for test')
    parser.add_argument('--recall-target', type=float, help='validation phase 2 absolute recall floor, e.g. phase-1 best minus 0.01')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    for name in ('predictions', 'regions', 'split', 'subset', 'out'):
        if getattr(args, name) is None:
            parser.error(f'--{name} required')
    if args.subset == 'val' and (args.boxes is None or args.thresholds is not None):
        parser.error('validation requires --boxes and chooses its own thresholds')
    if args.subset == 'test' and (args.truth is None or args.thresholds is None):
        parser.error('test requires --truth and --thresholds validation-result.json')
    if args.recall_target is not None and (args.subset != 'val' or not 0 <= args.recall_target <= 1):
        parser.error('--recall-target must be in [0,1] and used only for validation')
    thresholds = None
    validation = None
    if args.thresholds:
        validation = json.loads(args.thresholds.read_text())
        if validation.get('subset') != 'val':
            parser.error('--thresholds must be a validation result')
        current_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        if validation.get('evaluator_sha256') != current_hash:
            parser.error('validation result uses a different evaluator')
        thresholds = validation['thresholds']
    split = json.loads(args.split.read_text())
    if validation is not None and validation.get('split_version') != split.get('version'):
        parser.error('validation and test split versions differ')
    result = evaluate(load_boxes(args.predictions, True), load_boxes(args.truth if args.subset == 'test' else args.boxes),
                      json.loads(args.regions.read_text()), split, args.subset, thresholds,
                      validation['froc'] if validation is not None else None, args.recall_target)
    input_paths = {'predictions': args.predictions, 'truth' if args.subset == 'test' else 'boxes': args.truth if args.subset == 'test' else args.boxes,
                   'regions': args.regions, 'split': args.split}
    if args.thresholds:
        input_paths['validation_result'] = args.thresholds
    result['input_sha256'] = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in input_paths.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'subset': args.subset, 'metrics': result['metrics'], 'out': str(args.out)}, allow_nan=False))


if __name__ == '__main__':
    main()
