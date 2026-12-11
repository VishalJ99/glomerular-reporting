"""Offline paired scoring on saved sufficient statistics, with shared group draws."""
import argparse
import json
from pathlib import Path
from .scoring import intervals, patient_weights, score_draws


def compare_systems(systems, groups, lesions, supported, *, draws=1000, baseline=None, retained=None):
    """Use canonical full-cohort groups; optionally select a scanner/crop subset.

    systems maps system names to rows produced by scoring.case_statistics.
    Every system must contain the same selected case IDs in the same cohort.
    """
    all_scores, ordered = {}, None
    for system, raw in systems.items():
        rows = sorted([row for row in raw if row['has_crops'] and
                       (retained is None or row['case_id'] in retained)], key=lambda row: row['case_id'])
        ids = [row['case_id'] for row in rows]
        if len(set(ids)) != len(ids) or not rows:
            raise ValueError('Expected nonempty unique case IDs')
        if ordered is None:
            ordered = ids
            weights = patient_weights(rows, groups, draws, 42)
        elif ordered != ids:
            raise ValueError('System cohorts differ')
        all_scores[system] = list(score_draws(rows, weights, lesions, set(supported)))
    result = {'n_cases': len(ordered), 'n_groups': len({groups[key] for key in ordered}),
              'systems': {name: intervals(values[0], values[1:]) for name, values in all_scores.items()}}
    if baseline is not None:
        paired = {}
        for name, values in all_scores.items():
            delta = [{metric: left[metric] - right[metric]
                      if left[metric] is not None and right[metric] is not None else None for metric in left}
                     for left, right in zip(values, all_scores[baseline])]
            paired[name] = intervals(delta[0], delta[1:], paired=True)
        result['paired_minus_' + baseline] = paired
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True,
                        help='JSON systems/groups/lesions/supported; optional retained')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline')
    parser.add_argument('--draws', type=int, default=1000)
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    result = compare_systems(data['systems'], data['groups'], data['lesions'], data['supported'],
                             retained=data.get('retained'), baseline=args.baseline, draws=args.draws)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
