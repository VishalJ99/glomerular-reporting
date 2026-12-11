"""Patient- and repeat-scan-grouped splitting adapted from the study's split v2.

Inputs are already encoded clinical stratification axes, not mapped lesion targets.
Any ontology-derived axes should be passed only to development fold allocation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.probes.prepare import connected_groups, stratify_groups


def _draw(pool, n, total, sizes, axes, cohort_size, rng):
    want = total * n / cohort_size
    weights = 1 / np.maximum(want, 1)
    objective = lambda counts: float((((counts - want) ** 2) * weights).sum())
    chosen, counts, count = [], np.zeros_like(want), 0
    left = np.array(sorted(pool), dtype=int)
    tie = rng.random(len(left))
    while count < n:
        fits = sizes[left] <= n - count
        if not fits.any():
            raise ValueError(f"Cannot fill exactly {n} records with whole connected units; filled {count}")
        cost = (((counts + axes[left] - want) ** 2) * weights).sum(1) + 1e-9 * tie
        j = int(np.argmin(np.where(fits, cost, np.inf)))
        i = int(left[j])
        chosen.append(i)
        counts += axes[i]
        count += sizes[i]
        left, tie = np.delete(left, j), np.delete(tie, j)
    for _ in range(40):
        best, base = None, objective(counts)
        outside = [i for i in pool if i not in set(chosen)]
        for a in chosen:
            for b in rng.choice(outside, min(200, len(outside)), replace=False):
                if sizes[b] != sizes[a]:
                    continue
                value = objective(counts - axes[a] + axes[b])
                if value < base - 1e-12:
                    best, base = (a, b), value
        if best is None:
            break
        a, b = best
        chosen.remove(a)
        chosen.append(b)
        counts += axes[b] - axes[a]
    return set(chosen)


def make_split(rows, axes, *, pairs=(), tuning=(), test_count, validation_count, seed=20261205, development_targets=None):
    """Return split/fold membership; supplied patient and repeat components stay whole.

    Rows: biopsy, patient_group and optionally repeat_pair/workbook_patient.
    axes: nonnegative finite clinical/scanner/stain indicator matrix, one row per biopsy.
    tuning: identifiers whose complete connected component must remain in training.
    """
    ids = [str(row['biopsy']) for row in rows]
    axes = np.asarray(axes, dtype=float)
    if not rows or len(set(ids)) != len(ids):
        raise ValueError('Expected unique biopsy identifiers')
    if axes.ndim != 2 or axes.shape[0] != len(rows) or not np.isfinite(axes).all() or (axes < 0).any():
        raise ValueError('Invalid stratification axes')
    if min(test_count, validation_count) < 0 or test_count + validation_count >= len(rows):
        raise ValueError('Invalid split sizes')
    components = connected_groups(rows, pairs)
    _, inverse = np.unique(components, return_inverse=True)
    sizes = np.bincount(inverse)
    unit_axes = np.zeros((len(sizes), axes.shape[1]))
    np.add.at(unit_axes, inverse, axes)
    tuning = set(tuning)
    if not tuning <= set(ids):
        raise ValueError('Tuning identifier absent from rows')
    forced = {inverse[i] for i, biopsy in enumerate(ids) if biopsy in tuning}
    free = [i for i in range(len(sizes)) if i not in forced]
    rng = np.random.default_rng(seed)
    test = _draw(free, test_count, unit_axes.sum(0), sizes, unit_axes, len(rows), rng)
    validation = _draw([i for i in free if i not in test], validation_count,
                       unit_axes.sum(0), sizes, unit_axes, len(rows), rng)
    split = {biopsy: 'test' if inverse[i] in test else 'validation' if inverse[i] in validation else 'train'
             for i, biopsy in enumerate(ids)}
    development = np.array([i for i, biopsy in enumerate(ids) if split[biopsy] != 'test'])
    fold_axes = axes[development]
    if development_targets is not None:
        targets = np.asarray(development_targets, dtype=float)
        if targets.ndim != 2 or len(targets) != len(rows):
            raise ValueError('Development target rows must align with cohort')
        # Target support and strata are computed only after the test partition is fixed.
        positives = targets[development] == 1
        supported = positives.sum(0) >= 20
        fold_axes = np.c_[fold_axes, positives[:, supported]]
    hard = np.flatnonzero(fold_axes.sum(0) >= 15).tolist()
    folds = stratify_groups(fold_axes, inverse[development], seed=seed, hard_columns=hard)
    return {'seed': seed, 'split': split, 'folds': {ids[i]: int(f) for i, f in zip(development, folds)},
            'groups': {ids[i]: int(group) for i, group in enumerate(inverse)}, 'pairs': list(pairs)}


def preferred_scans(rows, *, preferred='Philips'):
    """Choose one scan per physical biopsy; group patients separately for statistics.

    Every row requires physical_biopsy and scanner. Distinct biopsies of the same
    patient remain distinct records; scanner repeat partners share physical_biopsy.
    """
    chosen = {}
    for row in rows:
        key = row['physical_biopsy']
        if key not in chosen or row['scanner'] == preferred and chosen[key]['scanner'] != preferred:
            chosen[key] = row
    return list(chosen.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='JSON with rows, axes, optional pairs/tuning')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--test-count', type=int, required=True)
    parser.add_argument('--validation-count', type=int, required=True)
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    result = make_split(data['rows'], data['axes'], pairs=data.get('pairs', ()), tuning=data.get('tuning', ()),
                        test_count=args.test_count, validation_count=args.validation_count)
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()


def canonical_cohort_groups(rows, *, pairs=(), split=None):
    """Construct transitive groups on the full cohort before any subset selection.

    This is the Test-73 correction: removing scanner partners before union-find
    can disconnect patient components. Build here, then subset the returned map.
    """
    components = connected_groups(rows, pairs)
    groups = {}
    for index in np.unique(components):
        members = [str(row['biopsy']) for row, group in zip(rows, components) if group == index]
        if split is not None and len({split[member] for member in members}) != 1:
            raise ValueError('Connected patient/repeat component crosses data partitions')
        groups.update({member: min(members) for member in members})
    return groups


def scanner_sensitivity(rows, *, pairs=(), split=None, preferred='Philips'):
    """Return primary and alternate scan IDs after full-cohort grouping.

    Each test repeat pair must contain exactly one Leica and one Philips scan.
    Preference is applied before excluding records lacking crops.
    """
    groups = canonical_cohort_groups(rows, pairs=pairs, split=split)
    table = {str(row['biopsy']): row for row in rows}
    eligible = {key for key in table if split is None or split[key] == 'test'}
    primary, alternate = set(eligible), set(eligible)
    for pair in pairs:
        if not set(pair) <= eligible:
            continue
        if len(pair) != 2 or {table[key]['scanner'] for key in pair} != {'Leica', 'Philips'}:
            raise ValueError('Expected one Leica and one Philips scan per repeat pair')
        primary -= {key for key in pair if table[key]['scanner'] != preferred}
        alternate -= {key for key in pair if table[key]['scanner'] == preferred}
    with_crops = {key for key, row in table.items() if row.get('has_crops', True)}
    return {'primary': sorted(primary & with_crops), 'alternate': sorted(alternate & with_crops),
            'groups': groups}
