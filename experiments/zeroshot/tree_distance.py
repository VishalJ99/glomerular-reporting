"""Hierarchical set scores, ontology error distance and exploratory rare tail."""

from __future__ import annotations

from collections import deque

import numpy as np

from experiments.probes.evaluate import binary, mean

VIRTUAL_ROOT = "Glomerular abnormality"


def ontology_graph(schema: dict):
    keys = schema["keys"][:schema["n_lesions"]]
    parents = {key: set() for key in [*keys, VIRTUAL_ROOT]}
    for edge in schema["edges"]:
        parent, child = (edge["parent"], edge["child"]) if isinstance(edge, dict) else edge
        if child in parents and parent in parents:
            parents[child].add(parent)
    for key in keys:
        if key != VIRTUAL_ROOT and not parents[key]:
            parents[key].add(VIRTUAL_ROOT)
    return parents


def ancestor_sets(parents: dict) -> dict[str, set]:
    ancestors, active = {}, set()

    def visit(key):
        if key in active:
            raise ValueError("Ontology contains a cycle")
        if key not in ancestors:
            active.add(key)
            inherited = {key}
            for parent in parents[key]:
                inherited.update(visit(parent))
            ancestors[key] = inherited
            active.remove(key)
        return ancestors[key]

    return {key: visit(key) - {VIRTUAL_ROOT} for key in parents}


def hop_distances(parents: dict) -> dict[str, dict[str, int]]:
    neighbors = {key: set(up) for key, up in parents.items()}
    for child, up in parents.items():
        for parent in up:
            neighbors[parent].add(child)
    result = {}
    for node in neighbors:
        hops = {node: 0}
        todo = deque([node])
        while todo:
            current = todo.popleft()
            for other in neighbors[current] - hops.keys():
                hops[other] = hops[current] + 1
                todo.append(other)
        result[node] = hops
    return result


def _prf(overlap, n_pred, n_true):
    return (overlap / n_pred if n_pred else 0.0, overlap / n_true if n_true else 0.0,
            2 * overlap / (n_pred + n_true) if n_pred + n_true else 0.0)


def _error_hops(calls, true, distances):
    fp = [min(distances[key][other] for other in true) for key in calls - true] if true else []
    fn = [min(distances[key][other] for other in calls) for key in true - calls] if calls else []
    return fp, fn


def hierarchical_metrics(schema, labels, probabilities, thresholds, *, seed=669, permutations=32):
    """Use known supported lesions. Distance omits errors with no counterpart."""
    parents = ontology_graph(schema)
    ancestors, distances = ancestor_sets(parents), hop_distances(parents)
    nl = schema["n_lesions"]
    supported = (labels[:, :nl] == 1).sum(axis=0) >= 20
    keys = np.asarray(schema["keys"][:nl])[supported]
    calls = probabilities[:, :nl][:, supported] >= np.broadcast_to(thresholds, probabilities.shape)[:, :nl][:, supported]
    rng = np.random.default_rng(seed)
    counts, samples, all_fp, all_fn, baseline = [], [], [], [], []
    for y, predicted in zip(labels[:, :nl][:, supported], calls):
        known = np.isfinite(y)
        if not known.any():
            continue
        true = set(keys[y == 1])
        positive = set(keys[known & predicted])
        expanded_true = set().union(*(ancestors[key] for key in true))
        expanded_pred = set().union(*(ancestors[key] for key in positive))
        row = len(expanded_true & expanded_pred), len(expanded_pred), len(expanded_true)
        counts.append(row)
        samples.append(_prf(*row))
        fp, fn = _error_hops(positive, true, distances)
        all_fp.extend(fp)
        all_fn.extend(fn)
        candidate = keys[known]
        if true and positive:
            for _ in range(permutations):
                permuted = set(rng.choice(candidate, size=len(positive), replace=False))
                random_fp, random_fn = _error_hops(permuted, true, distances)
                baseline.extend(random_fp + random_fn)
    sample = np.mean(samples, axis=0).tolist() if samples else (None, None, None)
    micro = _prf(*np.asarray(counts).sum(axis=0)) if counts else (None, None, None)
    names = ("hier_precision", "hier_recall", "hier_f1")
    return {
        **{f"{key}_micro": value for key, value in zip(names, micro)},
        **{f"{key}_samples": value for key, value in zip(names, sample)},
        "mean_fp_hop": mean(all_fp), "mean_fn_hop": mean(all_fn),
        "mean_sym_hop": mean(all_fp + all_fn), "random_sym_hop": mean(baseline),
        "n_fp_hops": len(all_fp), "n_fn_hops": len(all_fn), "random_n_hops": len(baseline),
        "random_seed": seed, "random_permutations": permutations,
    }


def rare_tail_metrics(schema, labels, probabilities):
    nl = schema["n_lesions"]
    support = (labels[:, :nl] == 1).sum(axis=0)
    declared = set(schema.get("supported_presence", []))
    results = [
        dict(key=schema["keys"][i], **binary(labels[:, i], probabilities[:, i]))
        for i in np.flatnonzero((support >= 5) & (support < 20)) if schema["keys"][i] not in declared
    ]
    return dict(rare_tail_auroc=mean(r["auroc"] for r in results),
                rare_tail_auprc=mean(r["auprc"] for r in results), n_rare_lesions=len(results),
                n_evaluable_rare_lesions=sum(r["auroc"] is not None for r in results), presence=results)
