import json

from dataclasses import dataclass

from pathlib import Path

import numpy as np

from experiments.probes import evaluate as per657

from .dag import build_dag

DEV_FILES = ("dev_cv_5fold.json", "schema.json", "targets.npz", "source_hashes.json")

def read_json(path):
    return json.loads(path.read_text())

def validate_membership(rows, meta, canonical=None):
    ids = [str(row["biopsy"]) for row in rows]
    folds = [row["fold"] for row in rows]
    if len(set(ids)) != len(ids) or set(folds) != set(range(5)) or any(type(f) is not int for f in folds):
        raise ValueError("Expected unique dev biopsies with integer folds 0 through 4")
    if canonical is not None:
        split = canonical["split"]
        if any(split.get(str(biopsy)) == "test" for biopsy in (*ids, *meta["biopsy"])):
            raise ValueError("TEST leakage in OOF membership")
        if any(canonical["folds"].get(biopsy) != f for biopsy, f in zip(ids, folds)):
            raise ValueError("OOF folds differ from split_v2")
    if ids != meta["biopsy"] or folds != meta["fold"] or any(type(f) is not int for f in meta["fold"]):
        raise ValueError("OOF identity, order or fold differs from locked dev rows")
    for row in rows:
        if row["split"] not in ("train", "validation"):
            raise ValueError("Non-development biopsy in locked rows")
        if canonical is not None and split.get(str(row["biopsy"])) != row["split"]:
            raise ValueError("OOF split differs from split_v2")
        if row.get("group") is None or str(row["group"]).strip().lower() in ("", "none", "nan"):
            raise ValueError("Missing connected group")
    for field in ("group", "patient_group", "repeat_pair"):
        seen = {}
        for row in rows:
            value = str(row.get(field))
            if value.strip().lower() in ("", "none", "nan"):
                continue
            assignment = row["fold"], str(row["group"])
            if seen.setdefault(value, assignment) != assignment:
                raise ValueError(f"Inconsistent connected group or fold for {field}")
    if canonical is not None:
        assignment = dict(zip(ids, ((r["fold"], str(r["group"])) for r in rows)))
        for pair in canonical.get("pairs", []):
            if len(pair) != 2:
                raise ValueError("Expected a two-biopsy canonical repeat pair")
            left, right = map(str, pair)
            if len({assignment[b] for b in (left, right) if b in assignment}) > 1:
                raise ValueError("Canonical repeat pair straddles groups or folds")

@dataclass
class Cohort:
    rows: list
    schema: dict
    targets: dict
    dag: object
    meta: dict
    canonical: dict | None

def load_cohort(inputs, split_path=None):
    verify_dev_files(inputs)
    canonical = None
    if split_path is not None:
        verify_dev_files(inputs, ("workbook_banff_dev.parquet",))
        canonical = read_json(split_path)
    rows = read_json(inputs / "dev_cv_5fold.json")["rows"]
    meta = {"biopsy": [str(row["biopsy"]) for row in rows], "fold": [row["fold"] for row in rows]}
    validate_membership(rows, meta, canonical)
    schema = read_json(inputs / "schema.json")
    if tuple(schema["anchors"]) != per657.ANCHORS:
        raise ValueError("Unexpected workbook anchor order")
    with np.load(inputs / "targets.npz", allow_pickle=False) as data:
        targets = {key: data[key] for key in ("presence", "lo", "hi", "anchors")}
    dag = build_dag(schema, targets["presence"])
    return Cohort(rows, schema, targets, dag, meta, canonical)

def contradiction_metrics(probabilities, calls, dag):
    if not dag.edges:
        return dict(contradiction_rate=0.0, n_contradictions=0, prob_violation_mean=0.0)
    parents, children = np.asarray(dag.edges).T
    violations = calls[:, children] & ~calls[:, parents]
    excess = np.maximum(0.0, probabilities[:, children] - probabilities[:, parents])
    return dict(contradiction_rate=float(violations.mean()), n_contradictions=int(violations.sum()),
                prob_violation_mean=float(excess.mean()))

def ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator > 0)

def sample_f1(truth, calls):
    return ratio(2 * (truth & calls).sum(axis=1), truth.sum(axis=1) + calls.sum(axis=1))

def error_hops(truth, calls, distances):
    """Return hop lengths by cell, leaving errors with no comparison set undefined."""
    fp = calls & ~truth & truth.any(axis=1, keepdims=True)
    fn = truth & ~calls & calls.any(axis=1, keepdims=True)
    to_truth = np.where(truth[:, None, :], distances, np.inf).min(axis=2)
    to_call = np.where(calls[:, None, :], distances, np.inf).min(axis=2)
    return np.where(fp, to_truth, np.nan), np.where(fn, to_call, np.nan)

def symmetric_hops(fp, fn):
    count = np.isfinite(fp).sum(axis=1) + np.isfinite(fn).sum(axis=1)
    total = np.nansum(fp, axis=1) + np.nansum(fn, axis=1)
    micro = float(total.sum() / count.sum()) if count.any() else None
    return micro, np.where(count > 0, ratio(total, count), np.nan)

def random_error_hop(truth, calls, known, distances, seeds=50):
    """Match each biopsy's observed FP and FN counts, sampling cells without replacement."""
    negatives = known & ~truth
    fp_count = (calls & ~truth).sum(axis=1, keepdims=True)
    fn_count = (truth & ~calls).sum(axis=1, keepdims=True)
    results = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        fp = np.where(negatives, rng.random(truth.shape), 2).argsort(axis=1).argsort(axis=1) < fp_count
        fn = np.where(truth, rng.random(truth.shape), 2).argsort(axis=1).argsort(axis=1) < fn_count
        results.append(symmetric_hops(*error_hops(truth, (truth & ~fn) | fp, distances))[0])
    return per657.mean(results)

def _check_probabilities(values, shape):
    if values.shape != shape or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Invalid presence probabilities or cutoffs")

def evaluate_tree(cohort, predictions, meta, *, full=False):
    """Return aggregate metrics and private per-row statistics for paired resampling."""
    if cohort.canonical is None:
        raise ValueError("Scoring requires canonical split_v2 verification")
    validate_membership(cohort.rows, meta, cohort.canonical)
    dag = cohort.dag
    labels = cohort.targets["presence"][:, dag.columns]
    probability = predictions["presence"]
    thresholds = predictions["thresholds"]
    shape = cohort.targets["presence"].shape if full else labels.shape
    _check_probabilities(probability, shape)
    _check_probabilities(thresholds, shape)
    if full:
        probability, thresholds = probability[:, dag.columns], thresholds[:, dag.columns]
    calls = probability >= thresholds
    known = np.isfinite(labels)
    truth = labels == 1
    observed_calls = calls & known
    row_known = known.any(axis=1)
    stats = {}
    metrics = [per657.binary(y, p, t) for y, p, t in zip(labels.T, probability.T, thresholds.T)]
    for name, subset in (("leaf", dag.leaves), ("parent", dag.parents), ("all28", np.arange(labels.shape[1]))):
        for metric in ("auroc", "auprc", "f1"):
            stats[f"{name}_macro_{metric}"] = per657.mean(metrics[i][metric] for i in subset)
    flat_samples = np.where(row_known, sample_f1(truth, observed_calls), np.nan)
    stats["all28_micro_f1"] = float(ratio(2 * (truth & observed_calls).sum(), truth.sum() + observed_calls.sum()))
    stats["all28_samples_f1"] = per657.mean(flat_samples)

    tree_truth, tree_calls = dag.expand(truth), dag.expand(observed_calls)
    tree_tp = (tree_truth & tree_calls).sum()
    hier_samples = np.where(row_known, sample_f1(tree_truth, tree_calls), np.nan)
    stats.update(
        hier_precision_micro=float(ratio(tree_tp, tree_calls.sum())),
        hier_recall_micro=float(ratio(tree_tp, tree_truth.sum())),
        hier_f1_micro=float(ratio(2 * tree_tp, tree_truth.sum() + tree_calls.sum())),
        hier_f1_samples=per657.mean(hier_samples),
    )

    columns = dag.columns + 1  # Full distance matrix starts with the virtual root.
    distances = dag.distances[np.ix_(columns, columns)]
    fp, fn = error_hops(truth, observed_calls, distances)
    sym, biopsy = symmetric_hops(fp, fn)
    leaves = dag.leaves
    leaf_fp, leaf_fn = error_hops(truth[:, leaves], observed_calls[:, leaves], distances[np.ix_(leaves, leaves)])
    stats.update(
        mean_fp_hop=per657.mean(fp.ravel()), mean_fn_hop=per657.mean(fn.ravel()),
        mean_sym_hop=sym, biopsy_sym_hop=per657.mean(biopsy),
        leaf_sym_hop=symmetric_hops(leaf_fp, leaf_fn)[0],
        random_sym_hop=random_error_hop(truth, observed_calls, known, distances),
    )
    stats.update(contradiction_metrics(probability, calls, dag))
    if "f1_thresholds" in predictions:
        fitted = predictions["f1_thresholds"]
        _check_probabilities(fitted, labels.shape)
        stats["contradiction_rate_independent_thresholds"] = contradiction_metrics(
            probability, probability >= fitted, dag
        )["contradiction_rate"]

    anchors = predictions["anchors"]
    if anchors.shape != (len(labels), 6) or not np.isfinite(anchors).all():
        raise ValueError("Expected finite native-scale Banff anchor predictions")
    if ((anchors < 0) | (anchors > [1, 3, 3, 3, 1, 1])).any():
        raise ValueError("Banff predictions outside their native scales")
    for name in ("gs", "g", "cg_lm", "fsgs_bin"):
        i = per657.ANCHORS.index(name)
        y = cohort.targets["anchors"][:, i]
        observed = np.isfinite(y)
        stats["fsgs_auroc" if name == "fsgs_bin" else f"{name}_rho"] = (
            per657.binary(y, anchors[:, i])["auroc"] if name == "fsgs_bin"
            else per657.correlation(y[observed], anchors[observed, i])
        )
    repeats = per657.repeat_consistency(cohort.rows, dag.supported, dict(
        presence=probability, thresholds=thresholds, anchors=anchors,
    ))
    stats.update(mean_rho=per657.mean(r["rho"] for r in repeats["presence"]), n_repeat_pairs=repeats["n_pairs"])
    if full:
        locked = per657.evaluate_arrays(
            cohort.rows, cohort.schema, cohort.targets, predictions, meta, cohort.canonical["split"],
        )["summary"]
        stats.update({key: locked[col] for key, col in FULL_COLUMNS.items()})
    bootstrap = {
        "all28_samples_f1": flat_samples, "hier_f1_samples": hier_samples, "biopsy_sym_hop": biopsy,
        "leaf_tp": (truth & observed_calls)[:, leaves],
        "leaf_denom": truth[:, leaves].astype(int) + observed_calls[:, leaves],
        "leaf_known": known[:, leaves],
    }
    return stats, bootstrap

def _bootstrap_scores(stats, weights):
    result = {}
    for name in ("all28_samples_f1", "hier_f1_samples", "biopsy_sym_hop"):
        values = stats[name]
        count = weights @ np.isfinite(values)
        total = weights @ np.nan_to_num(values)
        result[name] = np.where(count > 0, ratio(total, count), np.nan)
    f1 = ratio(2 * (weights @ stats["leaf_tp"]), weights @ stats["leaf_denom"])
    known = (weights @ stats["leaf_known"]) > 0
    count = known.sum(axis=1)
    result["leaf_macro_f1"] = np.where(count > 0, ratio((f1 * known).sum(axis=1), count), np.nan)
    return result

def paired_group_bootstrap(arm, reference, groups, n_boot=1000, seed=42):
    """Percentile intervals with identical group draws for both arms."""
    if n_boot < 1 or not len(groups):
        raise ValueError("Bootstrap requires groups and at least one draw")
    _, inverse = np.unique(groups, return_inverse=True)
    n_groups = int(inverse.max()) + 1
    rng = np.random.default_rng(seed)
    # Multinomial counts are equivalent to drawing n_groups units with replacement.
    counts = rng.multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=n_boot)
    weights = np.vstack([np.ones((1, len(groups))), counts[:, inverse]]).astype(float)
    scores = _bootstrap_scores(arm, weights)
    baseline = _bootstrap_scores(reference, weights)
    result = {}
    for name in BOOT_METRICS:
        delta = scores[name] - baseline[name]
        samples = delta[1:][np.isfinite(delta[1:])]
        bounds = np.quantile(samples, [0.025, 0.975]).tolist() if len(samples) else [None, None]
        p_value = None
        if len(samples):
            tails = min((samples <= 0).sum(), (samples >= 0).sum())
            p_value = min(1.0, 2.0 * (int(tails) + 1) / (len(samples) + 1))
        result[name] = dict(delta=per657.mean(delta[:1]), lo=bounds[0], hi=bounds[1],
                            p_value=p_value, n_valid=int(len(samples)))
    return result

def verify_dev_files(inputs, names=()):
    """Verify supplied files exist; study-specific content locks are excluded."""
    for name in names:
        if not (Path(inputs) / name).is_file():
            raise FileNotFoundError(name)

BOOT_METRICS = ("all28_samples_f1", "leaf_macro_f1", "hier_f1_samples", "biopsy_sym_hop")

FULL_COLUMNS = {
    "L28": "lesion_macro_auroc_23",
    "A23": "attr_macro_auroc_26",
    "Prop": "prop_macro_auroc_ge_some_and_many",
    "Banff": "banff_anchor_score",
    "lesion_f1_tree": "lesion_f1_tree",
    "score": "score",
}
