#!/usr/bin/env python3
"""Locked dev-only OOF metrics for PER-657; never calibrates on held-out rows.

All means are unweighted across evaluable targets; undefined metrics are null.
Native g/cg scores are 0..3. Probability thresholds must be trained inside each
outer training fold and supplied per row. Metrics cannot prove training lineage.
"""

from __future__ import annotations

import argparse
import os
import csv
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)

CANONICAL_SPLIT = Path(os.environ.get("GLOMERULAR_SPLIT", "split.json"))
ANCHORS = ("gs", "g", "cg_lm", "cg_all", "fsgs_bin", "fsgs_frac")


def mean(values):
    valid = [float(x) for x in values if x is not None and np.isfinite(x)]
    return float(np.mean(valid)) if valid else None


def correlation(y, p, kind="spearman"):
    if len(y) < 2 or np.ptp(y) == 0 or np.ptp(p) == 0:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = (spearmanr if kind == "spearman" else pearsonr)(y, p).statistic
    return float(value) if np.isfinite(value) else None


def binary(y, p, threshold=None):
    mask = np.isfinite(y)
    y, p = np.asarray(y)[mask], np.asarray(p)[mask]
    out = dict(
        n=int(len(y)), positives=int(np.sum(y == 1)), negatives=int(np.sum(y == 0)), auroc=None, auprc=None
    )
    if len(np.unique(y)) == 2:
        out.update(auroc=float(roc_auc_score(y, p)), auprc=float(average_precision_score(y, p)))
    if threshold is not None:
        cut = np.asarray(threshold)
        if cut.ndim:
            cut = cut[mask]
        out["f1"] = float(f1_score(y, p >= cut, zero_division=0)) if len(y) else None
    return out


def qwk(y, p, maximum):
    if len(y) < 2:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = cohen_kappa_score(
            y.astype(int),
            np.rint(p).astype(int).clip(0, maximum),
            labels=list(range(maximum + 1)),
            weights="quadratic",
        )
    return float(value) if np.isfinite(value) else None


def tree_probabilities(probabilities, keys, edges):
    """Propagate descendants to ancestors; reject cycles rather than hide them."""
    index = {key: i for i, key in enumerate(keys)}
    children = {key: [] for key in keys}
    for edge in edges:
        parent, child = (edge["parent"], edge["child"]) if isinstance(edge, dict) else edge
        # The excluded root can be the parent of a retained node.
        if parent not in index:
            if parent.casefold() == "glomerular abnormality":
                continue
            raise ValueError(f"Ontology parent missing from schema: {parent}")
        if child not in index:
            raise ValueError(f"Ontology child missing from schema: {child}")
        children[parent].append(child)
    result = probabilities.copy()
    active, done = set(), set()

    def visit(key):
        if key in active:
            raise ValueError("Ontology contains a cycle")
        if key in done:
            return
        active.add(key)
        for child in children[key]:
            visit(child)
            result[:, index[key]] = np.maximum(result[:, index[key]], result[:, index[child]])
        active.remove(key)
        done.add(key)

    for key in keys:
        visit(key)
    return result


def validate(rows, schema, targets, predictions, meta, split_map):
    keys = schema["keys"]
    n, k = len(rows), len(keys)
    if not n or k == 0 or len(set(keys)) != k:
        raise ValueError("Empty cohort/schema or duplicate target names")
    ids = [str(row["biopsy"]) for row in rows]
    folds = [row["fold"] for row in rows]
    if len(set(ids)) != n or set(folds) != set(range(5)):
        raise ValueError("Expected unique biopsies and exactly five folds 0..4")
    if ids != list(meta["biopsy"]) or folds != list(meta["fold"]):
        raise ValueError("OOF row order/fold differs from locked cohort")
    tests = {str(key) for key, split in split_map.items() if split == "test"}
    if set(ids) & tests:
        raise ValueError("TEST leakage: locked test biopsy in OOF cohort")
    for row in rows:
        if split_map.get(str(row["biopsy"])) not in ("train", "validation"):
            raise ValueError("Biopsy is not canonical development data")
        if row["split"] != split_map[str(row["biopsy"])]:
            raise ValueError("Split provenance differs from canonical split")
    for field in ("group", "patient_group", "repeat_pair"):
        seen = {}
        for row in rows:
            value = row.get(field)
            if value is None or value == "" or value == "None":
                if field == "group":
                    raise ValueError("Connected group must be supplied for every biopsy")
                continue
            if str(value) in seen and seen[str(value)] != row["fold"]:
                raise ValueError(f"{field} leaks across outer folds")
            seen[str(value)] = row["fold"]
    shapes = {"presence": (n, k), "lo": (n, k), "hi": (n, k), "anchors": (n, 6)}
    for key, shape in shapes.items():
        if targets[key].shape != shape or np.isinf(targets[key]).any():
            raise ValueError(f"Invalid target {key} shape/value")
    for key, shape in {
        "presence": (n, k),
        "thresholds": (n, k),
        "cumulative": (n, k, 4),
        "anchors": (n, 6),
    }.items():
        if predictions[key].shape != shape or not np.isfinite(predictions[key]).all():
            raise ValueError(f"Invalid/nonfinite OOF {key}")
    for key in ("presence", "thresholds", "cumulative"):
        if np.any((predictions[key] < 0) | (predictions[key] > 1)):
            raise ValueError(f"{key} must lie in [0,1]")
    if np.any(np.diff(predictions["cumulative"], axis=2) > 1e-6):
        raise ValueError("Cumulative probabilities must be non-increasing")
    y = targets["presence"]
    if np.any(np.isfinite(y) & ~np.isin(y, [0, 1])):
        raise ValueError("Presence labels must be binary or NaN")
    lo, hi = targets["lo"], targets["hi"]
    if np.any(np.isfinite(lo) != np.isfinite(hi)):
        raise ValueError("Both interval endpoints must be present or missing")
    valid = np.isfinite(lo)
    if np.any(valid & ((lo < 0) | (hi > 4) | (lo > hi) | (lo != np.floor(lo)) | (hi != np.floor(hi)))):
        raise ValueError("Invalid interval target")
    for column, name in enumerate(ANCHORS):
        observed = targets["anchors"][:, column]
        observed = observed[np.isfinite(observed)]
        maximum = 3 if name in ("g", "cg_lm", "cg_all") else 1
        if np.any((observed < 0) | (observed > maximum)):
            raise ValueError(f"Invalid native anchor {name}")
        if name in ("g", "cg_lm", "cg_all", "fsgs_bin") and np.any(observed != np.floor(observed)):
            raise ValueError(f"Anchor {name} must be discrete")
        p = predictions["anchors"][:, column]
        if np.any((p < 0) | (p > maximum)):
            raise ValueError(f"Anchor predictions {name} outside native range")
    if not 0 < schema["n_lesions"] <= k or len(schema["regimes"]) != k:
        raise ValueError("Invalid lesion boundary/regime count")


def attribute_family(key):
    parts = key.lower().split("|")
    attribute = parts[1] if len(parts) > 1 else ""
    if attribute == "extent":
        return "Extent"
    if attribute == "severity":
        return "Severity"
    if "score" in attribute or (len(parts) > 2 and parts[-1] in ("g1", "mm1")):
        return "Banff score value"
    return "Morphology/Type/Location/Occlusion"


def conditional_attributes(keys, y, p):
    index = {key: i for i, key in enumerate(keys)}
    results = []

    def attribute(parent, field, value):
        wanted = f"{parent}|{field}|{value}".casefold()
        return next((i for key, i in index.items() if key.casefold() == wanted), None)

    def add(parent, field, positive, negative=None):
        pi = index.get(parent)
        ai = attribute(parent, field, positive)
        ni = attribute(parent, field, negative) if negative else None
        name = f"{parent}|{field}|{positive}"
        if pi is None or ai is None or (negative and ni is None):
            results.append(
                dict(
                    key=name,
                    comparison=negative or "explicit absent",
                    n=0,
                    positives=0,
                    negatives=0,
                    auroc=None,
                    auprc=None,
                    status="target unavailable",
                )
            )
            return
        mask = y[:, pi] == 1
        labels = y[:, ai].copy()
        score = p[:, ai]
        if negative:
            # A contrast requires one stated positive value, never an unknown
            # or merely absent counterpart. Both-stated cases are ambiguous.
            pos, neg = y[:, ai] == 1, y[:, ni] == 1
            mask &= pos ^ neg
            labels = pos.astype(float)
            score = p[:, ai] / np.maximum(p[:, ai] + p[:, ni], 1e-12)
        labels[~mask] = np.nan
        results.append(
            dict(
                key=name,
                comparison=negative or "explicit absent",
                status="evaluated",
                **binary(labels, score),
            )
        )

    add("Glomerular sclerosis", "extent", "global")
    add("Glomerular sclerosis", "extent", "segmental")
    add("Glomerular ischaemic change", "severity", "severe", "mild")
    add("Mesangial matrix expansion", "severity", "moderate", "mild")
    add("Mesangial matrix expansion", "pattern", "nodular")
    add("Glomerulitis", "capillary luminal occlusion", "complete occlusion")
    return results


def evaluate_arrays(rows, schema, targets, predictions, meta, split_map, subset=None):
    validate(rows, schema, targets, predictions, meta, split_map)
    reference_presence = targets["presence"]
    reference_lo, reference_hi = targets["lo"], targets["hi"]
    if subset is not None:
        subset = np.asarray(subset)
        if subset.dtype != bool or subset.shape != (len(rows),):
            raise ValueError("Subset must be a boolean mask in locked cohort order")
        rows = [row for row, keep in zip(rows, subset) if keep]
        targets = {key: value[subset] for key, value in targets.items()}
        predictions = {key: value[subset] for key, value in predictions.items()}
    keys, nl = schema["keys"], schema["n_lesions"]
    y, p = targets["presence"], predictions["presence"]
    tree = tree_probabilities(p, keys, schema["edges"])
    presence = []
    for i, key in enumerate(keys):
        raw = binary(y[:, i], p[:, i], predictions["thresholds"][:, i])
        consistent = binary(y[:, i], tree[:, i], predictions["thresholds"][:, i])
        presence.append(
            dict(
                key=key,
                axis="lesion" if i < nl else "attribute",
                family=None if i < nl else attribute_family(key),
                regime=schema["regimes"][i],
                supported=int(np.sum(reference_presence[:, i] == 1)) >= 20,
                **raw,
                tree_auroc=consistent["auroc"],
                tree_auprc=consistent["auprc"],
                tree_f1=consistent["f1"],
            )
        )
    lesions = [r for r in presence[:nl] if r["supported"]]
    attrs = [r for r in presence[nl:] if r["supported"]]
    primary = [r for r in presence[:nl] if r["key"] in schema["primary"]]
    proportions = []
    for i, key in enumerate(keys):
        lo, hi = targets["lo"][:, i], targets["hi"][:, i]
        expected = predictions["cumulative"][:, i].sum(axis=1)
        row = dict(key=key, axis="lesion" if i < nl else "attribute", regime=schema["regimes"][i])
        for threshold in (1, 2, 3):
            labels = np.where(lo >= threshold, 1.0, np.where(hi < threshold, 0.0, np.nan))
            result = binary(labels, predictions["cumulative"][:, i, threshold - 1])
            result["supported"] = (
                int(np.sum(reference_lo[:, i] >= threshold)) >= 20
                and int(np.sum(reference_hi[:, i] < threshold)) >= 20
            )
            row[f"ge_{threshold}"] = result
        exact = np.isfinite(lo) & (lo == hi)
        known = np.isfinite(lo) & ~((lo == 0) & (hi == 4))
        ep = exact & (lo >= 1)
        within = np.where(lo >= 2, 1.0, np.where((lo >= 1) & (hi < 2), 0.0, np.nan))
        within_metrics = binary(within, predictions["cumulative"][:, i, 1])
        row.update(
            exact_n=int(exact.sum()),
            exact_rho=correlation(lo[exact], expected[exact]),
            exact_qwk=qwk(lo[exact], expected[exact], 4),
            exact_mae=float(mean_absolute_error(lo[exact], expected[exact])) if exact.any() else None,
            range_n=int(known.sum()),
            range_accuracy=float(
                np.mean((np.rint(expected[known]) >= lo[known]) & (np.rint(expected[known]) <= hi[known]))
            )
            if known.any()
            else None,
            within_present=within_metrics,
            within_exact_n=int(ep.sum()),
            within_exact_rho=correlation(lo[ep], expected[ep]),
        )
        # All requested ordinal summaries use >=20 definite >=Some cases.
        row["ordinal_supported"] = int(np.sum(reference_lo[:, i] >= 2)) >= 20
        proportions.append(row)
    anchor_rows = []
    for i, name in enumerate(ANCHORS):
        labels, score = targets["anchors"][:, i], predictions["anchors"][:, i]
        mask = np.isfinite(labels)
        yy, pp = labels[mask], score[mask]
        row = dict(key=name, n=int(mask.sum()), rho=correlation(yy, pp))
        if name == "gs":
            row.update(
                pearson=correlation(yy, pp, "pearson"),
                mae=float(mean_absolute_error(yy, pp)) if len(yy) else None,
                r2=float(r2_score(yy, pp)) if len(yy) > 1 and np.ptp(yy) else None,
            )
        elif name in ("g", "cg_lm", "cg_all"):
            row.update(
                qwk=qwk(yy, pp, 3),
                **{f"binary_{k}": v for k, v in binary((yy > 0).astype(float), pp).items()},
            )
        elif name == "fsgs_bin":
            row.update(binary(yy, pp))
        anchor_rows.append(row)
    anchors = {r["key"]: r for r in anchor_rows}
    conditional = conditional_attributes(keys, y, p)
    prop_supported = [r for r in proportions if r["ordinal_supported"]]
    prop_auc = [r[f"ge_{t}"]["auroc"] for r in proportions for t in (2, 3) if r[f"ge_{t}"]["supported"]]
    anchor_components = [anchors[key]["rho"] for key in ("gs", "g", "cg_lm")] + [
        anchors["fsgs_bin"]["auroc"]
    ]
    banff = (
        float(np.mean([max(0.0, v) for v in anchor_components]))
        if all(v is not None for v in anchor_components)
        else None
    )
    summary = dict(
        lesion_macro_auroc_23=mean(r["auroc"] for r in lesions),
        attr_macro_auroc_26=mean(r["auroc"] for r in attrs),
        prop_macro_auroc_ge_some_and_many=mean(prop_auc),
        banff_anchor_score=banff,
        lesion_f1_tree=mean(r["tree_f1"] for r in lesions),
        lesion_auroc_9=mean(r["auroc"] for r in primary),
        cond_attr_auroc=mean(r["auroc"] for r in conditional),
        prop_within_present_auroc=mean(r["within_present"]["auroc"] for r in prop_supported),
        prop_exact_qwk=mean(r["exact_qwk"] for r in prop_supported),
        gs_rho=anchors["gs"]["rho"],
        g_rho=anchors["g"]["rho"],
        cg_lm_rho=anchors["cg_lm"]["rho"],
        fsgs_auroc=anchors["fsgs_bin"]["auroc"],
        lesion_macro_auprc=mean(r["auprc"] for r in lesions),
        attr_macro_auprc=mean(r["auprc"] for r in attrs),
        lesion_f1_raw=mean(r["f1"] for r in lesions),
        lesion_tree_auroc=mean(r["tree_auroc"] for r in lesions),
        lesion_tree_auprc=mean(r["tree_auprc"] for r in lesions),
    )
    components = [
        summary[k]
        for k in (
            "lesion_macro_auroc_23",
            "attr_macro_auroc_26",
            "prop_macro_auroc_ge_some_and_many",
            "banff_anchor_score",
        )
    ]
    supported_indices = [i for i in range(nl) if int(np.sum(reference_presence[:, i] == 1)) >= 20]
    for suffix, probabilities in [("raw", p), ("tree", tree)]:
        yy = y[:, supported_indices]
        calls = probabilities[:, supported_indices] >= predictions["thresholds"][:, supported_indices]
        known = np.isfinite(yy)
        summary[f"lesion_f1_micro_{suffix}"] = (
            float(f1_score(yy[known], calls[known], zero_division=0)) if known.any() else None
        )
        sample_f1 = [
            float(f1_score(yy[j, known[j]], calls[j, known[j]], zero_division=0))
            for j in range(len(yy))
            if known[j].any()
        ]
        summary[f"lesion_f1_samples_{suffix}"] = mean(sample_f1)
    summary.update(
        prop_exact_rho=mean(r["exact_rho"] for r in prop_supported),
        prop_exact_mae=mean(r["exact_mae"] for r in prop_supported),
        prop_range_accuracy=mean(r["range_accuracy"] for r in prop_supported),
        prop_within_exact_rho=mean(r["within_exact_rho"] for r in prop_supported),
        prop_macro_auprc_ge_some_and_many=mean(
            r[f"ge_{t}"]["auprc"] for r in proportions for t in (2, 3) if r[f"ge_{t}"]["supported"]
        ),
    )
    summary["score"] = float(np.mean(components)) if all(v is not None for v in components) else None
    regimes = []
    for regime in sorted(set(schema["regimes"])):
        selected = [r for r in presence if r["supported"] and r["regime"] == regime]
        regimes.append(
            dict(
                regime=regime,
                n_targets=len(selected),
                macro_auroc=mean(r["auroc"] for r in selected),
                macro_auprc=mean(r["auprc"] for r in selected),
                macro_f1=mean(r["f1"] for r in selected),
            )
        )
    summary.update(
        focal_entity_auroc=next((r["macro_auroc"] for r in regimes if r["regime"] == "focal_entity"), None),
        diffuse_pattern_auroc=next(
            (r["macro_auroc"] for r in regimes if r["regime"] == "diffuse_pattern"), None
        ),
        proportion_auroc=summary["prop_macro_auroc_ge_some_and_many"],
    )
    return dict(
        summary=summary,
        presence=presence,
        conditional_attributes=conditional,
        proportions=proportions,
        anchors=anchor_rows,
        regimes=regimes,
        repeat_consistency=repeat_consistency(rows, keys, predictions),
        denominators=dict(
            biopsies=len(rows),
            supported_lesions=len(lesions),
            supported_attributes=len(attrs),
            primary_lesions=len(primary),
            supported_proportion_thresholds=len(prop_auc),
            evaluable_proportion_thresholds=sum(v is not None for v in prop_auc),
        ),
        protocol=dict(
            unknowns="masked; never inferred negative",
            support_minimum=20,
            score_missing="null if any primary component is missing",
            ordinal_prediction="expected bin=sum(P(y>=t),t=1..4); QWK/range use numpy.rint",
            thresholds="supplied inside-fold calibration; evaluator never fits thresholds",
            training_lineage="OOF membership validated; fitting discipline requires trainer audit",
            f1="positive-class F1; ledger lesion_f1 is per-target macro; micro and per-biopsy samples also reported; zero denominator=0",
            subset_support="all target eligibility locked to full dev cohort, including subset evaluations",
        ),
    )


def repeat_consistency(rows, keys, predictions):
    pairs = {}
    for i, row in enumerate(rows):
        if row.get("repeat_pair") is not None and row.get("repeat_pair") != "":
            pairs.setdefault(str(row["repeat_pair"]), []).append(i)
    indices, skipped = [], 0
    for members in pairs.values():
        left = [i for i in members if str(rows[i]["scanner"]).casefold() == "leica"]
        right = [i for i in members if str(rows[i]["scanner"]).casefold() == "philips"]
        if len(left) == len(right) == 1 and len(members) == 2:
            indices.append((left[0], right[0]))
        else:
            skipped += 1
    results = []
    for i, key in enumerate(keys):
        a = np.array([predictions["presence"][l, i] for l, _ in indices])
        b = np.array([predictions["presence"][r, i] for _, r in indices])
        calls = predictions["presence"][:, i] >= predictions["thresholds"][:, i]
        results.append(
            dict(
                key=key,
                n_pairs=len(indices),
                rho=correlation(a, b),
                probability_mae=float(np.mean(np.abs(a - b))) if len(a) else None,
                call_agreement=float(np.mean([calls[l] == calls[r] for l, r in indices]))
                if len(a)
                else None,
            )
        )
    anchor_results = []
    for i, key in enumerate(ANCHORS):
        a = np.array([predictions["anchors"][l, i] for l, _ in indices])
        b = np.array([predictions["anchors"][r, i] for _, r in indices])
        anchor_results.append(
            dict(
                key=key,
                n_pairs=len(indices),
                rho=correlation(a, b),
                mae=float(np.mean(np.abs(a - b))) if len(a) else None,
            )
        )
    return dict(n_pairs=len(indices), skipped_pair_groups=skipped, presence=results, anchors=anchor_results)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate_run(inputs, run, subset=None, split_path=CANONICAL_SPLIT, write=True):
    inputs, run = Path(inputs), Path(run)
    with (inputs / "dev_cv_5fold.json").open() as f:
        locked = json.load(f)
    rows = locked["rows"] if isinstance(locked, dict) else locked
    schema = json.loads((inputs / "schema.json").read_text())
    with np.load(inputs / "targets.npz", allow_pickle=False) as f:
        targets = {key: f[key] for key in ("presence", "lo", "hi", "anchors")}
    with np.load(run / "oof_preds.npz", allow_pickle=False) as f:
        predictions = {key: f[key] for key in ("presence", "thresholds", "cumulative", "anchors")}
    meta = json.loads((run / "oof_meta.json").read_text())
    canonical = json.loads(Path(split_path).read_text())
    split_map = canonical["split"]
    fold_by_id = {str(row["biopsy"]): row["fold"] for row in rows}
    for pair in canonical.get("pairs", []):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("Canonical repeat pair must be a two-biopsy list")
        pair_folds = {fold_by_id[str(biopsy)] for biopsy in pair if str(biopsy) in fold_by_id}
        if len(pair_folds) > 1:
            raise ValueError("Canonical repeat_pair leaks across outer folds")
    result = evaluate_arrays(rows, schema, targets, predictions, meta, split_map, subset=subset)
    result["provenance"] = {
        str(path.name): sha256(path)
        for path in [
            inputs / "dev_cv_5fold.json",
            inputs / "schema.json",
            inputs / "targets.npz",
            run / "oof_preds.npz",
            run / "oof_meta.json",
        ]
    }
    result["provenance"]["canonical_split_sha256"] = sha256(Path(split_path))
    if not write or subset is not None:
        return result
    (run / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    # Flat reviewer tables keep nested metric columns explicit and reproducible.
    tables = run / "tables"
    tables.mkdir(exist_ok=True)

    def flatten(row, prefix=""):
        result = {}
        for key, value in row.items():
            name = f"{prefix}{key}"
            if isinstance(value, dict):
                result.update(flatten(value, name + "_"))
            else:
                result[name] = value
        return result

    for name in ("presence", "conditional_attributes", "proportions", "anchors", "regimes"):
        flat = [flatten(row) for row in result[name]]
        fields = list(dict.fromkeys(key for row in flat for key in row))
        with (tables / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(flat)
    for name in ("presence", "anchors"):
        flat = result["repeat_consistency"][name]
        with (tables / f"repeat_{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(flat[0]) if flat else ["key"])
            writer.writeheader()
            writer.writerows(flat)
    return result


# Compatibility with simple callers.
evaluate = evaluate_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate_run(args.inputs, args.run)
    print(json.dumps(result["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
