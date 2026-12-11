import argparse

import json

import os

import stat

from dataclasses import dataclass

from pathlib import Path

import numpy as np

from numpy.lib import format as npy_format

from experiments.probes.prepare import make_inner_val_split

from .tree_metrics import load_cohort, per657, read_json, verify_dev_files
CONFIGS = Path(__file__).resolve().parents[1] / "probes/configs"

VARIANTS = {
    "flat_leaves": ("flat_leaves_raw", "flat_leaves_rollup"),
    "flat_all": ("flat_all_raw", "flat_all_upward"),
    "hier_cond": ("hier_cond",),
    "hier_e32_base": ("hier_e32_base_raw", "hier_e32_base_upward_max"),
    "hier_e32_pen": ("hier_e32_pen_raw", "hier_e32_pen_upward_max"),
    "v2_e12_abmil": ("v2_e12_abmil",),
}

PENALTIES = (1.0, 5.0)

MONOTONE_VARIANTS = frozenset({
    "flat_leaves_rollup", "flat_all_upward", "hier_cond", "hier_e32_base_upward_max",
    "hier_e32_pen_upward_max",
})

SEED = 42

CROP_COUNT = 317_053

def model_config(arm):
    if arm == "v2_e12_abmil":
        # PER-657 v1 e12, 32092306065738f463c0e88b43ca1a92bde90712.
        return dict(pooling="gated_abmil", abmil_hidden=64, abmil_heads=1, abmil_dropout=0.25,
                    wd_grid=[0.005, 0.02, 0.1, 0.5, 2.0, 8.0], lr=0.01,
                    max_epochs=150, eval_every=5, stain_mode="joint", anchor_mode="cumulative")
    recipe = "e32" if arm.startswith("hier_e32") else "e16"
    return read_json(CONFIGS / f"{recipe}.json")

@dataclass(frozen=True)
class FoldSplit:
    outer_train: np.ndarray
    heldout: np.ndarray
    inner_train: np.ndarray
    inner_val: np.ndarray

    def as_dict(self):
        return {name: values.tolist() for name, values in vars(self).items()}

def validate_fold_split(split, rows, fold):
    sets = {}
    for name, indices in vars(split).items():
        values = np.asarray(indices)
        if values.ndim != 1 or values.dtype.kind not in "iu" or not len(values):
            raise ValueError(f"Invalid or empty {name} partition")
        sets[name] = set(values.tolist())
        if len(sets[name]) != len(values):
            raise ValueError(f"Duplicate indices in {name}")
    heldout = {i for i, row in enumerate(rows) if row["fold"] == fold}
    outer_train = set(range(len(rows))) - heldout
    if sets["heldout"] != heldout or sets["outer_train"] != outer_train:
        raise ValueError("Outer split differs from the locked fold")
    train, val = sets["inner_train"], sets["inner_val"]
    if train & val or train | val != outer_train:
        raise ValueError("Inner split must partition the outer training rows only")
    groups = np.asarray([row["group"] for row in rows])
    if set(groups[list(train)]) & set(groups[list(val)]):
        raise ValueError("Connected group spans the inner split")

def make_fold_split(cohort, inputs, fold):
    folds = np.asarray(cohort.meta["fold"])
    outer_train, heldout = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
    inner_train, inner_val = make_inner_val_split(outer_train, inputs)
    split = FoldSplit(outer_train, heldout, np.asarray(inner_train), np.asarray(inner_val))
    validate_fold_split(split, cohort.rows, fold)
    return split

def conditional_partitions(labels, parents, child, split, available):
    """Filter each training partition by observed parent labels, preserving groups."""
    if not parents:
        return split, None
    subset = {}
    for name in ("outer_train", "inner_train", "inner_val"):
        indices = getattr(split, name)
        subset[name] = indices[(labels[np.ix_(indices, parents)] == 1).all(axis=1)]
    outer_rows = subset["outer_train"]
    outer = labels[outer_rows[available[outer_rows]], child]
    if min(np.count_nonzero(outer == label) for label in (0, 1)) < 10:
        return split, "conditioned_outer_train_class_below_10"
    for name in ("inner_train", "inner_val"):
        values = labels[subset[name][available[subset[name]]], child]
        if not ((values == 0).any() and (values == 1).any()):
            return split, f"conditioned_{name}_class_missing"
    return FoldSplit(heldout=split.heldout, **subset), None

def smoothed_prior(y):
    return ((np.nansum(y, axis=0) + 1) / (np.isfinite(y).sum(axis=0) + 2)).astype(np.float32)



@dataclass
class Batch:
    crops: object
    bag_indices: object
    rows: np.ndarray

@dataclass
class Bags:
    features: object
    counts: np.ndarray

    def batches(self, rows, max_crops):
        """Batch pre-grouped complete bags, bounding activation memory by crop count."""
        import torch

        counts = self.counts[rows]
        rows, counts = rows[counts > 0], counts[counts > 0]
        if not len(rows):
            return []
        offsets = np.r_[0, self.counts.cumsum()]
        cumulative = np.r_[0, counts.cumsum()]
        result = []
        start = 0
        while start < len(rows):
            stop = max(start + 1, int(np.searchsorted(cumulative, cumulative[start] + max_crops,
                                                       side="right")) - 1)
            batch_rows, sizes = rows[start:stop], counts[start:stop]
            bag_indices = np.repeat(np.arange(len(sizes)), sizes)
            crop_rows = np.arange(sizes.sum()) + np.repeat(offsets[batch_rows] - np.r_[0, sizes.cumsum()[:-1]], sizes)
            result.append(Batch(
                self.features[torch.as_tensor(crop_rows, device=self.features.device)],
                torch.as_tensor(bag_indices, device=self.features.device),
                batch_rows,
            ))
            start = stop
        return result

def standardize(train, query):
    """Compute population moments on fit crops and apply them to both partitions."""
    import torch

    chunks = [torch.var_mean(batch.crops, dim=0, correction=0) for batch in train]
    weights = [len(batch.crops) for batch in train]
    total = sum(weights)
    mean = sum(mu * (n / total) for (_, mu), n in zip(chunks, weights))
    variance = sum((var + (mu - mean).square()) * (n / total) for (var, mu), n in zip(chunks, weights))
    scale = variance.sqrt().clamp_min(1e-6)

    def transform(batches):
        return [Batch((b.crops - mean) / scale, b.bag_indices, b.rows) for b in batches]

    return transform(train), transform(query)

def variant_predictions(arm, probabilities, dag):
    """Generate prespecified variants before fitting each variant's thresholds."""
    if arm == "flat_leaves":
        leaf_only = np.zeros_like(probabilities)
        leaf_only[:, dag.leaves] = probabilities[:, dag.leaves]
        return leaf_only, dag.upward_max(leaf_only)
    if arm == "hier_cond":
        return (probabilities,)
    return probabilities, dag.upward_max(probabilities)

def thresholds_for_fold(arm, labels, inner_probability, split, dag, calibrate):
    if len(inner_probability) != len(split.inner_val):
        raise ValueError("Threshold calibration requires predictions on the inner validation rows")
    if arm == "flat_leaves_raw":
        fitted = np.ones(len(dag.supported), dtype=np.float32)
        fitted[dag.leaves] = calibrate(labels[np.ix_(split.inner_val, dag.leaves)], inner_probability[:, dag.leaves])
    else:
        fitted = calibrate(labels[split.inner_val], inner_probability)
    cutoff = dag.monotone_thresholds(fitted) if arm in MONOTONE_VARIANTS else fitted
    return cutoff, fitted

def lesion_anchors(probability, crop_mean, dag):
    indices = {key: i for i, key in enumerate(dag.supported)}
    gs = indices["Global glomerulosclerosis"]
    fsgs = indices["Segmental glomerulosclerosis"]
    g = indices["Glomerulitis (endocapillary hypercellularity)"]
    cg = indices["GBM duplication (double contours)"]
    return np.column_stack((crop_mean[:, gs], 3 * probability[:, g], 3 * probability[:, cg],
                            3 * probability[:, cg], probability[:, fsgs], crop_mean[:, fsgs]))

def run_arm(cohort, split, bags, arm, config, strength, max_crops, seed):
    from experiments.probes.train import calibrate_thresholds, pack_mil_targets, unpack_mil_predictions

    from .fit_mil import fit_mil, fit_stains

    targets, dag = cohort.targets, cohort.dag
    full = arm == "v2_e12_abmil"
    labels = targets["presence"] if full else targets["presence"][:, dag.columns]
    if full:
        packed = pack_mil_targets(labels, targets["lo"], targets["hi"], targets["anchors"], cohort.schema)
        held_raw, val_raw, _, selection = fit_mil(
            bags["joint"], packed["y"], packed["regime_ids"], packed["axis_ids"],
            split, split.inner_val, config, (), 0.0, (), max_crops, seed,
        )
        held, cumulative, anchors = unpack_mil_predictions(held_raw, labels.shape[1])
        val, _, _ = unpack_mil_predictions(val_raw, labels.shape[1])
        cutoff, _ = thresholds_for_fold(arm, labels, val, split, dag, calibrate_thresholds)
        return {arm: dict(presence=held, thresholds=np.broadcast_to(cutoff, held.shape),
                          cumulative=cumulative, anchors=anchors)}, {"joint": selection}

    val, held, crop_mean, selection = fit_stains(
        bags, labels, cohort.schema, dag, split, arm, config, strength, max_crops, seed,
    )
    val_variants = variant_predictions(arm, val, dag)
    held_variants = variant_predictions(arm, held, dag)
    anchors = lesion_anchors(held_variants[0], crop_mean, dag)
    results = {}
    for name, vp, hp in zip(VARIANTS[arm], val_variants, held_variants):
        cutoff, fitted = thresholds_for_fold(name, labels, vp, split, dag, calibrate_thresholds)
        results[name] = dict(presence=hp, thresholds=np.broadcast_to(cutoff, hp.shape), anchors=anchors)
        if name in MONOTONE_VARIANTS:
            results[name]["f1_thresholds"] = np.broadcast_to(fitted, hp.shape)
    return results, selection
