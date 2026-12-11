#!/usr/bin/env python3
"""Editable GPU linear and instance-level MIL probes on locked dev-only embeddings.

The locked feature materializer supplies PER657_FEATURE_MAP; no full-cohort
embedding can be opened here. Each mapped array is aligned positionally to the
corresponding crops_dev / tiles_dev parquet, before filtering. Multiple readouts
are aligned per glomerulus (det_id) and concatenated, enabling encoder and view
fusion for both bag-level and instance-level MIL models.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

try:
    from .models import StainLateFusion, interval_censored_nll
    from .models.mil import (
        RaggedMILModel,
        compute_mil_per_target_loss,
        monotone_cumulative_logits,
        pava_nonincreasing,
        tree_propagate,
    )
    from .prepare import make_inner_val_split
except ImportError:
    from models import StainLateFusion, interval_censored_nll
    from models.mil import (
        RaggedMILModel,
        compute_mil_per_target_loss,
        monotone_cumulative_logits,
        pava_nonincreasing,
        tree_propagate,
    )
    from prepare import make_inner_val_split

STAINS = ("H&E", "PAS", "Jones")


def canonical_stain(value):
    s = str(value).lower().replace(" ", "").replace("_", "").replace("-", "")
    return {
        "he": "H&E",
        "h&e": "H&E",
        "haematoxylinandeosin": "H&E",
        "hematoxylinandeosin": "H&E",
        "pas": "PAS",
        "jones": "Jones",
        "pasm": "Jones",
        "silver": "Jones",
    }.get(s, str(value))


def _filter_by_score(table, score_min):
    if score_min is None:
        return table
    if "score" not in table:
        raise ValueError("score_min needs score on feature table")
    if isinstance(score_min, dict):
        canon = {canonical_stain(k): float(v) for k, v in score_min.items()}
        thr = table["stain"].map(lambda s: canon.get(s, 0.0))
        return table[table["score"] >= thr]
    return table[table["score"] >= float(score_min)]


def _load_readout_table_and_features(readout, inputs, device):
    import pandas as pd

    feature_map_file = os.environ.get("GLOMERULAR_FEATURE_MAP") or os.environ.get("PER657_FEATURE_MAP")
    if not feature_map_file:
        raise ValueError("GLOMERULAR_FEATURE_MAP must name the supplied dev-only feature mapping")
    feature_map = json.loads(Path(feature_map_file).read_text())
    view = readout.get("view", "resize")
    if view not in ("resize", "tile"):
        raise ValueError(f"Unknown view {view}")
    table = pd.read_parquet(
        Path(inputs) / ("tiles_dev.parquet" if view == "tile" else "crops_dev.parquet")
    )
    arrays = []
    for name in readout["arrays"]:
        if Path(name).name != name or name not in feature_map:
            raise ValueError(f"Readout absent from verified feature map: {name}")
        a = np.load(feature_map[name], mmap_mode="r", allow_pickle=False)
        if a.ndim != 2 or len(a) != len(table):
            raise ValueError(f"Dev embedding/table alignment mismatch: {name}")
        cols = readout.get("columns")
        if cols is not None:
            if not 0 <= cols[0] < cols[1] <= a.shape[1]:
                raise ValueError("Invalid feature column slice")
            a = a[:, cols[0] : cols[1]]
        arrays.append(a)
    features = torch.cat(
        [torch.as_tensor(np.array(a), device=device, dtype=torch.float32) for a in arrays], dim=1
    )
    if not torch.isfinite(features).all():
        raise ValueError("Nonfinite embedding")
    return view, table, features


def load_crop_dataset(config, inputs, biopsies, device, stains_override=None):
    """Load per-glomerulus aligned crop features, biopsy/stain indices, weights, and covariates.

    Aligns tile readouts to crops_dev.parquet by det_id (mean over tiles per glomerulus)
    so resize, tile, dual-view, and multi-encoder readouts concatenate cleanly per crop.
    """
    import pandas as pd

    inputs = Path(inputs)
    readouts = config["readouts"]
    if not readouts:
        raise ValueError("At least one readout required")

    crops_path = inputs / "crops_dev.parquet"
    has_crops = crops_path.exists()
    base_table = None
    feat_pieces = []

    for readout in readouts:
        view, table, features = _load_readout_table_and_features(readout, inputs, device)
        if view == "tile":
            # A large glomerulus has more tiles, but still receives one vote.
            ids, inverse = np.unique(table.det_id.to_numpy(), return_inverse=True)
            assignment = torch.tensor(inverse, device=device, dtype=torch.long)
            sums = features.new_zeros((len(ids), features.shape[1]))
            sums.index_add_(0, assignment, features)
            counts = torch.bincount(assignment, minlength=len(ids)).clamp_min(1)
            features = sums / counts[:, None]
            if has_crops:
                crops_meta = pd.read_parquet(crops_path)
                id_to_row = {value: i for i, value in enumerate(ids)}
                order = crops_meta.det_id.map(id_to_row)
                if order.isna().any():
                    raise ValueError("Tile readout missing det_id present in crops_dev.parquet")
                features = features[torch.tensor(order.to_numpy(dtype=np.int64), device=device)]
                table = crops_meta
            else:
                table = table.drop_duplicates("det_id").copy()
                id_to_row = {value: i for i, value in enumerate(ids)}
                order = table.det_id.map(id_to_row).to_numpy(dtype=np.int64)
                features = features[torch.tensor(order, device=device)]
        if base_table is None:
            base_table = table.copy()
        elif len(table) != len(base_table):
            raise ValueError("Readout row count mismatch after per-glomerulus alignment")
        feat_pieces.append(features)

    features = torch.cat(feat_pieces, dim=1)
    del feat_pieces

    base_table = base_table.copy()
    base_table["_row"] = np.arange(len(base_table))
    base_table["stain"] = base_table.stain.map(canonical_stain)
    if "kept" in base_table:
        base_table = base_table[base_table.kept.astype(bool)]
    base_table = _filter_by_score(base_table, config.get("score_min"))
    selected = [
        canonical_stain(s) for s in (stains_override if stains_override is not None else config.get("stains", STAINS))
    ]
    base_table = base_table[base_table.stain.isin(selected)]
    if not set(base_table.biopsy.astype(str)).issubset(set(map(str, biopsies))):
        raise ValueError("Feature table contains an out-of-cohort biopsy")

    row_idx = torch.tensor(base_table["_row"].to_numpy(dtype=np.int64), device=device, dtype=torch.long)
    features = features[row_idx]

    # Optional per-crop physical morphology [raw_w_um, raw_h_um] (standardized with embeddings).
    if config.get("morphology", False):
        if "raw_w_um" not in base_table or "raw_h_um" not in base_table:
            raise ValueError("morphology=True requires raw_w_um and raw_h_um in crops table")
        morph = torch.tensor(
            base_table[["raw_w_um", "raw_h_um"]].to_numpy(dtype=np.float32),
            device=device,
            dtype=torch.float32,
        )
        if not torch.isfinite(morph).all():
            raise ValueError("Nonfinite morphology values")
        features = torch.cat([features, morph], dim=1)

    n_std_cols = features.shape[1]

    # Optional crop-level stain indicator one-hot [H&E, PAS, Jones] (kept in {0, 1}).
    stain_arr = base_table["stain"].to_numpy()
    stain_map = {s: i for i, s in enumerate(STAINS)}
    stain_ids = np.array([stain_map.get(s, -1) for s in stain_arr], dtype=np.int64)
    if config.get("stain_mode") == "indicator":
        oh = np.zeros((len(base_table), len(STAINS)), dtype=np.float32)
        for j, sid in enumerate(stain_ids):
            if 0 <= sid < len(STAINS):
                oh[j, sid] = 1.0
        features = torch.cat([features, torch.tensor(oh, device=device)], dim=1)

    # Optional continuous detection-score weights and/or WSI-level balancing (equal vote per slide).
    weights = None
    if config.get("score_weight", False):
        if "score" not in base_table:
            raise ValueError("score_weight requires score column")
        power = float(config.get("score_weight_power", 1.0))
        scores = torch.tensor(base_table["score"].to_numpy(dtype=np.float32), device=device)
        weights = scores.clamp_min(1e-4).pow(power)
    if config.get("wsi_balance", False):
        if "wsi_uuid" not in base_table:
            raise ValueError("wsi_balance requires wsi_uuid column")
        wsi_counts = base_table.groupby("wsi_uuid")["wsi_uuid"].transform("count").to_numpy(dtype=np.float32)
        w_slide = torch.tensor(1.0 / np.maximum(wsi_counts, 1.0), device=device, dtype=torch.float32)
        weights = w_slide if weights is None else (weights * w_slide)

    biopsy_to_idx = {str(b): i for i, b in enumerate(biopsies)}
    bag_idx = torch.tensor(
        [biopsy_to_idx[str(b)] for b in base_table["biopsy"].astype(str)],
        device=device,
        dtype=torch.long,
    )
    n_biopsies = len(biopsies)
    counts = torch.bincount(bag_idx, minlength=n_biopsies)

    # Optional biopsy-level auxiliary features: log1p(n_crops).
    bag_extra = None
    if config.get("morphology", False):
        bag_extra = torch.log1p(counts.to(torch.float32))[:, None]

    return {
        "features": features,
        "n_std_cols": n_std_cols,
        "bag_idx": bag_idx,
        "stain_ids": torch.tensor(stain_ids, device=device, dtype=torch.long),
        "weights": weights,
        "counts": counts,
        "bag_extra": bag_extra,
        "selected_stains": selected,
    }


def pool(x, kind, weights=None):
    if weights is None:
        if kind == "mean":
            return x.mean(0)
        if kind == "mean_max":
            return torch.cat([x.mean(0), x.amax(0)])
        if kind == "mean_std_q90":
            return torch.cat([x.mean(0), x.std(0, unbiased=False), torch.quantile(x, 0.9, dim=0)])
        if kind == "mean_std_q90_max":
            return torch.cat(
                [x.mean(0), x.std(0, unbiased=False), torch.quantile(x, 0.9, dim=0), x.amax(0)]
            )
        raise ValueError(f"Unknown pooling {kind}")
    w = weights / weights.sum().clamp_min(1e-10)
    mu = (x * w[:, None]).sum(0)
    if kind == "mean":
        return mu
    if kind == "mean_max":
        return torch.cat([mu, x.amax(0)])
    if kind == "mean_std_q90":
        var = ((x - mu[None, :]).square() * w[:, None]).sum(0)
        return torch.cat([mu, var.clamp_min(0.0).sqrt(), torch.quantile(x, 0.9, dim=0)])
    if kind == "mean_std_q90_max":
        var = ((x - mu[None, :]).square() * w[:, None]).sum(0)
        return torch.cat([mu, var.clamp_min(0.0).sqrt(), torch.quantile(x, 0.9, dim=0), x.amax(0)])
    raise ValueError(f"Unknown pooling {kind}")


def _pool_multiplier(kind):
    return {"mean": 1, "mean_max": 2, "mean_std_q90": 3, "mean_std_q90_max": 4}[kind]


def pooled_features(config, inputs, biopsies, device, stains_override=None):
    """Aggregate on GPU; stain absence is encoded separately from feature zero."""
    import pandas as pd

    # Keep exact legacy multi-readout pooling path when morphology/indicator/score_weight are off,
    # so existing unit tests and e00a/e00b baselines stay bit-compatible.
    use_extended = bool(
        config.get("morphology", False)
        or config.get("score_weight", False)
        or config.get("stain_mode") == "indicator"
        or isinstance(config.get("score_min"), dict)
    )
    if use_extended:
        ds = load_crop_dataset(config, inputs, biopsies, device, stains_override=stains_override)
        features = ds["features"]
        bag_idx = ds["bag_idx"].cpu().numpy()
        stain_ids = ds["stain_ids"].cpu().numpy()
        weights = ds["weights"]
        selected = ds["selected_stains"]
        stain_mode = config.get("stain_mode", "joint")
        channels = [STAINS.index(s) for s in selected] if stain_mode == "concat" else [None]
        by_bag = [[] for _ in range(len(biopsies))]
        for pos, b in enumerate(bag_idx):
            by_bag[b].append(pos)
        mult = _pool_multiplier(config["pooling"])
        rows = []
        for b in range(len(biopsies)):
            idxs = np.asarray(by_bag[b], dtype=np.int64)
            parts = []
            for ch in channels:
                sel = idxs if ch is None else idxs[stain_ids[idxs] == ch]
                if len(sel):
                    t_idx = torch.tensor(sel, device=device, dtype=torch.long)
                    w_sub = weights[t_idx] if weights is not None else None
                    val = pool(features[t_idx], config["pooling"], weights=w_sub)
                    exists = 1.0
                else:
                    val = features.new_zeros(features.shape[1] * mult)
                    exists = 0.0
                parts.append(val)
                parts.append(features.new_tensor([exists]))
            if ds["bag_extra"] is not None:
                parts.append(ds["bag_extra"][b])
            rows.append(torch.cat(parts))
        return torch.stack(rows)

    feature_map_file = os.environ.get("GLOMERULAR_FEATURE_MAP") or os.environ.get("PER657_FEATURE_MAP")
    if not feature_map_file:
        raise ValueError("GLOMERULAR_FEATURE_MAP must name the supplied dev-only feature mapping")
    feature_map = json.loads(Path(feature_map_file).read_text())
    pieces = []
    for readout in config["readouts"]:
        view = readout.get("view", "resize")
        if view not in ("resize", "tile"):
            raise ValueError(f"Unknown view {view}")
        table = pd.read_parquet(
            Path(inputs) / ("tiles_dev.parquet" if view == "tile" else "crops_dev.parquet")
        )
        arrays = []
        for name in readout["arrays"]:
            if Path(name).name != name or name not in feature_map:
                raise ValueError(f"Readout absent from verified feature map: {name}")
            a = np.load(feature_map[name], mmap_mode="r", allow_pickle=False)
            if a.ndim != 2 or len(a) != len(table):
                raise ValueError(f"Dev embedding/table alignment mismatch: {name}")
            cols = readout.get("columns")
            if cols is not None:
                if not 0 <= cols[0] < cols[1] <= a.shape[1]:
                    raise ValueError("Invalid feature column slice")
                a = a[:, cols[0] : cols[1]]
            arrays.append(a)
        if view == "tile" and config.get("score_min") is not None and "score" not in table:
            crops = pd.read_parquet(Path(inputs) / "crops_dev.parquet", columns=["det_id", "score"])
            table = table.merge(crops, on="det_id", how="left", validate="many_to_one", sort=False)
        table = table.copy()
        table["_row"] = np.arange(len(table))
        table["stain"] = table.stain.map(canonical_stain)
        if "kept" in table:
            table = table[table.kept.astype(bool)]
        table = _filter_by_score(table, config.get("score_min"))
        selected = [
            canonical_stain(s)
            for s in (stains_override if stains_override is not None else config.get("stains", STAINS))
        ]
        table = table[table.stain.isin(selected)]
        if not set(table.biopsy.astype(str)).issubset(set(map(str, biopsies))):
            raise ValueError("Feature table contains an out-of-cohort biopsy")
        features = torch.cat(
            [torch.as_tensor(np.array(a), device=device, dtype=torch.float32) for a in arrays], dim=1
        )
        if not torch.isfinite(features).all():
            raise ValueError("Nonfinite embedding")
        if view == "tile":
            ids, inverse = np.unique(table.det_id.to_numpy(), return_inverse=True)
            selected_rows = torch.tensor(table["_row"].to_numpy().copy(), device=device, dtype=torch.long)
            assignment = torch.tensor(inverse, device=device, dtype=torch.long)
            sums = features.new_zeros((len(ids), features.shape[1]))
            sums.index_add_(0, assignment, features[selected_rows])
            counts = torch.bincount(assignment, minlength=len(ids)).clamp_min(1)
            features = sums / counts[:, None]
            table = table.drop_duplicates("det_id").copy()
            table["_row"] = table.det_id.map({value: i for i, value in enumerate(ids)})
        groups = {str(b): x for b, x in table.groupby("biopsy", sort=False)}
        rows = []
        stain_mode = config.get("stain_mode", "joint")
        if stain_mode not in ("joint", "concat", "late_fusion"):
            raise ValueError("stain_mode must be joint, indicator, concat, or late_fusion")
        channels = selected if stain_mode == "concat" else [None]
        mult = _pool_multiplier(config["pooling"])
        for biopsy in biopsies:
            bag = groups.get(str(biopsy))
            parts = []
            for stain in channels:
                indices = (
                    []
                    if bag is None
                    else bag.loc[bag.stain == stain, "_row"].to_numpy()
                    if stain
                    else bag["_row"].to_numpy()
                )
                if len(indices):
                    value = pool(
                        features[
                            torch.tensor(np.array(indices, copy=True), device=device, dtype=torch.long)
                        ],
                        config["pooling"],
                    )
                    exists = 1.0
                else:
                    value = features.new_zeros(features.shape[1] * mult)
                    exists = 0.0
                parts.append(value)
                parts.append(features.new_tensor([exists]))
            rows.append(torch.cat(parts))
        pieces.append(torch.stack(rows))
        del features
    if not pieces:
        raise ValueError("At least one readout required")
    return torch.cat(pieces, dim=1)


def standardize_fit(x):
    mean, scale = x.mean(0), x.std(0, unbiased=False)
    return mean, scale.clamp_min(1e-6)


class LogisticProbe:
    """Full-batch L2 logistic regression, many independently masked endpoints."""

    def __init__(self, C, max_iter=100):
        self.C, self.max_iter = float(C), max_iter

    def fit(self, x, y):
        finite = torch.isfinite(y)
        observed = finite.sum(0)
        positive = torch.where(finite, y, 0).sum(0)
        self.constant = (positive + 1) / (observed + 2)
        self.active = (positive > 0) & (positive < observed)
        self.w = x.new_zeros((x.shape[1], int(self.active.sum())), requires_grad=True)
        self.b = torch.logit(self.constant[self.active]).detach().requires_grad_()
        if not self.active.any():
            return self
        mask = finite[:, self.active]
        target = torch.nan_to_num(y[:, self.active])
        optimizer = torch.optim.LBFGS(
            [self.w, self.b],
            max_iter=self.max_iter,
            tolerance_grad=1e-6,
            tolerance_change=1e-9,
            line_search_fn="strong_wolfe",
            history_size=10,
        )

        def closure():
            optimizer.zero_grad()
            logits = x @ self.w + self.b
            loss = (
                (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * mask).sum()
                + self.w.square().sum() / (2 * self.C)
            ) / self.active.sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        self.w, self.b = self.w.detach(), self.b.detach()
        return self

    @torch.no_grad()
    def predict(self, x):
        p = self.constant.expand(len(x), -1).clone()
        p[:, self.active] = (x @ self.w + self.b).sigmoid()
        return p


def endpoint_quality(y, p, metric="auroc"):
    score = []
    for truth, pred in zip(y.T, p.T):
        known = np.isfinite(truth)
        if metric == "bce":
            if known.any() and len(np.unique(truth[known])) == 2:
                pp = np.clip(pred[known], 1e-7, 1.0 - 1e-7)
                yy = truth[known]
                bce = -(yy * np.log(pp) + (1.0 - yy) * np.log(1.0 - pp)).mean()
                score.append(-float(bce))
            else:
                score.append(-1e9)
        else:
            if len(np.unique(truth[known])) == 2:
                score.append(roc_auc_score(truth[known], pred[known]))
            else:
                score.append(0.0)
    return np.array(score)


def select_logistic(x, y, inner_train, inner_val, outer_train, heldout, config, return_val=False):
    """Choose C and F1 threshold only on the grouped inner validation subset."""
    mean, scale = standardize_fit(x[inner_train])
    z = (x - mean) / scale
    grid = config.get("C_grid", [0.001, 0.01, 0.1, 1.0])
    if not grid or min(grid) <= 0:
        raise ValueError("C_grid must contain positive values")
    metric = config.get("select_metric", "auroc")
    candidates = []
    quality = []
    y_val_np = y[inner_val].cpu().numpy()
    for C in grid:
        model = LogisticProbe(C, config.get("max_iter", 100)).fit(z[inner_train], y[inner_train])
        p = model.predict(z[inner_val]).cpu().numpy()
        candidates.append(p)
        quality.append(endpoint_quality(y_val_np, p, metric=metric))
    best = np.argmax(quality, axis=0)
    inner_pred = np.stack(candidates)[
        best, np.arange(len(inner_val))[:, None], np.arange(y.shape[1])[None, :]
    ]
    thresholds = calibrate_thresholds(y_val_np, inner_pred)
    mean, scale = standardize_fit(x[outer_train])
    z = (x - mean) / scale
    output = x.new_empty((len(heldout), y.shape[1]))
    for choice in np.unique(best):
        columns = np.flatnonzero(best == choice)
        model = LogisticProbe(grid[choice], config.get("max_iter", 100)).fit(
            z[outer_train], y[outer_train][:, columns]
        )
        output[:, columns] = model.predict(z[heldout])
    cs = [float(grid[j]) for j in best]
    if return_val:
        return output, thresholds, cs, inner_pred
    return output, thresholds, cs


def calibrate_thresholds(y, p):
    out = np.full(y.shape[1], 0.5, dtype=np.float32)
    for j in range(y.shape[1]):
        mask = np.isfinite(y[:, j])
        if len(np.unique(y[mask, j])) < 2:
            continue
        grid = np.unique(np.r_[0.5, np.quantile(p[mask, j], np.linspace(0, 1, 51))])
        pred = p[mask, j, None] >= grid[None, :]
        positive = y[mask, j, None] == 1
        tp = (pred & positive).sum(0)
        denom = pred.sum(0) + positive.sum()
        scores = np.divide(2 * tp, denom, out=np.zeros(len(grid), dtype=float), where=denom > 0)
        ties = np.flatnonzero(scores == scores.max())
        out[j] = grid[ties[np.argmin(abs(grid[ties] - 0.5))]]
    return out


def ridge_fit_predict(x, y, query, alpha):
    known = torch.isfinite(y)
    if not known.any():
        return query.new_full((len(query),), 0.5)
    target = y[known]
    mean = target.mean()
    if len(target) < 2:
        return mean.expand(len(query))
    a = x[known]
    center = a.mean(0)
    a = a - center
    kernel = a @ a.T
    kernel.diagonal().add_(alpha)
    coeff = torch.linalg.solve(kernel, target - mean)
    return (query - center) @ a.T @ coeff + mean


def select_ridge(x, y, inner_train, inner_val, outer_train, heldout, config, return_val=False):
    mean, scale = standardize_fit(x[inner_train])
    z = (x - mean) / scale
    grid = config.get("ridge_alphas", [0.1, 1.0, 10.0, 100.0])
    if not grid or min(grid) <= 0:
        raise ValueError("ridge_alphas must be positive")
    choices, preds, val_preds = [], [], []
    for j in range(y.shape[1]):
        known = torch.isfinite(y[inner_val, j])
        losses = []
        cand_j = []
        for alpha in grid:
            p = ridge_fit_predict(z[inner_train], y[inner_train, j], z[inner_val], alpha)
            cand_j.append(p)
            losses.append(
                float((p[known] - y[inner_val, j][known]).square().mean()) if known.any() else 0.0
            )
        best_idx = int(np.argmin(losses))
        choices.append(grid[best_idx])
        val_preds.append(cand_j[best_idx])
    mean, scale = standardize_fit(x[outer_train])
    z = (x - mean) / scale
    for j, alpha in enumerate(choices):
        preds.append(ridge_fit_predict(z[outer_train], y[outer_train, j], z[heldout], alpha))
    out = torch.stack(preds, dim=1)
    if return_val:
        return out, choices, torch.stack(val_preds, dim=1)
    return out, choices


def select_ordinal_bag(x, lo, hi, inner_train, inner_val, outer_train, heldout, config):
    """Fit monotone CumulativeOrdinalHead on bag features via interval-censored NLL."""
    device = x.device
    lo_t = torch.as_tensor(lo, device=device, dtype=torch.float32)
    hi_t = torch.as_tensor(hi, device=device, dtype=torch.float32)
    n_keys = lo_t.shape[1]
    mean, scale = standardize_fit(x[inner_train])
    z = (x - mean) / scale

    def fit_one(z_tr, lo_tr, hi_tr, z_eval, wd, max_iter=80):
        valid = torch.isfinite(lo_tr) & torch.isfinite(hi_tr) & ~((lo_tr == 0) & (hi_tr == 4))
        obs = valid.sum(0)
        # Active keys have informative observations with both 0 and >0 outcomes.
        pos1 = (valid & (lo_tr >= 1)).sum(0)
        neg1 = (valid & (hi_tr == 0)).sum(0)
        active = (obs >= 2) & (pos1 > 0) & (neg1 > 0)
        # Fallback constant cumulative probs from empirical smoothed thresholds.
        const = torch.zeros((n_keys, 4), device=device, dtype=torch.float32)
        for thr in range(1, 5):
            k_pos = (torch.isfinite(lo_tr) & (lo_tr >= thr)).sum(0)
            k_neg = (torch.isfinite(hi_tr) & (hi_tr < thr)).sum(0)
            const[:, thr - 1] = (k_pos + 1.0) / (k_pos + k_neg + 2.0)
        const = torch.cummin(const, dim=-1).values
        out = const[None, :, :].expand(len(z_eval), -1, -1).clone()
        if not active.any():
            return out
        act_idx = active.nonzero(as_tuple=True)[0]
        m_act = len(act_idx)
        w = torch.zeros((z_tr.shape[1], m_act, 4), device=device, requires_grad=True)
        b = torch.zeros((m_act, 4), device=device)
        b[:, 0] = torch.logit(const[act_idx, 0].clamp(1e-4, 1.0 - 1e-4))
        b = b.detach().requires_grad_()
        lo_a, hi_a = lo_tr[:, act_idx], hi_tr[:, act_idx]
        opt = torch.optim.LBFGS(
            [w, b], max_iter=max_iter, tolerance_grad=1e-6, line_search_fn="strong_wolfe", history_size=10
        )

        def closure():
            opt.zero_grad()
            raw = torch.einsum("nd,dkc->nkc", z_tr, w) + b[None, :, :]
            cp = monotone_cumulative_logits(raw).sigmoid().clamp(1e-7, 1.0 - 1e-7)
            cp = torch.cummin(cp, dim=-1).values
            elem = interval_censored_nll(cp, lo_a, hi_a, reduction="none")
            v_a = torch.isfinite(lo_a) & torch.isfinite(hi_a) & ~((lo_a == 0) & (hi_a == 4))
            per_k = elem.sum(0) / v_a.sum(0).clamp_min(1)
            loss = (per_k + 0.5 * wd * w.square().sum(dim=(0, 2))).sum() / m_act
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            raw_e = torch.einsum("nd,dkc->nkc", z_eval, w) + b[None, :, :]
            cp_e = torch.cummin(monotone_cumulative_logits(raw_e).sigmoid().clamp(1e-7, 1.0 - 1e-7), dim=-1).values
            out[:, act_idx] = cp_e
        return out

    wd_grid = config.get("ordinal_wd_grid", [0.01, 0.05, 0.25, 1.0, 5.0, 20.0])
    cands, losses = [], []
    v_val = torch.isfinite(lo_t[inner_val]) & torch.isfinite(hi_t[inner_val]) & ~(
        (lo_t[inner_val] == 0) & (hi_t[inner_val] == 4)
    )
    for wd in wd_grid:
        cp_val = fit_one(z[inner_train], lo_t[inner_train], hi_t[inner_train], z[inner_val], wd)
        elem = interval_censored_nll(cp_val, lo_t[inner_val], hi_t[inner_val], reduction="none")
        key_loss = (elem.sum(0) / v_val.sum(0).clamp_min(1)).cpu().numpy()
        key_loss[v_val.sum(0).cpu().numpy() == 0] = 0.0
        cands.append(cp_val.cpu().numpy())
        losses.append(key_loss)
    best = np.argmin(losses, axis=0)
    val_cp = np.stack(cands)[best, np.arange(len(inner_val))[:, None], np.arange(n_keys)[None, :], :]

    mean, scale = standardize_fit(x[outer_train])
    z = (x - mean) / scale
    held_cp = np.zeros((len(heldout), n_keys, 4), dtype=np.float32)
    for choice in np.unique(best):
        cols = np.flatnonzero(best == choice)
        cp_h = fit_one(
            z[outer_train],
            lo_t[outer_train][:, cols],
            hi_t[outer_train][:, cols],
            z[heldout],
            wd_grid[choice],
        )
        # Re-index only selected columns cleanly.
        held_cp[:, cols, :] = cp_h.cpu().numpy()
    return held_cp, val_cp, [float(wd_grid[j]) for j in best]


def cumulative_targets(lo, hi):
    thresholds = np.arange(1, 5)
    return np.where(
        lo[..., None] >= thresholds, 1.0, np.where(hi[..., None] < thresholds, 0.0, np.nan)
    ).astype(np.float32)


def pack_mil_targets(presence, lo, hi, anchors, schema, anchor_mode="cumulative"):
    """Pack presence, cumulative, and anchor targets into unified [N, M] in [0, 1]."""
    n, k = presence.shape
    cum = cumulative_targets(lo, hi).reshape(n, 4 * k)
    regimes = schema["regimes"]
    focal_flags = [r == "focal_entity" for r in regimes] + [False] * (4 * k)
    regime_map = {"focal_entity": 0, "diffuse_pattern": 1, "proportion": 2}
    regime_ids = [regime_map.get(r, 1) for r in regimes] + [2] * (4 * k)
    axis_ids = ([0] * schema["n_lesions"]) + ([1] * (k - schema["n_lesions"])) + ([2] * (4 * k))

    anchor_cols = []
    anchor_regimes = schema["anchor_regimes"]
    if anchor_mode == "cumulative":
        # gs (0), g>=1..3 (1..3), cg_lm>=1..3 (4..6), cg_all>=1..3 (7..9), fsgs_bin (10), fsgs_frac (11)
        anchor_cols.append(anchors[:, 0:1])
        focal_flags.append(anchor_regimes[0] == "focal_entity")
        regime_ids.append(regime_map.get(anchor_regimes[0], 2))
        for a_idx in (1, 2, 3):
            v = anchors[:, a_idx]
            for thr in (1, 2, 3):
                col = np.where(np.isfinite(v), (v >= thr).astype(np.float32), np.nan)
                anchor_cols.append(col[:, None])
                focal_flags.append(anchor_regimes[a_idx] == "focal_entity")
                regime_ids.append(regime_map.get(anchor_regimes[a_idx], 0))
        anchor_cols.append(anchors[:, 4:5])
        focal_flags.append(anchor_regimes[4] == "focal_entity")
        regime_ids.append(regime_map.get(anchor_regimes[4], 0))
        anchor_cols.append(anchors[:, 5:6])
        focal_flags.append(anchor_regimes[5] == "focal_entity")
        regime_ids.append(regime_map.get(anchor_regimes[5], 2))
    elif anchor_mode == "scaled":
        for a_idx in range(6):
            v = anchors[:, a_idx]
            scale = 3.0 if a_idx in (1, 2, 3) else 1.0
            anchor_cols.append((v / scale)[:, None])
            focal_flags.append(anchor_regimes[a_idx] == "focal_entity")
            regime_ids.append(regime_map.get(anchor_regimes[a_idx], 1))
    else:
        raise ValueError(f"Unknown anchor_mode: {anchor_mode}")

    a_mat = np.concatenate(anchor_cols, axis=1).astype(np.float32)
    axis_ids.extend([3] * a_mat.shape[1])
    y_all = np.concatenate([presence, cum, a_mat], axis=1).astype(np.float32)
    return {
        "y": y_all,
        "focal_mask": np.array(focal_flags, dtype=bool),
        "regime_ids": np.array(regime_ids, dtype=np.int64),
        "axis_ids": np.array(axis_ids, dtype=np.int64),
        "k": k,
        "anchor_start": 5 * k,
        "anchor_mode": anchor_mode,
    }


def unpack_mil_predictions(preds, k, anchor_mode="cumulative", ordinal_post="min_accum"):
    """Unpack unified [N, M] predictions into presence, cumulative [N, K, 4], anchors [N, 6]."""
    pres = np.clip(preds[:, :k], 0.0, 1.0).astype(np.float32)
    cp = np.clip(preds[:, k : 5 * k].reshape(-1, k, 4), 0.0, 1.0).astype(np.float32)
    if ordinal_post == "pava":
        cp = pava_nonincreasing(cp)
    elif ordinal_post == "min_accum":
        cp = np.minimum.accumulate(cp, axis=2)
    cp = np.clip(cp, 0.0, 1.0)
    a_raw = np.clip(preds[:, 5 * k :], 0.0, 1.0)
    n = len(preds)
    anchors = np.zeros((n, 6), dtype=np.float32)
    if anchor_mode == "cumulative":
        anchors[:, 0] = a_raw[:, 0]
        anchors[:, 1] = a_raw[:, 1:4].sum(axis=1)
        anchors[:, 2] = a_raw[:, 4:7].sum(axis=1)
        anchors[:, 3] = a_raw[:, 7:10].sum(axis=1)
        anchors[:, 4] = a_raw[:, 10]
        anchors[:, 5] = a_raw[:, 11]
    else:
        anchors[:, 0] = a_raw[:, 0]
        anchors[:, 1:4] = a_raw[:, 1:4] * 3.0
        anchors[:, 4] = a_raw[:, 4]
        anchors[:, 5] = a_raw[:, 5]
    anchors[:, [0, 4, 5]] = np.clip(anchors[:, [0, 4, 5]], 0.0, 1.0)
    anchors[:, [1, 2, 3]] = np.clip(anchors[:, [1, 2, 3]], 0.0, 3.0)
    return pres, cp, anchors


def _subset_ragged(ds, biopsy_indices, device):
    """Extract crops for biopsy_indices, remapping non-empty bags to 0..B_valid-1."""
    b_idx = torch.as_tensor(biopsy_indices, device=device, dtype=torch.long)
    n_sub = len(b_idx)
    n_total = len(ds["counts"])
    lookup = torch.full((n_total,), -1, device=device, dtype=torch.long)
    lookup[b_idx] = torch.arange(n_sub, device=device, dtype=torch.long)
    mapped = lookup[ds["bag_idx"]]
    keep = mapped >= 0
    sub_feats = ds["features"][keep]
    sub_bag_full = mapped[keep]
    sub_weights = ds["weights"][keep] if ds["weights"] is not None else None

    counts = torch.bincount(sub_bag_full, minlength=n_sub)
    valid_bags = (counts > 0).nonzero(as_tuple=True)[0]
    remap_valid = torch.full((n_sub,), -1, device=device, dtype=torch.long)
    remap_valid[valid_bags] = torch.arange(len(valid_bags), device=device, dtype=torch.long)
    sub_bag = remap_valid[sub_bag_full]
    sub_extra = ds["bag_extra"][b_idx] if ds["bag_extra"] is not None else None
    return {
        "features": sub_feats,
        "bag_idx": sub_bag,
        "weights": sub_weights,
        "valid_bags": valid_bags,
        "n_bags_total": n_sub,
        "n_bags_valid": len(valid_bags),
        "counts": counts,
        "bag_extra": sub_extra,
    }


def _standardize_crop_subset(train_sub, eval_sub, n_std_cols):
    x_tr = train_sub["features"]
    x_ev = eval_sub["features"]
    if len(x_tr) == 0:
        return x_tr, x_ev, train_sub["bag_extra"], eval_sub["bag_extra"]
    mu = x_tr[:, :n_std_cols].mean(0)
    sd = x_tr[:, :n_std_cols].std(0, unbiased=False).clamp_min(1e-6)
    z_tr = x_tr.clone()
    z_tr[:, :n_std_cols] = (x_tr[:, :n_std_cols] - mu) / sd
    z_ev = x_ev.clone()
    if len(x_ev):
        z_ev[:, :n_std_cols] = (x_ev[:, :n_std_cols] - mu) / sd
    ex_tr, ex_ev = train_sub["bag_extra"], eval_sub["bag_extra"]
    if ex_tr is not None:
        e_mu = ex_tr.mean(0)
        e_sd = ex_tr.std(0, unbiased=False).clamp_min(1e-6)
        ex_tr = (ex_tr - e_mu) / e_sd
        ex_ev = (ex_ev - e_mu) / e_sd
    return z_tr, z_ev, ex_tr, ex_ev


def _build_mil_model(in_features, n_active, prior_logits, focal_active, regime_active, median_bag, bag_extra_dim, config, ordinal_groups):
    return RaggedMILModel(
        in_features=in_features,
        n_targets=n_active,
        pooling=config["pooling"],
        prior_logits=prior_logits,
        median_bag_size=median_bag,
        bag_extra_dim=bag_extra_dim,
        focal_mask=focal_active,
        regime_ids=regime_active,
        focal_pool=config.get("focal_pool", "focal_lse"),
        diffuse_pool=config.get("diffuse_pool", "mean_prob"),
        proportion_pool=config.get("proportion_pool"),
        focal_tau=config.get("focal_tau", 2.0),
        focal_topk=config.get("focal_topk"),
        tau=config.get("tau", 1.0),
        learnable_tau=config.get("learnable_tau", False),
        mixture=config.get("mixture", False),
        topk=config.get("topk"),
        normalize_by_bag_size=config.get("normalize_by_bag_size", True),
        logistic_sum_inference=config.get("logistic_sum_inference", False),
        inference_beta=config.get("inference_beta", 1.0),
        inference_gamma=config.get("inference_gamma", 2.0),
        exact_reference=config.get("exact_reference", False),
        shared_gate=config.get("shared_gate", False),
        abmil_hidden=config.get("abmil_hidden", 64),
        abmil_heads=config.get("abmil_heads", 1),
        abmil_dropout=config.get("abmil_dropout", 0.25),
        bottleneck_dim=config.get("bottleneck_dim", 0),
        bottleneck_dropout=config.get("bottleneck_dropout", 0.2),
        ordinal_groups=ordinal_groups,
    )


def fit_predict_mil_split(
    ds,
    packed,
    lo_all,
    hi_all,
    inner_train,
    inner_val,
    outer_train,
    heldout,
    config,
    device,
    seed=42,
):
    """Train and select MIL hyperparameters strictly on inner_val, refit on outer_train."""
    y_full = torch.as_tensor(packed["y"], device=device, dtype=torch.float32)
    lo_full = torch.as_tensor(lo_all, device=device, dtype=torch.float32)
    hi_full = torch.as_tensor(hi_all, device=device, dtype=torch.float32)
    focal_full = torch.as_tensor(packed["focal_mask"], device=device, dtype=torch.bool)
    regime_full = torch.as_tensor(packed["regime_ids"], device=device, dtype=torch.long)
    axis_full = torch.as_tensor(packed["axis_ids"], device=device, dtype=torch.long)
    k = packed["k"]
    m_total = y_full.shape[1]
    use_ordinal = config.get("loss_mode", "bce") == "ordinal_nll"
    bottleneck_dim = int(config.get("bottleneck_dim", 0))
    two_stage = bool(config.get("two_stage_bottleneck", False)) and bottleneck_dim > 0
    fisher_l2 = bool(config.get("fisher_l2", False))
    is_shared = (
        config["pooling"] == "gated_abmil"
        or (bottleneck_dim > 0 and not two_stage)
        or (config["pooling"] == "gated_ratio" and config.get("shared_gate", False))
    )
    pos_weight_max = float(config.get("pos_weight_max", 0.0))
    focal_gamma_neg = float(config.get("focal_gamma_neg", 0.0))
    balanced_val = config.get("val_metric", "bce") == "balanced_bce"
    recalibrate_bias = bool(config.get("recalibrate_bias", focal_gamma_neg > 0.0))

    wd_grid = config.get("wd_grid", [0.01, 0.05, 0.25, 1.0, 4.0])
    max_epochs = int(config.get("max_epochs", 120))
    eval_every = int(config.get("eval_every", 5))
    lr = float(config.get("lr", 0.03))
    bag_extra_dim = ds["bag_extra"].shape[1] if ds["bag_extra"] is not None else 0

    def compute_priors_and_active(bag_indices, valid_bags):
        # Compute priors on ALL train biopsies (or valid non-empty train bags for fitting).
        y_all_tr = y_full[bag_indices]
        fin_all = torch.isfinite(y_all_tr)
        obs_all = fin_all.sum(0)
        pos_all = torch.where(fin_all, y_all_tr, 0.0).sum(0)
        prior = (pos_all + 1.0) / (obs_all + 2.0)

        y_tr = y_all_tr[valid_bags]
        fin = torch.isfinite(y_tr)
        obs = fin.sum(0)
        vals_min = torch.where(fin, y_tr, torch.inf).amin(0)
        vals_max = torch.where(fin, y_tr, -torch.inf).amax(0)
        active = (obs >= 2) & ((vals_max - vals_min) > 1e-6)
        if use_ordinal:
            # Expand 4 cumulative columns only for genuinely multi-bin ordinal keys (>=2 cases with lo>=2 in train).
            lo_tr_k = lo_full[bag_indices][valid_bags]
            multi_bin = (torch.isfinite(lo_tr_k) & (lo_tr_k >= 2)).sum(0) >= 2
            ord_act = active[k : 5 * k].view(k, 4).any(dim=1) & multi_bin
            # Keep single-threshold binary cumulative cols as-is; ensure all 4 cols active for multi-bin ordinal keys.
            cur_cum = active[k : 5 * k].view(k, 4)
            active[k : 5 * k] = torch.where(ord_act[:, None], torch.ones_like(cur_cum), cur_cum).reshape(-1)
        return prior.clamp(1e-4, 1.0 - 1e-4), active

    def _augment_with_stage1(tr_idx, ev_idx):
        """Fit Stage-1 shared multitask bottleneck strictly on tr_idx and return augmented [z, h] tensors."""
        tr_sub = _subset_ragged(ds, tr_idx, device)
        ev_sub = _subset_ragged(ds, ev_idx, device)
        prior, active = compute_priors_and_active(tr_idx, tr_sub["valid_bags"])
        if tr_sub["n_bags_valid"] == 0 or not active.any():
            return None, None
        z_tr, z_ev, ex_tr, ex_ev = _standardize_crop_subset(tr_sub, ev_sub, ds["n_std_cols"])
        ex_tr_v = ex_tr[tr_sub["valid_bags"]] if ex_tr is not None else None
        act_cols = active.nonzero(as_tuple=True)[0]
        y_tr_v = y_full[tr_idx][tr_sub["valid_bags"]][:, act_cols]
        known_tr = torch.isfinite(y_tr_v)
        median_bag = float(tr_sub["counts"][tr_sub["valid_bags"]].float().median().item())
        s1_wd = float(config.get("stage1_wd", 1.5))
        s1_ep = int(config.get("stage1_epochs", 100))
        torch.manual_seed(seed)
        s1_model = _build_mil_model(
            in_features=z_tr.shape[1],
            n_active=len(act_cols),
            prior_logits=torch.logit(prior[act_cols]),
            focal_active=focal_full[act_cols],
            regime_active=regime_full[act_cols],
            median_bag=median_bag,
            bag_extra_dim=bag_extra_dim,
            config=config,
            ordinal_groups=None,
        ).to(device)
        opt = torch.optim.Adam(s1_model.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=s1_ep, eta_min=lr * 0.005)
        ax_act = axis_full[act_cols]
        ax_w = torch.zeros(len(act_cols), device=device, dtype=torch.float32)
        present_axes = [a for a in range(4) if (ax_act == a).any()]
        for a in present_axes:
            m_a = ax_act == a
            ax_w[m_a] = 1.0 / (len(present_axes) * m_a.sum().float())
        for _ in range(s1_ep):
            s1_model.train()
            opt.zero_grad()
            outs = s1_model.forward_outputs(
                z_tr, tr_sub["bag_idx"], tr_sub["n_bags_valid"], weights=tr_sub["weights"], bag_extra=ex_tr_v, infer=False
            )
            per_col = compute_mil_per_target_loss(outs, y_tr_v, known_tr)
            l2 = s1_model.l2_penalty_per_target()
            loss = (ax_w * per_col).sum() + 0.5 * s1_wd * (
                (ax_w * l2).sum() + s1_model.shared_l2_penalty() / max(1, bottleneck_dim)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(s1_model.parameters(), 10.0)
            opt.step()
            sched.step()
        s1_model.eval()
        with torch.no_grad():
            h_tr = F.gelu(s1_model.enc_ln(s1_model.enc_proj(z_tr)))
            h_mu, h_sd = h_tr.mean(0), h_tr.std(0, unbiased=False).clamp_min(1e-6)
            h_tr = (h_tr - h_mu) / h_sd
            z_tr_aug = torch.cat([z_tr, h_tr], dim=1)
            if len(z_ev):
                h_ev = (F.gelu(s1_model.enc_ln(s1_model.enc_proj(z_ev))) - h_mu) / h_sd
                z_ev_aug = torch.cat([z_ev, h_ev], dim=1)
            else:
                z_ev_aug = z_ev.new_empty((0, z_tr_aug.shape[1]))
        return z_tr_aug, z_ev_aug

    stage1_cache = {}

    def run_training(tr_idx, ev_idx, wd, epochs_target, record_val=False, snap_epochs=None, col_subset=None, cache_key=None):
        """Train MIL on tr_idx and evaluate on ev_idx (optionally tracking val curve or snapshots)."""
        tr_sub = _subset_ragged(ds, tr_idx, device)
        ev_sub = _subset_ragged(ds, ev_idx, device)
        prior, active = compute_priors_and_active(tr_idx, tr_sub["valid_bags"])
        if col_subset is not None:
            sub_mask = torch.zeros(m_total, dtype=torch.bool, device=device)
            sub_mask[col_subset] = True
            active = active & sub_mask
        if tr_sub["n_bags_valid"] == 0 or not active.any():
            p_ev = prior[None, :].expand(len(ev_idx), -1).clone()
            return {"final_pred": p_ev, "prior": prior, "val_curve": None, "val_preds": None, "extra": {}}

        z_tr, z_ev, ex_tr, ex_ev = _standardize_crop_subset(tr_sub, ev_sub, ds["n_std_cols"])
        if two_stage:
            if cache_key not in stage1_cache:
                stage1_cache[cache_key] = _augment_with_stage1(tr_idx, ev_idx)
            z_tr_aug, z_ev_aug = stage1_cache[cache_key]
            if z_tr_aug is not None:
                z_tr, z_ev = z_tr_aug, z_ev_aug
        ex_tr_v = ex_tr[tr_sub["valid_bags"]] if ex_tr is not None else None
        ex_ev_v = ex_ev[ev_sub["valid_bags"]] if ex_ev is not None else None

        act_cols = active.nonzero(as_tuple=True)[0]
        # Preserve contiguous ordinal group if use_ordinal.
        ord_groups = None
        lo_tr_ord = hi_tr_ord = lo_ev_ord = hi_ev_ord = None
        if use_ordinal:
            lo_tr_all_k = lo_full[tr_idx][tr_sub["valid_bags"]]
            multi_bin = (torch.isfinite(lo_tr_all_k) & (lo_tr_all_k >= 2)).sum(0) >= 2
            ord_mask = (act_cols >= k) & (act_cols < 5 * k)
            if ord_mask.any():
                cand_keys = torch.unique((act_cols[ord_mask] - k) // 4, sorted=True)
                ord_keys = cand_keys[multi_bin[cand_keys]]
                if len(ord_keys):
                    o_cols = (k + ord_keys[:, None] * 4 + torch.arange(4, device=device)[None, :]).reshape(-1)
                    is_o = torch.isin(act_cols, o_cols)
                    non_ord_pre = act_cols[(act_cols < k) & ~is_o]
                    non_ord_other = act_cols[(act_cols >= k) & ~is_o]
                    act_cols = torch.cat([non_ord_pre, o_cols, non_ord_other])
                    ord_groups = (len(non_ord_pre), len(ord_keys))
                    lo_tr_ord = lo_tr_all_k[:, ord_keys]
                    hi_tr_ord = hi_full[tr_idx][tr_sub["valid_bags"]][:, ord_keys]
                    if ev_sub["n_bags_valid"] > 0:
                        lo_ev_ord = lo_full[ev_idx][ev_sub["valid_bags"]][:, ord_keys]
                        hi_ev_ord = hi_full[ev_idx][ev_sub["valid_bags"]][:, ord_keys]

        y_tr_v = y_full[tr_idx][tr_sub["valid_bags"]][:, act_cols]
        known_tr = torch.isfinite(y_tr_v)
        y_ev_v = y_full[ev_idx][ev_sub["valid_bags"]][:, act_cols] if ev_sub["n_bags_valid"] > 0 else None
        known_ev = torch.isfinite(y_ev_v) if y_ev_v is not None else None

        # Optional moderated positive-class weighting (binary columns only) + exact Bayes log-odds correction.
        pos_w = None
        log_pw = None
        if pos_weight_max > 1.0:
            t_tr = y_tr_v.nan_to_num(0.0)
            is_bin = ((t_tr == 0.0) | (t_tr == 1.0) | ~known_tr).all(dim=0)
            n_pos = (known_tr & (t_tr == 1.0)).sum(dim=0).to(torch.float32)
            n_neg = (known_tr & (t_tr == 0.0)).sum(dim=0).to(torch.float32)
            raw_pw = torch.sqrt(n_neg / n_pos.clamp_min(1.0)).clamp(1.0, pos_weight_max)
            pos_w = torch.where(is_bin, raw_pw, torch.ones_like(raw_pw))
            log_pw = torch.log(pos_w)

        median_bag = float(tr_sub["counts"][tr_sub["valid_bags"]].float().median().item())
        torch.manual_seed(seed)
        model_cfg = {**config, "bottleneck_dim": 0} if two_stage else config
        model = _build_mil_model(
            in_features=z_tr.shape[1],
            n_active=len(act_cols),
            prior_logits=torch.logit(prior[act_cols]),
            focal_active=focal_full[act_cols],
            regime_active=regime_full[act_cols],
            median_bag=median_bag,
            bag_extra_dim=bag_extra_dim,
            config=model_cfg,
            ordinal_groups=ord_groups,
        ).to(device)

        # Use higher lr for scalar pooling parameters (raw_tau, mixture_logit) so they explore freely.
        pool_params = [p for n, p in model.named_parameters() if n in ("raw_tau", "mixture_logit") and p.requires_grad]
        base_params = [p for n, p in model.named_parameters() if n not in ("raw_tau", "mixture_logit") and p.requires_grad]
        param_groups = [{"params": base_params, "lr": lr}]
        if pool_params:
            param_groups.append({"params": pool_params, "lr": lr * 3.0})
        optimizer = torch.optim.Adam(param_groups)
        use_cosine = bool(config.get("cosine_lr", True))
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=lr * 0.005)
            if use_cosine
            else None
        )

        # Axis weights for shared backbone (balanced across lesions, attrs, props, anchors).
        ax_act = axis_full[act_cols]
        if is_shared:
            ax_w = torch.zeros(len(act_cols), device=device, dtype=torch.float32)
            present_axes = [a for a in range(4) if (ax_act == a).any()]
            for a in present_axes:
                m_a = ax_act == a
                ax_w[m_a] = 1.0 / (len(present_axes) * m_a.sum().float())
        else:
            ax_w = None

        checkpoints = []
        val_losses = []
        val_pred_list = []
        snap_pred = prior[None, :].expand(len(ev_idx), -1).clone()
        snap_tau = {}
        snap_mix = {}
        snap_set = set(snap_epochs.values()) if snap_epochs is not None else set()

        def eval_ev():
            model.eval()
            with torch.no_grad():
                p_full = prior[None, :].expand(len(ev_idx), -1).clone()
                if ev_sub["n_bags_valid"] > 0:
                    outs = model.forward_outputs(
                        z_ev,
                        ev_sub["bag_idx"],
                        ev_sub["n_bags_valid"],
                        weights=ev_sub["weights"],
                        bag_extra=ex_ev_v,
                        infer=True,
                    )
                    prob_ev = outs["prob"].clamp(1e-7, 1.0 - 1e-7)
                    if log_pw is not None:
                        # Exact closed-form Bayes prior-shift recalibration: logit(p_cal) = logit(p) - log(w_pos).
                        prob_ev = torch.sigmoid(torch.logit(prob_ev) - log_pw[None, :])
                    p_full[ev_sub["valid_bags"][:, None], act_cols[None, :]] = prob_ev.clamp(0.0, 1.0)
                    ev_outs = {"prob": prob_ev, "logit": None, "log_neg": None} if (log_pw is not None or balanced_val or focal_gamma_neg > 0.0) else outs
                    ev_loss = compute_mil_per_target_loss(
                        ev_outs,
                        y_ev_v,
                        known_ev,
                        ordinal_groups=ord_groups,
                        lo_ord=lo_ev_ord,
                        hi_ord=hi_ev_ord,
                        focal_gamma_neg=focal_gamma_neg,
                        balanced_eval=balanced_val,
                    )
                else:
                    ev_loss = torch.zeros(len(act_cols), device=device)
            return p_full, ev_loss

        for ep in range(1, epochs_target + 1):
            model.train()
            optimizer.zero_grad()
            outs = model.forward_outputs(
                z_tr,
                tr_sub["bag_idx"],
                tr_sub["n_bags_valid"],
                weights=tr_sub["weights"],
                bag_extra=ex_tr_v,
                infer=False,
            )
            per_col = compute_mil_per_target_loss(
                outs,
                y_tr_v,
                known_tr,
                ordinal_groups=ord_groups,
                lo_ord=lo_tr_ord,
                hi_ord=hi_tr_ord,
                pos_weight=pos_w,
                focal_gamma_neg=focal_gamma_neg,
            )
            l2 = model.l2_penalty_per_target()
            if fisher_l2:
                # Inverse Fisher-information L2 scaling: rare targets (low p*(1-p)) get stronger L2,
                # well-powered targets (gs, Glomerular sclerosis) get proportionally gentler L2.
                p_bar = prior[act_cols].clamp(0.01, 0.99)
                f_scale = (0.04 / (p_bar * (1.0 - p_bar))).clamp(0.15, 2.5)
                l2 = l2 * f_scale
            if is_shared:
                # Balanced multi-axis loss + matched weight decay on head and shared backbone.
                shared_scale = max(
                    1,
                    (2 * int(config.get("abmil_hidden", 64)) if config["pooling"] == "gated_abmil" else 0)
                    + (0 if two_stage else bottleneck_dim),
                )
                loss = (ax_w * per_col).sum() + 0.5 * wd * (
                    (ax_w * l2).sum() + model.shared_l2_penalty() / shared_scale
                )
            else:
                # Decoupled sum: gradient of column m depends ONLY on column m!
                loss = (per_col + 0.5 * wd * l2).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            if record_val and (ep % eval_every == 0 or ep == epochs_target):
                p_full, ev_loss_act = eval_ev()
                full_loss = np.full(m_total, 1e9, dtype=np.float64)
                ev_loss_np = ev_loss_act.cpu().numpy()
                act_np = act_cols.cpu().numpy()
                if ev_sub["n_bags_valid"] > 0:
                    has_obs = known_ev.any(dim=0).cpu().numpy()
                    ev_loss_np = np.where(has_obs, ev_loss_np, 0.0)
                full_loss[act_np] = ev_loss_np
                checkpoints.append(ep)
                val_losses.append(full_loss)
                val_pred_list.append(p_full.cpu().numpy())

            if snap_epochs is not None and ep in snap_set:
                p_full, _ = eval_ev()
                for c_idx, target_ep in snap_epochs.items():
                    if target_ep == ep:
                        snap_pred[:, c_idx] = p_full[:, c_idx]
                        if model.raw_tau is not None:
                            pos = (act_cols == c_idx).nonzero(as_tuple=False)
                            if len(pos):
                                pos_i = int(pos[0].item())
                                snap_tau[c_idx] = float(
                                    F.softplus(model.raw_tau[pos_i]).clamp(0.01, 20.0).item()
                                )
                                if model.mixture:
                                    snap_mix[c_idx] = float(model.mixture_logit[pos_i].sigmoid().item())

        if snap_epochs is None:
            p_final, _ = eval_ev()
            extra = {}
            if model.raw_tau is not None:
                tau_v = F.softplus(model.raw_tau).clamp(0.01, 20.0).detach().cpu().numpy()
                extra["tau"] = {int(c): float(t) for c, t in zip(act_cols.cpu().numpy(), tau_v)}
                if model.mixture:
                    mix_v = model.mixture_logit.sigmoid().detach().cpu().numpy()
                    extra["mix"] = {int(c): float(m) for c, m in zip(act_cols.cpu().numpy(), mix_v)}
            return {
                "final_pred": p_final,
                "prior": prior,
                "checkpoints": checkpoints,
                "val_losses": val_losses,
                "val_preds": val_pred_list,
                "extra": extra,
            }
        return {
            "final_pred": snap_pred,
            "prior": prior,
            "extra": {"tau": snap_tau, "mix": snap_mix},
        }

    # Phase A: Inner-val hyperparameter & early-stopping selection.
    all_ckpts = []
    all_losses = []  # list of (wd_idx, ep, loss_vec [M])
    all_val_preds = []
    for wi, wd in enumerate(wd_grid):
        res = run_training(inner_train, inner_val, wd, max_epochs, record_val=True, cache_key="inner")
        if res["val_losses"] is None:
            # Degenerate empty-train split (e.g., single-stain rare edge).
            prior = res["prior"].cpu().numpy()
            val_p = np.broadcast_to(prior[None, :], (len(inner_val), m_total)).copy()
            held_p = np.broadcast_to(prior[None, :], (len(heldout), m_total)).copy()
            return held_p, val_p, {"wd": [], "epochs": [], "extra": {}}
        for ep, lvec, vp in zip(res["checkpoints"], res["val_losses"], res["val_preds"]):
            all_ckpts.append((wi, ep))
            all_losses.append(lvec)
            all_val_preds.append(vp)

    loss_mat = np.stack(all_losses, axis=0)  # [N_cand, M]
    val_pred_arr = np.stack(all_val_preds, axis=0)  # [N_cand, N_val, M]

    def _apply_bias_recal(val_p, held_p):
        if not recalibrate_bias:
            return val_p, held_p
        # Fit monotonic per-target logit bias shift strictly on inner_val to restore probability calibration.
        pv_t = torch.tensor(np.clip(val_p, 1e-6, 1.0 - 1e-6), device=device, dtype=torch.float32)
        ph_t = torch.tensor(np.clip(held_p, 1e-6, 1.0 - 1e-6), device=device, dtype=torch.float32)
        yv_t = torch.tensor(packed["y"][inner_val], device=device, dtype=torch.float32)
        kn_v = torch.isfinite(yv_t)
        lv = torch.logit(pv_t)
        lh = torch.logit(ph_t)
        b_cal = torch.zeros(m_total, device=device, requires_grad=True)
        opt = torch.optim.LBFGS([b_cal], max_iter=30, line_search_fn="strong_wolfe")
        yv_clean = yv_t.nan_to_num(0.0).clamp(0.0, 1.0)
        denom_v = kn_v.sum(0).clamp_min(1).to(torch.float32)

        def closure():
            opt.zero_grad()
            el = F.binary_cross_entropy_with_logits(lv + b_cal[None, :], yv_clean, reduction="none")
            el = torch.where(kn_v, el, torch.zeros_like(el))
            loss = (el.sum(0) / denom_v + 0.01 * b_cal.square()).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            val_cal = torch.sigmoid(lv + b_cal[None, :]).cpu().numpy()
            held_cal = torch.sigmoid(lh + b_cal[None, :]).cpu().numpy()
        return val_cal, held_cal

    if is_shared:
        # Pick single (wd, epoch) minimizing balanced 4-axis inner_val loss.
        ax_np = packed["axis_ids"]
        valid_cols = np.isfinite(packed["y"][inner_val]).any(axis=0) & (loss_mat.min(axis=0) < 1e8)
        scores = np.zeros(len(all_ckpts), dtype=np.float64)
        n_ax = 0
        for a in range(4):
            cols_a = valid_cols & (ax_np == a)
            if cols_a.any():
                scores += loss_mat[:, cols_a].mean(axis=1)
                n_ax += 1
        best_idx = int(np.argmin(scores / max(1, n_ax)))
        best_wi, best_ep = all_ckpts[best_idx]
        val_pred = val_pred_arr[best_idx]
        res_refit = run_training(outer_train, heldout, wd_grid[best_wi], best_ep, record_val=False, cache_key="outer")
        held_pred = res_refit["final_pred"].cpu().numpy()
        val_pred, held_pred = _apply_bias_recal(val_pred, held_pred)
        info = {
            "wd": float(wd_grid[best_wi]),
            "epoch": int(best_ep),
            "extra": res_refit["extra"],
        }
        return held_pred, val_pred, info

    # Decoupled per-target selection of (wd_m, epoch_m) on inner_val.
    if use_ordinal:
        # Tie (wd, epoch) across each multi-bin ordinal key's 4 cumulative columns.
        loss_tied = loss_mat.copy()
        for key_i in range(k):
            c0, c1 = k + key_i * 4, k + (key_i + 1) * 4
            if np.sum(np.isfinite(lo_all[inner_train, key_i]) & (lo_all[inner_train, key_i] >= 2)) >= 2:
                key_mean = loss_mat[:, c0:c1].mean(axis=1, keepdims=True)
                loss_tied[:, c0:c1] = key_mean
        best_cand = np.argmin(loss_tied, axis=0)
    else:
        best_cand = np.argmin(loss_mat, axis=0)

    val_pred = val_pred_arr[best_cand, np.arange(len(inner_val))[:, None], np.arange(m_total)[None, :]]
    chosen_wi = np.array([all_ckpts[c][0] for c in best_cand])
    chosen_ep = np.array([all_ckpts[c][1] for c in best_cand])

    # Phase B: Refit on outer_train (one vectorized run per unique chosen wd!).
    held_pred = np.zeros((len(heldout), m_total), dtype=np.float32)
    tau_merged, mix_merged = {}, {}
    for wi in np.unique(chosen_wi):
        cols = np.flatnonzero(chosen_wi == wi)
        snap = {int(c): int(chosen_ep[c]) for c in cols}
        max_ep = max(snap.values())
        res_refit = run_training(
            outer_train,
            heldout,
            wd_grid[wi],
            max_ep,
            record_val=False,
            snap_epochs=snap,
            col_subset=cols,
            cache_key="outer",
        )
        p_out = res_refit["final_pred"].cpu().numpy()
        held_pred[:, cols] = p_out[:, cols]
        tau_merged.update(res_refit["extra"].get("tau", {}))
        mix_merged.update(res_refit["extra"].get("mix", {}))

    val_pred, held_pred = _apply_bias_recal(val_pred, held_pred)
    info = {
        "wd": [float(wd_grid[i]) for i in chosen_wi],
        "epochs": [int(e) for e in chosen_ep],
        "extra": {"tau": tau_merged, "mix": mix_merged},
    }
    return held_pred, val_pred, info


def _apply_postproc_fold(val_pres, held_pres, val_cp, held_cp, y_val_pres, lo_val, hi_val, schema, config):
    """Train-only post-processing selection on inner_val (ontology tree & monotone ordinal)."""
    info = {}
    keys = schema["keys"]
    edges = schema["edges"]

    if config.get("postproc_tree", False):
        tree_val = tree_propagate(val_pres, keys, edges)
        tree_held = tree_propagate(held_pres, keys, edges)
        out_val = val_pres.copy()
        out_held = held_pres.copy()
        adopted = []
        for j in range(val_pres.shape[1]):
            if np.allclose(tree_val[:, j], val_pres[:, j]):
                continue
            mask = np.isfinite(y_val_pres[:, j])
            if mask.sum() < 4 or len(np.unique(y_val_pres[mask, j])) < 2:
                continue
            auc_raw = roc_auc_score(y_val_pres[mask, j], val_pres[mask, j])
            auc_tree = roc_auc_score(y_val_pres[mask, j], tree_val[mask, j])
            blend_val = 0.5 * (val_pres[:, j] + tree_val[:, j])
            auc_blend = roc_auc_score(y_val_pres[mask, j], blend_val[mask])
            if auc_tree > max(auc_raw, auc_blend) + 1e-4:
                out_val[:, j] = tree_val[:, j]
                out_held[:, j] = tree_held[:, j]
                adopted.append((keys[j], "tree"))
            elif auc_blend > auc_raw + 1e-4:
                out_val[:, j] = blend_val
                out_held[:, j] = 0.5 * (held_pres[:, j] + tree_held[:, j])
                adopted.append((keys[j], "blend"))
        val_pres, held_pres = out_val, out_held
        info["tree_adopted"] = adopted

    ord_post = config.get("postproc_ordinal")
    if ord_post == "pava":
        val_cp = pava_nonincreasing(val_cp)
        held_cp = pava_nonincreasing(held_cp)
    elif ord_post == "select":
        cands_val = {
            "min_accum": np.minimum.accumulate(val_cp, axis=2),
            "pava": pava_nonincreasing(val_cp),
            "max_accum": np.maximum.accumulate(val_cp[:, :, ::-1], axis=2)[:, :, ::-1],
        }
        cands_held = {
            "min_accum": np.minimum.accumulate(held_cp, axis=2),
            "pava": pava_nonincreasing(held_cp),
            "max_accum": np.maximum.accumulate(held_cp[:, :, ::-1], axis=2)[:, :, ::-1],
        }
        out_val_cp = cands_val["min_accum"].copy()
        out_held_cp = cands_held["min_accum"].copy()
        lo_t = torch.as_tensor(lo_val, dtype=torch.float32)
        hi_t = torch.as_tensor(hi_val, dtype=torch.float32)
        valid = torch.isfinite(lo_t) & torch.isfinite(hi_t) & ~((lo_t == 0) & (hi_t == 4))
        picked_counts = {"min_accum": 0, "pava": 0, "max_accum": 0}
        nll_by_mode = {}
        for name, arr in cands_val.items():
            cp_t = torch.as_tensor(np.clip(arr, 1e-7, 1.0 - 1e-7), dtype=torch.float32)
            cp_t = torch.cummin(cp_t, dim=-1).values
            elem = interval_censored_nll(cp_t, lo_t, hi_t, reduction="none")
            nll_by_mode[name] = (elem.sum(0) / valid.sum(0).clamp_min(1)).numpy()
        for j in range(val_cp.shape[1]):
            if int(valid[:, j].sum().item()) == 0:
                continue
            best_name = min(nll_by_mode, key=lambda m: float(nll_by_mode[m][j]))
            out_val_cp[:, j] = cands_val[best_name][:, j]
            out_held_cp[:, j] = cands_held[best_name][:, j]
            picked_counts[best_name] += 1
        val_cp, held_cp = out_val_cp, out_held_cp
        info["ordinal_post_counts"] = picked_counts
    else:
        val_cp = np.minimum.accumulate(val_cp, axis=2)
        held_cp = np.minimum.accumulate(held_cp, axis=2)

    return val_pres, held_pres, np.clip(val_cp, 0.0, 1.0), np.clip(held_cp, 0.0, 1.0), info


def _fuse_stain_predictions(
    stain_val_list,
    stain_held_list,
    avail_val,
    avail_held,
    y_val,
    train_prior,
    mode,
    device,
    shrink=0.05,
):
    """Apply StainLateFusion strictly fitted on inner_val and frozen for heldout."""
    p_val = torch.tensor(np.stack(stain_val_list, axis=1), device=device, dtype=torch.float32).clamp(0.0, 1.0)
    p_held = torch.tensor(np.stack(stain_held_list, axis=1), device=device, dtype=torch.float32).clamp(0.0, 1.0)
    av_v = torch.tensor(avail_val, device=device, dtype=torch.bool)
    av_h = torch.tensor(avail_held, device=device, dtype=torch.bool)
    prior_t = torch.tensor(train_prior, device=device, dtype=torch.float32)

    if mode == "per_target_shrunk":
        # Per-target 3-stain weights shrunk toward uniform [1/3, 1/3, 1/3] via L2 prior on logits.
        n_s, m = p_val.shape[1], p_val.shape[2]
        y_t = torch.tensor(y_val, device=device, dtype=torch.float32)
        kn_v = torch.isfinite(y_t) & av_v.any(dim=1, keepdim=True)
        y_clean = y_t.nan_to_num(0.0).clamp(0.0, 1.0)
        w_logits = torch.zeros((n_s, m), device=device, requires_grad=True)
        opt = torch.optim.LBFGS([w_logits], max_iter=50, line_search_fn="strong_wolfe")
        denom = kn_v.sum(dim=0).clamp_min(1).to(torch.float32)

        def fuse_mat(probs, avail, wl):
            w = wl.softmax(dim=0)[None, :, :] * avail[:, :, None].to(probs.dtype)
            any_v = avail.any(dim=1, keepdim=True)
            fused = (probs * w).sum(dim=1) / w.sum(dim=1).clamp_min(1e-10)
            return torch.where(any_v, fused, prior_t[None, :])

        def closure():
            opt.zero_grad()
            fv = fuse_mat(p_val, av_v, w_logits).clamp(1e-7, 1.0 - 1e-7)
            el = F.binary_cross_entropy(fv, y_clean, reduction="none")
            el = torch.where(kn_v, el, torch.zeros_like(el))
            loss = (el.sum(dim=0) / denom + 0.5 * float(shrink) * w_logits.square().sum(dim=0)).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            fused_val = fuse_mat(p_val, av_v, w_logits).cpu().numpy()
            fused_held = fuse_mat(p_held, av_h, w_logits).cpu().numpy()
            w_all = w_logits.softmax(dim=0).detach().cpu().numpy()  # [3, M]
        return fused_held, fused_val, {"mean": w_all.mean(axis=1).tolist(), "per_target": w_all.T.tolist()}

    fusion = StainLateFusion(mode=mode, prior=prior_t).to(device)
    if mode == "learned":
        y_t = torch.tensor(y_val, device=device, dtype=torch.float32)
        fusion.fit_validation(p_val, y_t, available=av_v)
    with torch.no_grad():
        fused_val = fusion(p_val, available=av_v).cpu().numpy()
        fused_held = fusion(p_held, available=av_h).cpu().numpy()
        weights = (
            fusion.weight_logits.softmax(0).cpu().tolist()
            if mode == "learned"
            else ([1 / 3, 1 / 3, 1 / 3] if mode == "mean" else None)
        )
    return fused_held, fused_val, weights


def train(config, inputs, output):
    inputs, output = Path(inputs), Path(output)
    folds_doc = json.loads((inputs / "dev_cv_5fold.json").read_text())
    rows = folds_doc["rows"] if isinstance(folds_doc, dict) else folds_doc
    if any(r["split"] == "test" for r in rows):
        raise ValueError("Test biopsy in dev training inputs")
    biopsies = [str(r["biopsy"]) for r in rows]
    if len(set(biopsies)) != len(biopsies):
        raise ValueError("Duplicate dev biopsy")
    fold = np.array([r["fold"] for r in rows])
    for key in ("group", "repeat_pair"):
        membership = {}
        for row in rows:
            value = row.get(key)
            if value is not None and str(value).lower() not in ("", "nan", "none"):
                if str(value) in membership and membership[str(value)] != row["fold"]:
                    raise ValueError(f"{key} leaks across folds")
                membership[str(value)] = row["fold"]
    if len(np.unique(fold)) != 5:
        raise ValueError("Exactly five locked outer folds required")

    seed = int(config.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(config.get("device", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU configuration requires CUDA; no silent CPU fallback")

    targets = np.load(inputs / "targets.npz", allow_pickle=False)
    presence, lo, hi, anchors = (targets[k] for k in ("presence", "lo", "hi", "anchors"))
    if (
        presence.shape != lo.shape
        or hi.shape != lo.shape
        or len(presence) != len(rows)
        or anchors.shape != (len(rows), 6)
    ):
        raise ValueError("Target/cohort shape mismatch")
    n, k = presence.shape
    schema_path = inputs / "schema.json"
    schema = json.loads(schema_path.read_text()) if schema_path.exists() else None

    mode = config.get("mode", "bag")
    stain_mode = config.get("stain_mode", "joint")
    selected_stains = [canonical_stain(s) for s in config.get("stains", STAINS)]

    pres_oof = np.full(presence.shape, np.nan, np.float32)
    threshold_oof = np.full(presence.shape, np.nan, np.float32)
    cp_oof = np.full((n, k, 4), np.nan, np.float32)
    anchor_oof = np.full(anchors.shape, np.nan, np.float32)
    selections = []

    if mode == "bag":
        cumulative = cumulative_targets(lo, hi)
        anchor_mode = config.get("anchor_mode", "ridge")
        use_ord_bag = config.get("loss_mode", "bce") == "ordinal_nll"
        if anchor_mode == "ordinal_logistic":
            ord_a = []
            for a_idx in (1, 2, 3):
                v = anchors[:, a_idx]
                for thr in (1, 2, 3):
                    ord_a.append(np.where(np.isfinite(v), (v >= thr).astype(np.float32), np.nan)[:, None])
            extra_bin = np.concatenate([anchors[:, 4:5], *ord_a], axis=1)
        else:
            extra_bin = anchors[:, 4:5]

        if use_ord_bag:
            binary = np.concatenate([presence, extra_bin], axis=1)
        else:
            binary = np.concatenate([presence, cumulative.reshape(n, -1), extra_bin], axis=1)
        y = torch.as_tensor(binary, device=device, dtype=torch.float32)
        anchor_y = torch.as_tensor(anchors, device=device, dtype=torch.float32)

        if stain_mode == "late_fusion" and len(selected_stains) > 1:
            stain_x = {}
            stain_avail = np.zeros((n, len(selected_stains)), dtype=bool)
            exists_col = -2 if config.get("morphology", False) else -1
            for si, st in enumerate(selected_stains):
                sx = pooled_features(
                    {**config, "stain_mode": "joint"}, inputs, biopsies, device, stains_override=[st]
                )
                stain_x[st] = sx
                stain_avail[:, si] = (sx[:, exists_col].cpu().numpy() > 0.5)
        else:
            x = pooled_features(config, inputs, biopsies, device)

        for f in np.unique(fold):
            outer_train, heldout = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            inner_train, inner_val = make_inner_val_split(outer_train, inputs)
            inner_train, inner_val = np.asarray(inner_train), np.asarray(inner_val)
            if not set(inner_train).isdisjoint(inner_val) or set(inner_train) | set(inner_val) != set(
                outer_train
            ):
                raise ValueError("Inner split must partition outer train only")
            inner_groups = {rows[int(i)]["group"] for i in inner_train}
            if not inner_groups.isdisjoint({rows[int(i)]["group"] for i in inner_val}):
                raise ValueError("Patient group leaks across inner split")

            fold_extra = {}
            if stain_mode == "late_fusion" and len(selected_stains) > 1:
                # Fit each stain separately on its available train biopsies, fuse strictly on inner_val.
                b_val_list, b_held_list = [], []
                a_val_list, a_held_list = [], []
                cp_val_list, cp_held_list = [], []
                cs_by_stain, alphas_by_stain = {}, {}
                for si, st in enumerate(selected_stains):
                    sx = stain_x[st]
                    avail_s = stain_avail[:, si]
                    it_s = inner_train[avail_s[inner_train]]
                    ot_s = outer_train[avail_s[outer_train]]
                    if len(it_s) < 5 or len(ot_s) < 5:
                        # Fallback to train prior if stain missing in train.
                        fin = np.isfinite(binary[inner_train])
                        pr = (np.nansum(binary[inner_train], 0) + 1.0) / (fin.sum(0) + 2.0)
                        b_val_list.append(np.broadcast_to(pr[None, :], (len(inner_val), binary.shape[1])))
                        b_held_list.append(np.broadcast_to(pr[None, :], (len(heldout), binary.shape[1])))
                        a_pr = np.nanmean(anchors[inner_train], axis=0)
                        a_val_list.append(np.broadcast_to(a_pr[None, :], (len(inner_val), 6)))
                        a_held_list.append(np.broadcast_to(a_pr[None, :], (len(heldout), 6)))
                        continue
                    p_h, _, cs_s, p_v = select_logistic(
                        sx, y, it_s, inner_val, ot_s, heldout, config, return_val=True
                    )
                    b_val_list.append(p_v)
                    b_held_list.append(p_h.cpu().numpy())
                    cs_by_stain[st] = cs_s
                    a_h, al_s, a_v = select_ridge(
                        sx, anchor_y, it_s, inner_val, ot_s, heldout, config, return_val=True
                    )
                    a_val_list.append(a_v.cpu().numpy())
                    a_held_list.append(a_h.cpu().numpy())
                    alphas_by_stain[st] = al_s
                    if use_ord_bag:
                        cph, cpv, _ = select_ordinal_bag(sx, lo, hi, it_s, inner_val, ot_s, heldout, config)
                        cp_val_list.append(cpv.reshape(len(inner_val), -1))
                        cp_held_list.append(cph.reshape(len(heldout), -1))

                lf_mode = config.get("late_fusion_mode", "learned")
                fin_tr = np.isfinite(binary[outer_train])
                prior_b = (np.nansum(binary[outer_train], 0) + 1.0) / (fin_tr.sum(0) + 2.0)
                p_held_np, p_val_np, w_bin = _fuse_stain_predictions(
                    b_val_list,
                    b_held_list,
                    stain_avail[inner_val],
                    stain_avail[heldout],
                    binary[inner_val],
                    prior_b,
                    lf_mode,
                    device,
                )
                # Fuse anchors in [0, 1] scaled space using same fusion mode (or learned weights).
                scale_a = np.array([1.0, 3.0, 3.0, 3.0, 1.0, 1.0], dtype=np.float32)
                a_val_s = [np.clip(a / scale_a, 0.0, 1.0) for a in a_val_list]
                a_held_s = [np.clip(a / scale_a, 0.0, 1.0) for a in a_held_list]
                prior_a = np.clip(np.nanmean(anchors[outer_train] / scale_a, axis=0), 0.0, 1.0)
                a_held_s_f, a_val_s_f, w_anc = _fuse_stain_predictions(
                    a_val_s,
                    a_held_s,
                    stain_avail[inner_val],
                    stain_avail[heldout],
                    np.clip(anchors[inner_val] / scale_a, 0.0, 1.0),
                    prior_a,
                    lf_mode,
                    device,
                )
                a_held_np = a_held_s_f * scale_a
                if use_ord_bag:
                    prior_cp = (
                        np.nansum(cumulative[outer_train].reshape(len(outer_train), -1), 0) + 1.0
                    ) / (np.isfinite(cumulative[outer_train].reshape(len(outer_train), -1)).sum(0) + 2.0)
                    cp_h_f, cp_v_f, _ = _fuse_stain_predictions(
                        cp_val_list,
                        cp_held_list,
                        stain_avail[inner_val],
                        stain_avail[heldout],
                        cumulative[inner_val].reshape(len(inner_val), -1),
                        prior_cp,
                        lf_mode,
                        device,
                    )
                    held_cp = cp_h_f.reshape(len(heldout), k, 4)
                    val_cp = cp_v_f.reshape(len(inner_val), k, 4)
                else:
                    held_cp = p_held_np[:, k : 5 * k].reshape(len(heldout), k, 4)
                    val_cp = p_val_np[:, k : 5 * k].reshape(len(inner_val), k, 4)
                val_pres, held_pres = p_val_np[:, :k], p_held_np[:, :k]
                a_held_np[:, 4] = p_held_np[:, k if use_ord_bag else 5 * k]
                if anchor_mode == "ordinal_logistic":
                    base_col = (k if use_ord_bag else 5 * k) + 1
                    a_held_np[:, 1] = p_held_np[:, base_col : base_col + 3].sum(1)
                    a_held_np[:, 2] = p_held_np[:, base_col + 3 : base_col + 6].sum(1)
                    a_held_np[:, 3] = p_held_np[:, base_col + 6 : base_col + 9].sum(1)
                cs, alphas = cs_by_stain, alphas_by_stain
                fold_extra["stain_weights_bin"] = w_bin
                fold_extra["stain_weights_anchor"] = w_anc
            else:
                p_h, thresholds, cs, p_v = select_logistic(
                    x, y, inner_train, inner_val, outer_train, heldout, config, return_val=True
                )
                p_held_np = p_h.cpu().numpy()
                p_val_np = p_v
                a_h, alphas = select_ridge(x, anchor_y, inner_train, inner_val, outer_train, heldout, config)
                a_held_np = a_h.cpu().numpy()
                if use_ord_bag:
                    held_cp, val_cp, ord_wds = select_ordinal_bag(
                        x, lo, hi, inner_train, inner_val, outer_train, heldout, config
                    )
                    fold_extra["ordinal_wd"] = ord_wds
                else:
                    held_cp = p_held_np[:, k : 5 * k].reshape(len(heldout), k, 4)
                    val_cp = p_val_np[:, k : 5 * k].reshape(len(inner_val), k, 4)
                val_pres, held_pres = p_val_np[:, :k], p_held_np[:, :k]
                base_a = k if use_ord_bag else 5 * k
                a_held_np[:, 4] = p_held_np[:, base_a]
                if anchor_mode == "ordinal_logistic":
                    a_held_np[:, 1] = p_held_np[:, base_a + 1 : base_a + 4].sum(1)
                    a_held_np[:, 2] = p_held_np[:, base_a + 4 : base_a + 7].sum(1)
                    a_held_np[:, 3] = p_held_np[:, base_a + 7 : base_a + 10].sum(1)

            if schema is not None and (config.get("postproc_tree") or config.get("postproc_ordinal")):
                val_pres, held_pres, val_cp, held_cp, pp_info = _apply_postproc_fold(
                    val_pres,
                    held_pres,
                    val_cp,
                    held_cp,
                    presence[inner_val],
                    lo[inner_val],
                    hi[inner_val],
                    schema,
                    config,
                )
                fold_extra["postproc"] = pp_info
            else:
                held_cp = np.minimum.accumulate(held_cp, axis=2)

            thresholds_k = calibrate_thresholds(presence[inner_val], val_pres)
            pres_oof[heldout] = held_pres
            threshold_oof[heldout] = thresholds_k
            cp_oof[heldout] = held_cp
            anchor_oof[heldout] = a_held_np
            selections.append(
                {
                    "fold": int(f),
                    "C": cs,
                    "ridge_alpha": alphas,
                    "outer_train_indices": outer_train.tolist(),
                    "heldout_indices": heldout.tolist(),
                    "inner_train_indices": inner_train.tolist(),
                    "inner_val_indices": inner_val.tolist(),
                    "inner_train_n": len(inner_train),
                    "inner_val_n": len(inner_val),
                    **fold_extra,
                }
            )
            print(f"fold={f} heldout={len(heldout)} complete", flush=True)

    elif mode == "mil":
        if schema is None:
            raise ValueError("MIL mode requires schema.json in inputs")
        anchor_mode = config.get("anchor_mode", "cumulative")
        packed = pack_mil_targets(presence, lo, hi, anchors, schema, anchor_mode=anchor_mode)

        if stain_mode == "late_fusion" and len(selected_stains) > 1:
            stain_ds = {
                st: load_crop_dataset(config, inputs, biopsies, device, stains_override=[st])
                for st in selected_stains
            }
            stain_avail = np.stack(
                [stain_ds[st]["counts"].cpu().numpy() > 0 for st in selected_stains], axis=1
            )
        else:
            ds = load_crop_dataset(config, inputs, biopsies, device)

        for f in np.unique(fold):
            outer_train, heldout = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            inner_train, inner_val = make_inner_val_split(outer_train, inputs)
            inner_train, inner_val = np.asarray(inner_train), np.asarray(inner_val)
            if not set(inner_train).isdisjoint(inner_val) or set(inner_train) | set(inner_val) != set(
                outer_train
            ):
                raise ValueError("Inner split must partition outer train only")
            inner_groups = {rows[int(i)]["group"] for i in inner_train}
            if not inner_groups.isdisjoint({rows[int(i)]["group"] for i in inner_val}):
                raise ValueError("Patient group leaks across inner split")

            fold_extra = {}
            if stain_mode == "late_fusion" and len(selected_stains) > 1:
                v_list, h_list = [], []
                per_stain_info = {}
                for si, st in enumerate(selected_stains):
                    h_s, v_s, info_s = fit_predict_mil_split(
                        stain_ds[st],
                        packed,
                        lo,
                        hi,
                        inner_train,
                        inner_val,
                        outer_train,
                        heldout,
                        config,
                        device,
                        seed=seed + int(f) * 10 + si,
                    )
                    v_list.append(v_s)
                    h_list.append(h_s)
                    per_stain_info[st] = info_s
                lf_mode = config.get("late_fusion_mode", "learned")
                lf_shrink = float(config.get("late_fusion_shrink", 0.05))
                y_tr_all = packed["y"][outer_train]
                fin_tr = np.isfinite(y_tr_all)
                prior_all = (np.nansum(y_tr_all, 0) + 1.0) / (fin_tr.sum(0) + 2.0)
                held_raw, val_raw, w_stain = _fuse_stain_predictions(
                    v_list,
                    h_list,
                    stain_avail[inner_val],
                    stain_avail[heldout],
                    packed["y"][inner_val],
                    prior_all,
                    lf_mode,
                    device,
                    shrink=lf_shrink,
                )
                fold_extra["stain_weights"] = w_stain
                fold_extra["per_stain"] = per_stain_info
            else:
                held_raw, val_raw, mil_info = fit_predict_mil_split(
                    ds,
                    packed,
                    lo,
                    hi,
                    inner_train,
                    inner_val,
                    outer_train,
                    heldout,
                    config,
                    device,
                    seed=seed + int(f),
                )
                fold_extra["mil"] = mil_info

            ord_post = config.get("postproc_ordinal", "min_accum")
            val_pres, val_cp, _ = unpack_mil_predictions(
                val_raw, k, anchor_mode=anchor_mode, ordinal_post="none"
            )
            held_pres, held_cp, held_anchors = unpack_mil_predictions(
                held_raw, k, anchor_mode=anchor_mode, ordinal_post="none"
            )
            val_pres, held_pres, val_cp, held_cp, pp_info = _apply_postproc_fold(
                val_pres,
                held_pres,
                val_cp,
                held_cp,
                presence[inner_val],
                lo[inner_val],
                hi[inner_val],
                schema,
                {**config, "postproc_ordinal": ord_post},
            )
            if pp_info:
                fold_extra["postproc"] = pp_info
            thresholds_k = calibrate_thresholds(presence[inner_val], val_pres)
            pres_oof[heldout] = held_pres
            threshold_oof[heldout] = thresholds_k
            cp_oof[heldout] = held_cp
            anchor_oof[heldout] = held_anchors
            selections.append(
                {
                    "fold": int(f),
                    "outer_train_indices": outer_train.tolist(),
                    "heldout_indices": heldout.tolist(),
                    "inner_train_indices": inner_train.tolist(),
                    "inner_val_indices": inner_val.tolist(),
                    "inner_train_n": len(inner_train),
                    "inner_val_n": len(inner_val),
                    **fold_extra,
                }
            )
            print(f"fold={f} heldout={len(heldout)} complete", flush=True)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    pres_oof = np.clip(pres_oof, 0.0, 1.0)
    cp_oof = np.clip(cp_oof, 0.0, 1.0)
    anchor_oof[:, [0, 4, 5]] = np.clip(anchor_oof[:, [0, 4, 5]], 0.0, 1.0)
    anchor_oof[:, [1, 2, 3]] = np.clip(anchor_oof[:, [1, 2, 3]], 0.0, 3.0)
    if not all(np.isfinite(a).all() for a in (pres_oof, threshold_oof, cp_oof, anchor_oof)):
        raise ValueError("Nonfinite OOF output")
    if np.any(np.diff(cp_oof, axis=2) > 1e-6):
        cp_oof = np.minimum.accumulate(cp_oof, axis=2)

    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "oof_preds.npz",
        presence=pres_oof,
        thresholds=threshold_oof,
        cumulative=cp_oof,
        anchors=anchor_oof,
    )
    (output / "oof_meta.json").write_text(
        json.dumps({"biopsy": biopsies, "fold": fold.tolist()}, indent=2) + "\n"
    )
    (output / "fit_details.json").write_text(
        json.dumps(
            {"config": config, "selection": selections, "torch": torch.__version__, "device": str(device)},
            indent=2,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    train(json.loads(args.config.read_text()), args.inputs, args.output)


if __name__ == "__main__":
    main()
