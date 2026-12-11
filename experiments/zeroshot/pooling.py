"""Fold-local zero-shot scoring, biopsy pooling, and threshold calibration."""

from __future__ import annotations

from dataclasses import dataclass
from graphlib import TopologicalSorter

import numpy as np
from scipy.special import expit, logsumexp

from experiments.probes.evaluate import tree_probabilities

from .settings import STAINS

IMAGE_CENTER = ("none", "global", "per_stain")
SCORES = ("cos_pos", "margin", "softmax2", "sibling_softmax")
POOLS = ("mean", "max", "topj", "topp", "lse", "noisyor", "clinical_routed")
ONLY_STAINS = {"only_HE": 0, "only_PAS": 1, "only_Jones": 2}
FUSIONS = ("joint", "late_mean", "late_zscore_mean", "late_max", *ONLY_STAINS)
TREE_MODES = ("raw", "upward_max", "coarse_to_fine")
ANCHOR_TARGETS = (
    ("Global glomerulosclerosis", 1, "extent"),
    ("Glomerulitis (endocapillary hypercellularity)", 3, "extent"),
    ("GBM duplication (double contours)", 3, "extent"),
    ("GBM duplication (double contours)", 3, "extent"),
    ("Segmental glomerulosclerosis", 1, "presence"),
    ("Segmental glomerulosclerosis", 1, "extent"),
)


def _normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _fit(values):
    if not len(values):
        return np.zeros(values.shape[1]), np.ones(values.shape[1])
    std = values.std(axis=0, dtype=np.float64)
    return values.mean(axis=0, dtype=np.float64), np.where(std > 1e-8, std, 1.0)


def fit_image_center(images, fit_indices, stain_id, mode, text_center=False):
    """Return image means aligned to stain. Only fit_indices are read."""
    if (mode == "none" and not text_center) or not len(fit_indices):
        return np.zeros((len(STAINS), images.shape[1]), dtype=np.float32)

    def mean(indices):
        total = np.zeros(images.shape[1], dtype=np.float64)
        for start in range(0, len(indices), 8192):
            total += images[indices[start:start + 8192]].sum(axis=0, dtype=np.float64)
        return (total / len(indices)).astype(np.float32)

    global_mean = mean(fit_indices)
    means = np.tile(global_mean, (len(STAINS), 1))
    if mode == "per_stain":
        for stain in range(len(STAINS)):
            indices = fit_indices[stain_id[fit_indices] == stain]
            if len(indices):
                means[stain] = mean(indices)
    return means


@dataclass
class TextClasses:
    positive: np.ndarray
    negative: np.ndarray
    siblings: np.ndarray
    sibling_columns: list[tuple[int, slice]]


def _blend_child_text(positive, keys, edges, renorm):
    index = {key: i for i, key in enumerate(keys)}
    children = {i: [] for i in index.values()}
    for edge in edges:
        parent, child = (edge["parent"], edge["child"]) if isinstance(edge, dict) else edge
        if parent in index and child in index:
            children[index[parent]].append(index[child])

    result = positive.copy()
    for parent in TopologicalSorter(children).static_order():
        if children[parent]:
            child_mean = result[children[parent]].mean(axis=0)
            if renorm:
                child_mean = _normalize(child_mean)
            blended = 0.5 * result[parent] + 0.5 * child_mean
            result[parent] = _normalize(blended) if renorm else blended
    return result


def text_classes(targets, embeddings, text_index, center, renorm, *, keys=None, edges=None,
                 expand_children=False):
    vectors = _normalize(embeddings - center) if center is not None else embeddings

    def class_mean(texts):
        mean = vectors[[text_index[text] for text in texts]].mean(axis=0)
        return _normalize(mean) if renorm else mean

    positive, negative, siblings, columns = [], [], [], []
    for j, item in enumerate(targets):
        if item.get("positive_groups"):
            group_vecs = [class_mean(group) for group in item["positive_groups"] if group]
            mean = np.mean(group_vecs, axis=0)
            positive.append(_normalize(mean) if renorm else mean)
        else:
            positive.append(class_mean(item["positive"]))
        negative.append(class_mean(item["negative"]))
        if item["siblings"]:
            first = len(siblings)
            siblings.extend(class_mean(texts) for texts in item["siblings"])
            columns.append((j, slice(first, len(siblings))))
    positive = np.stack(positive)
    if expand_children and keys is not None and edges is not None:
        positive = _blend_child_text(positive, keys, edges, renorm)
    return TextClasses(positive, np.stack(negative),
                       np.asarray(siblings, dtype=np.float32), columns)


def _crop_logits(x, text, mode, temperature):
    pos = (x @ text.positive.T).clip(-1, 1)
    if mode == "cos_pos":
        return pos
    neg = (x @ text.negative.T).clip(-1, 1)
    delta = pos - neg
    if mode == "margin":
        return delta
    logits = delta * temperature
    if mode == "sibling_softmax" and text.sibling_columns:
        rivals = (x @ text.siblings.T).clip(-1, 1) * temperature
        for j, columns in text.sibling_columns:
            logits[:, j] = pos[:, j] * temperature - logsumexp(rivals[:, columns], axis=1)
    return logits


def crop_logits(images, bi, st, plan, prompt_embeddings, texts, means, cfg, temperature, groups, by_stain,
                *, keys=None, edges=None, expand_children=False):
    text_index = {text: i for i, text in enumerate(texts)}
    logits = np.empty((len(images), len(plan["keys"])), dtype=np.float32)
    center_image = cfg.get("image_center", "none") != "none"
    self_means = None
    if cfg.get("biopsy_center", False):
        # Center the residuals using only the crops of this biopsy.
        self_means = np.zeros((len(groups), images.shape[1]), dtype=np.float32)
        for i, ix in enumerate(groups):
            if len(ix):
                self_means[i] = images[ix].mean(axis=0, dtype=np.float32)
                if center_image:
                    self_means[i] -= means[st[ix]].mean(axis=0)
    for stain, indices in enumerate(by_stain):
        if not len(indices):
            continue
        targets = plan["stains"].get("all") or plan["stains"][STAINS[stain]]
        text = text_classes(targets, prompt_embeddings, text_index,
                            means[stain] if cfg.get("text_center", False) else None,
                            cfg.get("renorm_class_mean", True), keys=keys, edges=edges,
                            expand_children=expand_children)
        for start in range(0, len(indices), 8192):
            ix = indices[start:start + 8192]
            block = images[ix].astype(np.float32)
            if center_image:
                block -= means[stain]
            if self_means is not None:
                block -= self_means[bi[ix]]
            logits[ix] = _crop_logits(_normalize(block), text, cfg.get("score_mode", "softmax2"), temperature)
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite crop scores")
    return logits


def crop_probabilities(logits, by_stain, train_crops, cfg):
    is_logit = cfg.get("pool_space", "prob") == "logit"
    if cfg.get("stain_zscore", False):
        scores = np.empty_like(logits, dtype=np.float32 if is_logit else logits.dtype)
        stats = []
        for indices in by_stain:
            mean, std = _fit(logits[indices[train_crops[indices]]])
            stats.append((mean, std))
            for start in range(0, len(indices), 8192):
                ix = indices[start:start + 8192]
                z = (logits[ix] - mean) / std
                scores[ix] = z if is_logit else expit(z)
        return scores, stats
    if is_logit:
        return logits, []
    if cfg.get("score_mode", "softmax2") == "cos_pos":
        return (logits + 1) / 2, []
    return expit(logits), []


def _pool(values, mode, cfg, weights=None):
    n = len(values)
    if mode == "mean":
        return np.average(values, axis=0, weights=weights) if weights is not None else values.mean(axis=0)
    if mode == "max":
        return values.max(axis=0)
    if mode in {"topj", "topp"}:
        j = min(n, cfg.get("topj", 5)) if mode == "topj" else int(np.ceil(n * cfg.get("topp", 0.1)))
        return np.partition(values, n - j, axis=0)[-j:].mean(axis=0)
    if mode == "lse":
        tau = cfg.get("tau", 10.0)
        if weights is not None:
            pos = weights > 0
            w = weights[pos].astype(np.float64)
            v = values[pos].astype(np.float64)
            pooled = (logsumexp(tau * v, axis=0, b=w[:, None]) - np.log(w.sum())) / tau
            return pooled.astype(values.dtype, copy=False)
        return (logsumexp(tau * values, axis=0) - np.log(n)) / tau
    if mode == "noisyor":
        with np.errstate(divide="ignore"):
            log_neg = np.log1p(-values).sum(axis=0) / cfg.get("n_ref", n)
        return -np.expm1(log_neg)
    raise ValueError(f"Unknown pooling mode: {mode}")


def _pool_biopsy(probs, det_score, groups, schema, cfg):
    k = probs.shape[1]
    presence = np.full((len(groups), k), np.nan, dtype=np.float32)
    extent = presence.copy()
    fraction = presence.copy()
    focal = np.asarray(schema["regimes"]) == "focal_entity"
    mode = cfg.get("pool_mode", "mean")
    extent_mode = cfg.get("extent_pool", "mean")
    cutoff = 0.0 if cfg.get("pool_space", "prob") == "logit" else 0.5
    for i, indices in enumerate(groups):
        if not len(indices):
            continue
        values = probs[indices]
        weights = np.maximum(det_score[indices], 0) if cfg.get("det_weight", False) else None
        if weights is not None and not weights.any():
            weights = None
        if extent_mode == "mean":
            extent[i] = np.average(values, axis=0, weights=weights)
        else:
            extent[i] = _pool(values, extent_mode, cfg, weights=weights)
        if cfg.get("banff_rule_attrs", False):
            fraction[i] = np.average(values >= cutoff, axis=0, weights=weights)
        if mode == "clinical_routed":
            presence[i] = extent[i] if extent_mode == "mean" else np.average(values, axis=0, weights=weights)
            if focal.any():
                presence[i, focal] = _pool(values[:, focal], cfg.get("focal_pool", "topj"), cfg)
        else:
            presence[i] = extent[i] if mode == extent_mode else _pool(values, mode, cfg)
    return presence, extent, fraction


def pool_biopsies(probs, det_score, groups, stain_groups, train, schema, cfg):
    fusion = cfg.get("stain_fusion", "joint")
    is_logit = cfg.get("pool_space", "prob") == "logit"
    neutral = 0.0 if is_logit else 0.5
    stats = []
    if fusion == "joint":
        pooled = _pool_biopsy(probs, det_score, groups, schema, cfg)
    elif fusion in ONLY_STAINS:
        pooled = _pool_biopsy(probs, det_score, stain_groups[ONLY_STAINS[fusion]], schema, cfg)
        pooled = tuple(np.where(np.isfinite(x), x, fallback) for x, fallback in zip(pooled, (neutral, neutral, 0.5)))
    else:
        by_stain = [_pool_biopsy(probs, det_score, group, schema, cfg) for group in stain_groups]
        results = []
        for kind, stack in enumerate(zip(*by_stain)):
            values = np.stack(stack)
            present = np.isfinite(values)
            if fusion == "late_max":
                if is_logit and kind in (0, 1):
                    maximum = np.max(np.where(present, values, -np.inf), axis=0)
                    results.append(np.where(present.any(axis=0), maximum, neutral))
                else:
                    results.append(np.max(np.where(present, values, 0.0), axis=0))
                continue
            standardize = fusion == "late_zscore_mean" and kind == 0
            if standardize:
                for i, stain in enumerate(values):
                    mean, std = _fit(stain[train & np.isfinite(stain[:, 0])])
                    stats.append((mean, std))
                    values[i] = (stain - mean) / std
            total = np.where(present, values, 0).sum(axis=0)
            count = present.sum(axis=0)
            fallback = neutral if kind in (0, 1) else 0.5
            average = np.divide(total, count, out=np.full_like(total, fallback), where=count > 0)
            results.append(expit(average) if standardize else average)
        pooled = tuple(results)
    if is_logit:
        presence, extent, fraction = pooled
        if fusion != "late_zscore_mean":
            presence = expit(presence)
        pooled = presence, expit(extent), fraction
    return pooled, stats


def calibrate_thresholds(probabilities, labels):
    """Maximize train-only F1 per target. Break ties toward 0.5, then upward."""
    thresholds = np.full(probabilities.shape[1], 0.5)
    for j, (p, y) in enumerate(zip(probabilities.T, labels.T)):
        known = np.isfinite(y)
        p, y = p[known], y[known]
        positives = y == 1
        if not positives.any():
            continue
        if positives.all():
            thresholds[j] = p.min()
            continue
        order = np.argsort(-p, kind="stable")
        p, y = p[order], y[order]
        # Evaluate distinct call sets, with the fixed zero-shot cutoff as a tie candidate.
        cuts = np.unique(np.r_[p, 0.5, 1.0])
        calls = np.searchsorted(-p, -cuts, side="right")
        hits = np.r_[0, np.cumsum(y)][calls]
        f1 = 2 * hits / (calls + y.sum())
        best = np.lexsort((-cuts, abs(cuts - 0.5), -f1))[0]
        thresholds[j] = cuts[best]
    return thresholds


def calibrate_fold_thresholds(fold_train_presence, folds, labels):
    thresholds = np.empty(labels.shape)
    for fold in range(5):
        held = folds == fold
        thresholds[held] = calibrate_thresholds(fold_train_presence[fold, ~held], labels[~held])
    return thresholds


def _hierarchy(p, schema, mode):
    keys, edges = schema["keys"], schema["edges"]
    if mode == "raw":
        return p
    if mode == "upward_max":
        return tree_probabilities(p, keys, edges)
    lookup = {key: i for i, key in enumerate(keys)}
    parents = {key: [] for key in keys}
    for edge in edges:
        parent, child = (edge["parent"], edge["child"]) if isinstance(edge, dict) else edge
        if parent in lookup:
            parents[child].append(parent)
    result = p.copy()
    active, done = set(), set()

    def gate(key):
        if key in active:
            raise ValueError("Ontology contains a cycle")
        if key not in done:
            active.add(key)
            for parent in parents[key]:
                gate(parent)
            if parents[key]:
                result[:, lookup[key]] *= result[:, [lookup[parent] for parent in parents[key]]].min(axis=1)
            active.remove(key)
            done.add(key)

    for key in keys:
        gate(key)
    return result


def _groups(bi, n):
    indices = np.argsort(bi, kind="stable")
    boundaries = np.searchsorted(bi[indices], np.arange(1, n))
    return np.split(indices, boundaries)


def _summary_arrays(p, extent, fraction, train, schema, cfg):
    keys = {key: j for j, key in enumerate(schema["keys"])}
    if cfg.get("banff_rule_attrs", False):
        for prefix, parent in (("Banff g score|g1", ANCHOR_TARGETS[1][0]),
                               ("Banff mm score|mm1", "Mesangial matrix expansion")):
            key = f"{parent}|{prefix}"
            target = keys.get(key, keys.get(prefix))
            if target is not None and parent in keys:
                f = fraction[:, keys[parent]]
                rule = cfg["banff_rule_attrs"]
                p[:, target] = np.maximum(0, 1 - abs(f - 0.125) / 0.125) if rule == "soft" else (
                    (f > 0) & (f <= 0.25)
                )
    raw = p.clip(0, 1)
    p = _hierarchy(raw, schema, cfg.get("tree_mode", "raw"))
    cumulative_mode = cfg.get("cumulative_mode", "linear")
    if cumulative_mode == "train_quantile":
        bounds = np.quantile(extent[train], np.arange(5) / 4, axis=0).T
        low, high = bounds[:, :-1], bounds[:, 1:]
        gap = high - low
        cumulative = np.divide(extent[..., None] - low, gap, out=np.zeros((*extent.shape, 4)),
                               where=gap > 0)
        cumulative = np.where(gap > 0, cumulative, extent[..., None] > low)
    elif cumulative_mode == "power":
        cumulative = extent[..., None] ** np.arange(1, 5)
    else:
        cumulative = extent[..., None] * 4 - np.arange(4)
    cumulative = np.minimum.accumulate(cumulative.clip(0, 1), axis=-1)
    sources = {"presence": raw, "extent": extent}
    anchors = np.stack([
        scale * sources[kind][:, keys[key]] if key in keys else np.full(len(p), 0.5 * scale)
        for key, scale, kind in ANCHOR_TARGETS
    ], axis=1)
    return p, cumulative, anchors


def validate_recipe(cfg):
    for name, choices in (("image_center", IMAGE_CENTER), ("score_mode", SCORES),
                          ("pool_mode", POOLS), ("stain_fusion", FUSIONS), ("tree_mode", TREE_MODES),
                          ("focal_pool", POOLS[:-1]), ("extent_pool", POOLS[:-1]),
                          ("pool_space", ("prob", "logit")),
                          ("cumulative_mode", ("linear", "train_quantile", "power"))):
        if name in cfg and cfg[name] not in choices:
            raise ValueError(f"Invalid {name}: {cfg[name]}")
    if cfg.get("pool_space") == "logit":
        if cfg.get("score_mode") == "cos_pos":
            raise ValueError("pool_space logit is incompatible with cos_pos")
        mode = cfg.get("pool_mode")
        if ("noisyor" in (mode, cfg.get("extent_pool"))
                or (mode == "clinical_routed" and cfg.get("focal_pool") == "noisyor")):
            raise ValueError("pool_space logit is incompatible with noisyor")
    for name in ("stain_zscore", "text_center", "biopsy_center", "renorm_class_mean", "det_weight",
                 "clean_synonyms", "balanced_text_groups", "expand_children"):
        if name in cfg and not isinstance(cfg[name], bool):
            raise ValueError(f"{name} must be a boolean")
    j = cfg.get("topj", 5)
    if type(j) is not int or j < 1 or not 0 < cfg.get("topp", 0.1) <= 1:
        raise ValueError("Expected topj >= 1 and 0 < topp <= 1")
    for key in ("tau", "n_ref"):
        if key in cfg and (not np.isfinite(cfg[key]) or cfg[key] <= 0):
            raise ValueError(f"{key} must be finite and positive")
    if cfg.get("banff_rule_attrs", False) not in (False, True, "soft", "hard"):
        raise ValueError("banff_rule_attrs must be false, true, soft or hard")


def score_oof(images, prompt_embeddings, texts, prompt_plan, schema, biopsy_idx, stain_id,
              det_score, folds, y, config, model_temperature, *, return_audit=False,
              save_fold_train_presence=False):
    """Fit and apply every transform independently inside each outer fold.

    Prediction and pure-ZS cutoff construction are label-free. Only the
    calibrated thresholds read labels, and they read outer-training labels.
    """
    validate_recipe(config)
    n, k = len(folds), len(schema["keys"])
    temperature = config.get("temperature", "model")
    temperature = model_temperature if temperature == "model" else float(temperature)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    bi, st = np.asarray(biopsy_idx), np.asarray(stain_id)
    folds, det_score = np.asarray(folds), np.asarray(det_score)
    if (set(folds) != set(range(5)) or y.shape != (n, k) or bi.shape != st.shape
            or bi.shape != det_score.shape or bi.shape != (len(images),)
            or not np.issubdtype(bi.dtype, np.integer) or not np.issubdtype(st.dtype, np.integer)
            or set(bi) != set(range(n)) or not np.isin(st, range(len(STAINS))).all()
            or not np.isfinite(det_score).all() or prompt_plan["keys"] != schema["keys"]
            or prompt_embeddings.shape != (len(texts), images.shape[1])
            or not np.isfinite(prompt_embeddings).all()):
        raise ValueError("Invalid rows, folds, scores or prompt embeddings")
    selected = ONLY_STAINS.get(config.get("stain_fusion"))
    if selected is not None:
        keep = np.flatnonzero(st == selected)
        images, bi, st, det_score = images[keep], bi[keep], st[keep], det_score[keep]
    groups = _groups(bi, n)
    by_stain = [np.flatnonzero(st == s) for s in range(len(STAINS))]
    stain_groups = [[ix[st[ix] == s] for ix in groups] for s in range(len(STAINS))]
    out = dict(presence=np.empty((n, k)), thresholds_cv_cal=np.empty((n, k)),
               thresholds_pure_zs=np.full((n, k), 0.5), cumulative=np.empty((n, k, 4)),
               anchors=np.empty((n, 6)))
    if save_fold_train_presence:
        out["fold_train_presence"] = np.zeros((5, n, k))
    audit = {}
    fold_fit = config.get("image_center", "none") != "none" or config.get("text_center", False)
    cached_logits = None
    cached_probs = None
    for fold in range(5):
        test = folds == fold
        train = ~test
        train_crops = train[bi]
        means = fit_image_center(images, np.flatnonzero(train_crops), st, config.get("image_center", "none"),
                                 config.get("text_center", False))
        if cached_logits is None or fold_fit:
            # Release prior fold matrices before allocating the next fold.
            cached_probs = None
            cached_logits = None
            cached_logits = crop_logits(images, bi, st, prompt_plan, prompt_embeddings, texts, means,
                                        config, temperature, groups, by_stain, keys=prompt_plan["keys"],
                                        edges=schema["edges"], expand_children=config.get("expand_children", False))
        if cached_probs is None or config.get("stain_zscore", False):
            cached_probs = None
            cached_probs, crop_stats = crop_probabilities(cached_logits, by_stain, train_crops, config)
        (p, extent, fraction), late_stats = pool_biopsies(cached_probs, det_score, groups, stain_groups,
                                                        train, schema, config)
        p, cumulative, anchors = _summary_arrays(p, extent.clip(0, 1), fraction, train, schema, config)
        out["presence"][test], out["cumulative"][test], out["anchors"][test] = p[test], cumulative[test], anchors[test]
        out["thresholds_cv_cal"][test] = calibrate_thresholds(p[train], y[train])
        if save_fold_train_presence:
            out["fold_train_presence"][fold, train] = p[train]
        if return_audit:
            audit[fold] = dict(image_means=means, crop_stats=crop_stats, late_stats=late_stats)
    for key, value in out.items():
        maximum = np.asarray([1, 3, 3, 3, 1, 1]) if key == "anchors" else 1
        if not np.isfinite(value).all() or (value < 0).any() or (value > maximum).any():
            raise ValueError(f"Invalid OOF {key}")
    if (np.diff(out["cumulative"], axis=-1) > 0).any():
        raise ValueError("Nonmonotone cumulative predictions")
    return (out, audit) if return_audit else out
