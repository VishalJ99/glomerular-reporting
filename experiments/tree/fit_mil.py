"""Batched fitting with the PER-657 ragged model and inner-validation selection."""

import numpy as np

from .train_tree import conditional_partitions, smoothed_prior, standardize


def dag_penalty(probabilities, edges):
    if not len(edges):
        return probabilities.new_zeros(())
    parents, children = edges.T
    return (probabilities[:, children] - probabilities[:, parents]).relu().square().mean()


def target_weights(axis):
    return np.array([1.0 / (len(np.unique(axis)) * np.count_nonzero(axis == a)) for a in axis])


def crop_means(model, batch, active_columns):
    import torch
    from torch.nn import functional as F

    from experiments.probes.models.mil import ragged_sum

    z = batch.crops
    logits = z @ model.weight[:, active_columns] + model.bias[active_columns]
    if model.enc_proj is not None:
        hidden = model.enc_drop(F.gelu(model.enc_ln(model.enc_proj(z))))
        logits = logits + hidden @ model.bottleneck_head[:, active_columns]
    counts = torch.bincount(batch.bag_indices, minlength=len(batch.rows))
    return ragged_sum(logits.sigmoid(), batch.bag_indices, len(batch.rows)) / counts[:, None]


def loss_columns(outputs, labels):
    from experiments.probes.models.mil import compute_mil_per_target_loss

    known = labels.isfinite()
    count = known.sum(dim=0)
    return compute_mil_per_target_loss(outputs, labels, known) * count


def fit_mil(bags, y, regimes, axes, split, val_query, config, edges, strength, mean_cols,
            max_crops, seed):
    """Select a wd/epoch per independent head or jointly for a shared model.

    Accumulate the full-fold gradient over complete-bag batches before each
    optimizer step, retaining the PER-657 per-target and per-axis weighting.
    """
    import torch

    from experiments.probes.models.mil import RaggedMILModel

    device = bags.features.device
    shared = config["pooling"] == "gated_abmil" or bool(config.get("bottleneck_dim", 0))
    grid, epochs, interval = config["wd_grid"], config["max_epochs"], config["eval_every"]
    y_tensor = torch.as_tensor(y, dtype=torch.float32, device=device)
    edge_index = torch.as_tensor(edges, dtype=torch.long, device=device).reshape(-1, 2)
    mean_cols = np.asarray(mean_cols, dtype=int)

    def stage(train_indices, query_indices, validation=None):
        train_batches = bags.batches(train_indices, max_crops)
        eval_batches = bags.batches(query_indices, max_crops)
        if train_batches:
            train_batches, eval_batches = standardize(train_batches, eval_batches)
        available = train_indices[bags.counts[train_indices] > 0]
        known = np.isfinite(y[available])
        low = np.where(known, y[available], np.inf).min(axis=0, initial=np.inf)
        high = np.where(known, y[available], -np.inf).max(axis=0, initial=-np.inf)
        active = (known.sum(axis=0) >= 2) & (high - low > 1e-6)
        prior = smoothed_prior(y[train_indices]).clip(1e-4, 1 - 1e-4)
        lookup = np.empty(len(y), dtype=int)
        lookup[query_indices] = np.arange(len(query_indices))
        observed = None
        if validation is not None:
            observed = np.zeros(len(y), dtype=bool)
            observed[validation] = True

        def train_model(wd, stop_epochs):
            cols = np.flatnonzero(active & (stop_epochs > 0))
            last = int(stop_epochs.max())
            predictions = np.broadcast_to(prior, (len(query_indices), len(prior))).copy()
            means = predictions[:, mean_cols].copy() if len(mean_cols) else None
            if not len(cols):
                if observed is None:
                    return predictions, means
                return [(min(interval, epochs), np.full(len(prior), np.inf), predictions)]

            tensor_cols = torch.as_tensor(cols, device=device)
            tensor_prior = torch.as_tensor(prior, device=device)
            tensor_regimes = torch.as_tensor(regimes[cols], device=device)
            torch.manual_seed(seed)
            model = RaggedMILModel(
                bags.features.shape[1], len(cols), config["pooling"],
                prior_logits=torch.logit(tensor_prior[tensor_cols]),
                focal_mask=tensor_regimes == 0, regime_ids=tensor_regimes,
                focal_pool=config.get("focal_pool", "focal_lse"),
                diffuse_pool=config.get("diffuse_pool", "mean_prob"),
                proportion_pool=config.get("proportion_pool"),
                focal_tau=config.get("focal_tau", 2.0),
                normalize_by_bag_size=config.get("normalize_by_bag_size", True),
                bottleneck_dim=config.get("bottleneck_dim", 0),
                bottleneck_dropout=config.get("bottleneck_dropout", 0.2),
                abmil_hidden=config.get("abmil_hidden", 64),
                abmil_heads=config.get("abmil_heads", 1),
                abmil_dropout=config.get("abmil_dropout", 0.25),
            ).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=epochs, eta_min=config["lr"] * 0.005,
            )
            weights = torch.as_tensor(target_weights(axes[cols]) if shared else np.ones(len(cols)),
                                      dtype=torch.float32, device=device)
            denominators = torch.as_tensor(known[:, cols].sum(axis=0).clip(1, None), device=device)
            train_data = [(b, y_tensor[b.rows][:, tensor_cols]) for b in train_batches]
            shared_scale = max(1, config.get("bottleneck_dim", 0),
                               2 * config["abmil_hidden"] if config["pooling"] == "gated_abmil" else 0)
            checkpoints = []
            snapshot_epochs = set(stop_epochs[cols])
            mean_j = np.flatnonzero(np.isin(mean_cols, cols))
            mean_model_cols = np.searchsorted(cols, mean_cols[mean_j])

            @torch.no_grad()
            def evaluate(epoch=None):
                model.eval()
                if epoch is None:
                    found = np.arange(len(cols))
                else:
                    found = np.flatnonzero(stop_epochs[cols] == epoch)
                scores = predictions.copy() if epoch is None else predictions
                total_loss = tensor_prior.new_zeros(len(cols))
                total_known = tensor_prior.new_zeros(len(cols))
                for batch in eval_batches:
                    outputs = model.forward_outputs(batch.crops, batch.bag_indices, len(batch.rows), infer=True)
                    query = lookup[batch.rows]
                    scores[np.ix_(query, cols[found])] = outputs["prob"][:, found].cpu().numpy()
                    if observed is not None and observed[batch.rows].any():
                        labels = y_tensor[batch.rows][:, tensor_cols]
                        labels = labels.masked_fill(
                            ~torch.as_tensor(observed[batch.rows], device=device)[:, None], torch.nan,
                        )
                        total_loss += loss_columns(outputs, labels)
                        total_known += labels.isfinite().sum(dim=0)
                    elif observed is None and len(mean_j):
                        selected = stop_epochs[mean_cols[mean_j]] == epoch
                        if selected.any():
                            means[np.ix_(query, mean_j[selected])] = crop_means(
                                model, batch, mean_model_cols[selected],
                            ).cpu().numpy()
                if epoch is None:
                    losses = np.full(len(prior), np.inf)
                    losses[cols] = torch.where(total_known > 0, total_loss / total_known.clamp_min(1),
                                               torch.inf).cpu().numpy()
                    return losses, scores

            for ep in range(1, last + 1):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                for batch, labels in train_data:
                    outputs = model.forward_outputs(batch.crops, batch.bag_indices, len(batch.rows))
                    loss = (loss_columns(outputs, labels) / denominators * weights).sum()
                    if strength:
                        # Inactive endpoints have the same training prior used for inference.
                        full = tensor_prior.expand(len(batch.rows), -1).clone()
                        full[:, tensor_cols] = outputs["prob"]
                        loss = loss + strength * (len(batch.rows) / len(available)) * dag_penalty(full, edge_index)
                    loss.backward()
                penalty = (weights * model.l2_penalty_per_target()).sum()
                if shared:
                    penalty = penalty + model.shared_l2_penalty() / shared_scale
                (0.5 * wd * penalty).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
                scheduler.step()
                if observed is not None and (ep % interval == 0 or ep == last):
                    losses, scores = evaluate()
                    checkpoints.append((ep, losses, scores))
                if observed is None and ep in snapshot_epochs:
                    evaluate(ep)

            return checkpoints if observed is not None else (predictions, means)

        return train_model

    inner = stage(split.inner_train, val_query, split.inner_val)
    candidates = [(wd, ep, losses, scores) for wd in grid for ep, losses, scores in
                  inner(wd, np.full(y.shape[1], epochs))]
    losses = np.stack([item[2] for item in candidates])
    if shared:
        valid = np.isfinite(losses).any(axis=0)
        best = int(np.argmin(losses[:, valid] @ target_weights(axes[valid]))) if valid.any() else 0
        choices = np.full(y.shape[1], best)
    else:
        choices = losses.argmin(axis=0)
    columns = np.arange(y.shape[1])
    val = np.stack([item[3] for item in candidates])[choices, :, columns].T
    chosen_wd = np.array([candidates[i][0] for i in choices])
    chosen_epoch = np.array([candidates[i][1] for i in choices])
    del inner, candidates
    refit = stage(split.outer_train, split.heldout)
    held = np.empty((len(split.heldout), y.shape[1]), dtype=np.float32)
    means = np.empty((len(split.heldout), len(mean_cols)), dtype=np.float32) if len(mean_cols) else None
    for wd in np.unique(chosen_wd):
        selected = chosen_wd == wd
        output, crop = refit(float(wd), np.where(selected, chosen_epoch, 0))
        held[:, selected] = output[:, selected]
        if len(mean_cols):
            selected_means = selected[mean_cols]
            means[:, selected_means] = crop[:, selected_means]
    return held, val, means, {"wd": chosen_wd.tolist(), "epochs": chosen_epoch.tolist()}


def fit_stains(bags, labels, schema, dag, split, arm, config, strength, max_crops, seed):
    selected = dag.leaves if arm == "flat_leaves" else np.arange(len(dag.supported))
    anchor_proportions = [dag.supported.index(name) for name in
                          ("Global glomerulosclerosis", "Segmental glomerulosclerosis")]
    regime_id = {"focal_entity": 0, "diffuse_pattern": 1, "proportion": 2}
    regimes = np.array([regime_id[schema["regimes"][c]] for c in dag.columns])
    val = np.zeros((len(split.inner_val), len(dag.supported)), dtype=np.float32)
    held = np.zeros((len(split.heldout), len(dag.supported)), dtype=np.float32)
    mean = np.zeros_like(held)
    n_val = np.zeros((len(val), 1), dtype=int)
    n_held = np.zeros((len(held), 1), dtype=int)
    info = {}
    for si, (stain, data) in enumerate(bags.items()):
        available = data.counts > 0
        val_available, held_available = available[split.inner_val], available[split.heldout]
        n_val += val_available[:, None]
        n_held += held_available[:, None]
        groups = {}
        topological = dag.topological if arm == "hier_cond" else selected
        stain_info = {"fallbacks": {}, "models": []}
        fallback_heads = np.zeros(len(dag.supported), dtype=bool)
        for child in topological:
            child_split, fallback = (
                conditional_partitions(labels, dag.direct_parents[child], child, split, available)
                if arm == "hier_cond" else (split, None)
            )
            if fallback:
                fallback_heads[child] = True
                stain_info["fallbacks"][dag.supported[child]] = fallback
            key = tuple(child_split.outer_train.tolist())
            groups.setdefault(key, (child_split, []))[1].append(child)
        stain_val, stain_held, stain_mean = np.zeros_like(val), np.zeros_like(held), np.zeros_like(mean)
        prior_val, prior_held = np.zeros(len(dag.supported)), np.zeros(len(dag.supported))
        for child_split, columns in groups.values():
            cols = np.asarray(columns)
            mean_local = [i for i, c in enumerate(cols) if c in anchor_proportions]
            p_held, p_val, p_mean, selection = fit_mil(
                data, labels[:, cols], regimes[cols], np.zeros(len(cols), dtype=int),
                child_split, split.inner_val, config, dag.edges if strength else (), strength,
                mean_local, max_crops, seed + si,
            )
            stain_val[:, cols] = p_val
            stain_held[:, cols] = p_held
            if mean_local:
                stain_mean[:, cols[mean_local]] = p_mean
            prior_val[cols] = smoothed_prior(labels[np.ix_(child_split.inner_train, cols)])
            prior_held[cols] = smoothed_prior(labels[np.ix_(child_split.outer_train, cols)])
            stain_info["models"].append({
                "lesions": [dag.supported[c] for c in cols],
                "outer_train_n": len(child_split.outer_train),
                "inner_train_n": len(child_split.inner_train),
                "inner_val_n": len(child_split.inner_val),
                **selection,
            })
        if arm == "hier_cond":
            stain_val = dag.conditional_to_marginal(stain_val, fallback_heads)
            stain_held = dag.conditional_to_marginal(stain_held, fallback_heads)
            prior_val = dag.conditional_to_marginal(prior_val, fallback_heads)
            prior_held = dag.conditional_to_marginal(prior_held, fallback_heads)
            for child in anchor_proportions:
                parents = dag.direct_parents[child]
                if parents:
                    ceiling = stain_held[:, list(parents)].min(axis=1)
                    if fallback_heads[child]:
                        stain_mean[:, child] = np.minimum(stain_mean[:, child], ceiling)
                    else:
                        stain_mean[:, child] *= ceiling
        val += stain_val * val_available[:, None]
        held += stain_held * held_available[:, None]
        mean += stain_mean * held_available[:, None]
        if si == 0:
            missing_val = np.zeros_like(prior_val)
            missing_held = np.zeros_like(prior_held)
        missing_val += prior_val / len(bags)
        missing_held += prior_held / len(bags)
        info[stain] = stain_info
    val = np.divide(val, n_val, out=np.broadcast_to(missing_val, val.shape).astype(np.float32), where=n_val > 0)
    held = np.divide(held, n_held, out=np.broadcast_to(missing_held, held.shape).astype(np.float32), where=n_held > 0)
    mean = np.divide(mean, n_held, out=np.broadcast_to(missing_held, mean.shape).astype(np.float32), where=n_held > 0)
    return val, held, mean, info
