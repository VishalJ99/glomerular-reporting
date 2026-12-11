"""GPU-accelerated ragged instance-level MIL and ordinal models for PER-657.

All pooling operations work on flat/ragged crop tensors indexed by biopsy ID
(zero padding waste across 317k+ crops). Empty bags (e.g., single-stain
ablations where a biopsy lacks a stain) are excluded from pooling and receive
explicit train-only priors, preserving the contract in models/__init__.py.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import interval_censored_nll


def ragged_sum(x: torch.Tensor, bag_idx: torch.Tensor, n_bags: int) -> torch.Tensor:
    out = x.new_zeros((n_bags, *x.shape[1:]))
    out.index_add_(0, bag_idx, x)
    return out


def ragged_logsumexp(
    x: torch.Tensor,
    bag_idx: torch.Tensor,
    n_bags: int,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Numerically stable weighted ragged logsumexp over non-empty bags."""
    max_x = torch.full((n_bags, *x.shape[1:]), -torch.inf, device=x.device, dtype=x.dtype)
    expand_idx = bag_idx.view(-1, *([1] * (x.ndim - 1))).expand_as(x)
    max_x.scatter_reduce_(0, expand_idx, x, reduce="amax", include_self=False)
    exp_x = torch.exp(x - max_x[bag_idx])
    if weights is not None:
        exp_x = exp_x * weights.view(-1, *([1] * (x.ndim - 1)))
    sum_e = ragged_sum(exp_x, bag_idx, n_bags)
    return max_x + torch.log(sum_e.clamp_min(1e-30))


def ragged_softmax(
    logits: torch.Tensor,
    bag_idx: torch.Tensor,
    n_bags: int,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Ragged softmax per bag; optional positive weights act as log-weight offsets."""
    lse = ragged_logsumexp(logits, bag_idx, n_bags, weights=weights)
    probs = torch.exp(logits - lse[bag_idx])
    if weights is not None:
        probs = probs * weights.view(-1, *([1] * (logits.ndim - 1)))
    return probs


def ragged_topk_mean(
    logits: torch.Tensor,
    bag_idx: torch.Tensor,
    n_bags: int,
    topk: int | float,
    order: torch.Tensor | None = None,
    chunk_bags: int = 64,
) -> torch.Tensor:
    """Exact per-bag top-k mean of logits (supports integer k or fraction in (0, 1])."""
    device = logits.device
    counts = torch.bincount(bag_idx, minlength=n_bags)
    if (counts <= 0).any():
        raise ValueError("ragged_topk_mean requires non-empty bags")
    # Sort bags by length so chunks have minimal padding overhead.
    if order is None:
        bag_order = torch.argsort(counts)
    else:
        bag_order = order
    inv_bag_order = torch.empty_like(bag_order)
    inv_bag_order[bag_order] = torch.arange(n_bags, device=device)
    mapped_bag = inv_bag_order[bag_idx]
    crop_sort = torch.argsort(mapped_bag, stable=True)
    sorted_logits = logits[crop_sort]
    sorted_counts = counts[bag_order]
    offsets = torch.zeros(n_bags + 1, device=device, dtype=torch.long)
    offsets[1:] = sorted_counts.cumsum(0)

    out_sorted = logits.new_empty((n_bags, logits.shape[1]))
    for start in range(0, n_bags, chunk_bags):
        end = min(start + chunk_bags, n_bags)
        cb = end - start
        c_counts = sorted_counts[start:end]
        max_len = int(c_counts.max().item())
        c_off = offsets[start:end]
        c_total_start = int(offsets[start].item())
        c_total_end = int(offsets[end].item())
        c_logits = sorted_logits[c_total_start:c_total_end]

        # Build ragged -> [cb, max_len] gather indices.
        bag_ids = torch.repeat_interleave(torch.arange(cb, device=device), c_counts)
        pos_in_bag = torch.arange(len(c_logits), device=device) - (c_off - c_total_start)[bag_ids]
        padded = torch.full((cb, max_len, logits.shape[1]), -torch.inf, device=device, dtype=logits.dtype)
        padded[bag_ids, pos_in_bag] = c_logits

        if isinstance(topk, float):
            k_vec = torch.clamp(torch.round(c_counts.float() * topk).long(), min=1, max=max_len)
            max_k = int(k_vec.max().item())
            top_vals = padded.topk(max_k, dim=1).values
            valid = torch.arange(max_k, device=device)[None, :] < k_vec[:, None]
            top_vals = top_vals.masked_fill(~valid[..., None], 0.0)
            out_sorted[start:end] = top_vals.sum(dim=1) / k_vec[:, None].to(logits.dtype)
        else:
            k_int = int(topk)
            k_eff = min(k_int, max_len)
            top_vals = padded.topk(k_eff, dim=1).values
            k_vec = c_counts.clamp(max=k_eff)
            valid = torch.arange(k_eff, device=device)[None, :] < k_vec[:, None]
            top_vals = top_vals.masked_fill(~valid[..., None], 0.0)
            out_sorted[start:end] = top_vals.sum(dim=1) / k_vec[:, None].to(logits.dtype)

    out = logits.new_empty((n_bags, logits.shape[1]))
    out[bag_order] = out_sorted
    return out


def noisy_or_loss_from_log_neg(
    log_neg: torch.Tensor,
    targets: torch.Tensor,
    known: torch.Tensor,
) -> torch.Tensor:
    """Exact log-space noisy-OR BCE loss, numerically stable at arbitrary bag sizes."""
    target = targets.nan_to_num(0.0).clamp(0.0, 1.0)
    cutoff = -0.6931471805599453
    far = torch.minimum(log_neg, log_neg.new_tensor(cutoff))
    near = torch.maximum(log_neg, log_neg.new_tensor(cutoff))
    log_pos = torch.where(
        log_neg < cutoff,
        torch.log1p(-torch.exp(far)),
        torch.log((-torch.expm1(near)).clamp_min(1e-30)),
    )
    losses = -(target * log_pos + (1.0 - target) * log_neg)
    return torch.where(known, losses, torch.zeros_like(losses))


def monotone_cumulative_logits(raw: torch.Tensor) -> torch.Tensor:
    """Map [..., K, 4] raw parameters to monotonically non-increasing logits."""
    first = raw[..., :1]
    gaps = F.softplus(raw[..., 1:])
    return torch.cat([first, first - gaps.cumsum(dim=-1)], dim=-1)


class RaggedMILModel(nn.Module):
    """Unified vectorized multi-target instance-level MIL model on GPU.

    Supports all Phase 1 pooling families at matched parameter count:
      - mean_prob: mean_i sigmoid(w^T z_i + b)
      - noisy_or: exact BanffNET LinearNoisyOR (normalized or unnormalized, optional logistic_sum inference)
      - gated_ratio: BanffNET LinearGatedRatio (clean weighted mean or exact_reference)
      - focal_lse: normalized log-sum-exp on logits (fixed or learnable tau_c + optional focal/mean mixture)
      - focal_topk: per-bag top-k mean on logits (int k or fraction)
      - clinical_routed: routes focal_entity vs diffuse_pattern/proportion targets to distinct poolers
      - gated_abmil: lightweight Ilse et al. gated attention MIL (single or multi-head)

    Optionally supports:
      - bag_extra_dim: biopsy-level covariates (e.g., standardized log1p(n_crops)) added to bag logits
      - ordinal_nll: exact monotone CumulativeOrdinal parameterization on cumulative groups
    """

    def __init__(
        self,
        in_features: int,
        n_targets: int,
        pooling: str,
        *,
        prior_logits: torch.Tensor,
        median_bag_size: float = 100.0,
        bag_extra_dim: int = 0,
        focal_mask: torch.Tensor | None = None,
        regime_ids: torch.Tensor | None = None,
        focal_pool: str = "focal_lse",
        diffuse_pool: str = "mean_prob",
        proportion_pool: str | None = None,
        focal_tau: float = 2.0,
        focal_topk: int | float | None = None,
        tau: float = 1.0,
        learnable_tau: bool = False,
        mixture: bool = False,
        topk: int | float | None = None,
        normalize_by_bag_size: bool = True,
        logistic_sum_inference: bool = False,
        inference_beta: float = 1.0,
        inference_gamma: float = 2.0,
        exact_reference: bool = False,
        shared_gate: bool = False,
        abmil_hidden: int = 64,
        abmil_heads: int = 1,
        abmil_dropout: float = 0.25,
        bottleneck_dim: int = 0,
        bottleneck_dropout: float = 0.2,
        ordinal_groups: tuple[int, int] | None = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.n_targets = n_targets
        self.pooling = pooling
        self.bag_extra_dim = bag_extra_dim
        self.focal_pool = focal_pool
        self.diffuse_pool = diffuse_pool
        self.proportion_pool = proportion_pool
        self.focal_tau = float(focal_tau)
        self.focal_topk = focal_topk
        self.learnable_tau = learnable_tau
        self.mixture = mixture
        self.topk = topk
        self.normalize_by_bag_size = normalize_by_bag_size
        self.logistic_sum_inference = logistic_sum_inference
        self.inference_beta = float(inference_beta)
        self.inference_gamma = float(inference_gamma)
        self.exact_reference = exact_reference
        self.shared_gate = shared_gate
        self.abmil_heads = abmil_heads
        self.bottleneck_dim = int(bottleneck_dim)
        self.ordinal_groups = ordinal_groups  # (start_col, n_ordinal_keys) where each key spans 4 cols

        if focal_mask is None:
            focal_mask = torch.zeros(n_targets, dtype=torch.bool)
        self.register_buffer("focal_mask", focal_mask.bool())
        if regime_ids is None:
            regime_ids = torch.where(self.focal_mask, torch.zeros_like(self.focal_mask, dtype=torch.long), torch.ones_like(self.focal_mask, dtype=torch.long))
        self.register_buffer("regime_ids", regime_ids.long())

        if pooling == "gated_abmil":
            self.att_v = nn.Linear(in_features, abmil_hidden)
            self.att_u = nn.Linear(in_features, abmil_hidden)
            self.att_w = nn.Linear(abmil_hidden, abmil_heads)
            self.drop = nn.Dropout(abmil_dropout)
            self.weight = nn.Parameter(torch.zeros(in_features * abmil_heads, n_targets))
            self.bias = nn.Parameter(prior_logits.clone())
        else:
            init_scale = 1e-3 if pooling in ("gated_ratio",) or diffuse_pool == "gated_ratio" else 0.0
            if init_scale > 0:
                self.weight = nn.Parameter(torch.randn(in_features, n_targets) * init_scale)
            else:
                self.weight = nn.Parameter(torch.zeros(in_features, n_targets))
            init_bias = prior_logits.clone()
            if pooling == "noisy_or" and not normalize_by_bag_size:
                prev = prior_logits.sigmoid().clamp(1e-4, 1.0 - 1e-4)
                inst_p = (-torch.log1p(-prev) / max(1.0, float(median_bag_size))).clamp(1e-5, 0.49)
                init_bias = torch.logit(inst_p)
            elif pooling == "clinical_routed" and focal_pool == "noisy_or" and not normalize_by_bag_size:
                prev = prior_logits.sigmoid().clamp(1e-4, 1.0 - 1e-4)
                inst_p = (-torch.log1p(-prev) / max(1.0, float(median_bag_size))).clamp(1e-5, 0.49)
                init_bias = torch.where(self.focal_mask, torch.logit(inst_p), init_bias)
            elif pooling == "gated_ratio" and exact_reference:
                prev = prior_logits.sigmoid().clamp(1e-4, 0.98)
                init_bias = torch.logit((0.5 * prev).clamp(1e-4, 0.99))
            self.bias = nn.Parameter(init_bias)

        # Initialize ordinal threshold gaps cleanly when using monotone ordinal parameterization.
        if ordinal_groups is not None:
            o_start, o_keys = ordinal_groups
            with torch.no_grad():
                # raw[..., 1:] passes through softplus; 0.0 -> gap ~ 0.693
                view = self.bias[o_start : o_start + 4 * o_keys].view(o_keys, 4)
                view[:, 1:] = 0.0

        # Gate parameters for gated_ratio (or clinical_routed with gated_ratio diffuse branch).
        needs_gate = pooling == "gated_ratio" or (
            pooling == "clinical_routed" and diffuse_pool == "gated_ratio"
        )
        if needs_gate:
            gate_cols = 1 if shared_gate else n_targets
            self.gate_weight = nn.Parameter(torch.randn(in_features, gate_cols) * 1e-3)
            self.gate_bias = nn.Parameter(torch.zeros(gate_cols))
        else:
            self.gate_weight = None
            self.gate_bias = None

        # Focal sharpness and mixture parameters.
        if pooling == "focal_lse":
            raw_init = math.log(math.expm1(max(float(tau), 1e-3)))
            self.raw_tau = nn.Parameter(
                torch.full((n_targets,), raw_init, dtype=torch.float32),
                requires_grad=learnable_tau,
            )
            self.mixture_logit = nn.Parameter(
                torch.zeros(n_targets, dtype=torch.float32),
                requires_grad=mixture,
            )
        else:
            self.raw_tau = None
            self.mixture_logit = None

        # Biopsy-level auxiliary linear term (e.g., log1p(n_crops)).
        if bag_extra_dim > 0:
            self.bag_extra_weight = nn.Parameter(torch.zeros(bag_extra_dim, n_targets))
        else:
            self.bag_extra_weight = None

        # Optional shared multi-task instance pathology bottleneck (with linear skip).
        if self.bottleneck_dim > 0:
            self.enc_proj = nn.Linear(in_features, self.bottleneck_dim)
            self.enc_ln = nn.LayerNorm(self.bottleneck_dim)
            self.enc_drop = nn.Dropout(bottleneck_dropout)
            self.bottleneck_head = nn.Parameter(torch.zeros(self.bottleneck_dim, n_targets))
        else:
            self.enc_proj = None
            self.bottleneck_head = None

    def l2_penalty_per_target(self) -> torch.Tensor:
        """Per-target L2 squared norm of linear weights (unpenalized biases/tau/mix)."""
        pen = self.weight.square().sum(dim=0)
        if self.gate_weight is not None:
            if self.gate_weight.shape[1] == self.n_targets:
                pen = pen + self.gate_weight.square().sum(dim=0)
            else:
                pen = pen + self.gate_weight.square().sum() / self.n_targets
        if self.bag_extra_weight is not None:
            pen = pen + self.bag_extra_weight.square().sum(dim=0)
        if self.bottleneck_head is not None:
            pen = pen + self.bottleneck_head.square().sum(dim=0)
        return pen

    def shared_l2_penalty(self) -> torch.Tensor:
        """L2 squared norm of shared backbone parameters (GatedABMIL or bottleneck)."""
        pen = self.weight.new_tensor(0.0)
        if self.pooling == "gated_abmil":
            pen = pen + self.att_v.weight.square().sum() + self.att_u.weight.square().sum() + self.att_w.weight.square().sum()
        if self.enc_proj is not None:
            pen = pen + self.enc_proj.weight.square().sum()
        return pen

    def _apply_ordinal_monotone(self, raw_logits: torch.Tensor) -> torch.Tensor:
        if self.ordinal_groups is None:
            return raw_logits
        o_start, o_keys = self.ordinal_groups
        o_end = o_start + 4 * o_keys
        before = raw_logits[..., :o_start]
        mid = raw_logits[..., o_start:o_end].reshape(*raw_logits.shape[:-1], o_keys, 4)
        mid_mono = monotone_cumulative_logits(mid).reshape(*raw_logits.shape[:-1], 4 * o_keys)
        after = raw_logits[..., o_end:]
        return torch.cat([before, mid_mono, after], dim=-1)

    def _pool_lse(
        self,
        logits: torch.Tensor,
        bag_idx: torch.Tensor,
        n_bags: int,
        tau: torch.Tensor,
        weights: torch.Tensor | None,
        w_sum: torch.Tensor,
        mixture_logit: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        scaled = logits * tau[None, :]
        lse = ragged_logsumexp(scaled, bag_idx, n_bags, weights=weights) - torch.log(w_sum[:, None].clamp_min(1e-30))
        focal_logit = lse / tau[None, :]
        if mixture_logit is None:
            return focal_logit.sigmoid(), focal_logit
        p_inst = logits.sigmoid()
        if weights is not None:
            p_inst = p_inst * weights[:, None]
        mean_p = ragged_sum(p_inst, bag_idx, n_bags) / w_sum[:, None].clamp_min(1e-30)
        mix = mixture_logit.sigmoid()[None, :]
        return mix * focal_logit.sigmoid() + (1.0 - mix) * mean_p, None

    def _pool_gated_ratio(
        self,
        z: torch.Tensor,
        dot: torch.Tensor,
        bias: torch.Tensor,
        bag_idx: torch.Tensor,
        n_bags: int,
        weights: torch.Tensor | None,
        cols: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if cols is not None and not self.shared_gate:
            gate = torch.sigmoid(z @ self.gate_weight[:, cols] + self.gate_bias[cols])
        else:
            gate = torch.sigmoid(z @ self.gate_weight + self.gate_bias)
            if cols is None and self.ordinal_groups is not None and not self.shared_gate:
                o_start, o_keys = self.ordinal_groups
                o_end = o_start + 4 * o_keys
                gate_ord = gate[:, o_start:o_end:4].repeat_interleave(4, dim=1)
                gate = torch.cat([gate[:, :o_start], gate_ord, gate[:, o_end:]], dim=1)
        if weights is not None:
            gate = gate * weights[:, None]
        if self.exact_reference:
            raw = gate * dot + bias[None, :]
            if cols is None and self.ordinal_groups is not None:
                raw = self._apply_ordinal_monotone(raw)
            p_inst = raw.sigmoid()
            num = ragged_sum(p_inst, bag_idx, n_bags)
            den = ragged_sum(gate, bag_idx, n_bags).clamp_min(1e-10)
            return (num / den).clamp(0.0, 1.0)
        raw = dot + bias[None, :]
        if cols is None and self.ordinal_groups is not None:
            raw = self._apply_ordinal_monotone(raw)
        p_inst = raw.sigmoid()
        num = ragged_sum(gate * p_inst, bag_idx, n_bags)
        den = ragged_sum(gate, bag_idx, n_bags).clamp_min(1e-10)
        return num / den

    def forward_outputs(
        self,
        z: torch.Tensor,
        bag_idx: torch.Tensor,
        n_bags: int,
        weights: torch.Tensor | None = None,
        bag_extra: torch.Tensor | None = None,
        infer: bool = False,
    ) -> dict[str, torch.Tensor | None]:
        """Return dict with 'prob', optional 'logit', optional 'log_neg' for exact loss."""
        device = z.device
        counts = torch.bincount(bag_idx, minlength=n_bags).to(z.dtype)
        if weights is not None:
            w_sum = ragged_sum(weights, bag_idx, n_bags).clamp_min(1e-10)
            w_norm = weights * (counts[bag_idx] / w_sum[bag_idx])
        else:
            w_sum = counts.clamp_min(1.0)
            w_norm = None

        extra_term = None
        if bag_extra is not None and self.bag_extra_weight is not None:
            extra_term = bag_extra @ self.bag_extra_weight

        if self.pooling == "gated_abmil":
            v = torch.tanh(self.att_v(z))
            u = torch.sigmoid(self.att_u(z))
            att_logits = self.att_w(v * u)  # [N, H_att]
            att = ragged_softmax(att_logits, bag_idx, n_bags, weights=weights)
            if self.abmil_heads == 1:
                bag_h = ragged_sum(z * att, bag_idx, n_bags)
            else:
                parts = [ragged_sum(z * att[:, h : h + 1], bag_idx, n_bags) for h in range(self.abmil_heads)]
                bag_h = torch.cat(parts, dim=1)
            bag_h = self.drop(bag_h)
            bag_logits = bag_h @ self.weight + self.bias[None, :]
            if extra_term is not None:
                bag_logits = bag_logits + extra_term
            bag_logits = self._apply_ordinal_monotone(bag_logits)
            return {"prob": bag_logits.sigmoid(), "logit": bag_logits, "log_neg": None}

        dot = z @ self.weight
        if self.enc_proj is not None:
            h_shared = self.enc_drop(F.gelu(self.enc_ln(self.enc_proj(z))))
            dot = dot + h_shared @ self.bottleneck_head
        if self.pooling == "gated_ratio":
            prob = self._pool_gated_ratio(z, dot, self.bias, bag_idx, n_bags, weights)
            if extra_term is not None:
                prob = (torch.logit(prob.clamp(1e-6, 1.0 - 1e-6)) + extra_term).sigmoid()
            return {"prob": prob, "logit": None, "log_neg": None}

        logits = dot + self.bias[None, :]
        if extra_term is not None:
            logits = logits + extra_term[bag_idx]
        logits = self._apply_ordinal_monotone(logits)

        if self.pooling == "mean_prob":
            p_inst = logits.sigmoid()
            if weights is not None:
                p_inst = p_inst * weights[:, None]
            prob = ragged_sum(p_inst, bag_idx, n_bags) / w_sum[:, None]
            return {"prob": prob, "logit": None, "log_neg": None}

        if self.pooling == "noisy_or":
            log_comp_inst = -F.softplus(logits)
            if self.normalize_by_bag_size:
                if weights is not None:
                    log_neg = ragged_sum(log_comp_inst * weights[:, None], bag_idx, n_bags) / w_sum[:, None]
                else:
                    log_neg = ragged_sum(log_comp_inst, bag_idx, n_bags) / w_sum[:, None]
            else:
                if w_norm is not None:
                    log_neg = ragged_sum(log_comp_inst * w_norm[:, None], bag_idx, n_bags)
                else:
                    log_neg = ragged_sum(log_comp_inst, bag_idx, n_bags)
            if infer and self.logistic_sum_inference:
                p_inst = logits.sigmoid()
                if w_norm is not None:
                    p_inst = p_inst * w_norm[:, None]
                sum_p = ragged_sum(p_inst, bag_idx, n_bags)
                prob = torch.sigmoid(self.inference_beta * (sum_p - self.inference_gamma))
            else:
                prob = -torch.expm1(log_neg)
            return {"prob": prob, "logit": None, "log_neg": log_neg}

        if self.pooling == "focal_lse":
            tau = F.softplus(self.raw_tau).clamp(0.01, 20.0)
            mix_arg = self.mixture_logit if self.mixture else None
            if self.ordinal_groups is not None:
                o_start, o_keys = self.ordinal_groups
                o_end = o_start + 4 * o_keys
                tau_ord = tau[o_start:o_end:4].repeat_interleave(4)
                tau = torch.cat([tau[:o_start], tau_ord, tau[o_end:]], dim=0)
                if mix_arg is not None:
                    mix_ord = mix_arg[o_start:o_end:4].repeat_interleave(4)
                    mix_arg = torch.cat([mix_arg[:o_start], mix_ord, mix_arg[o_end:]], dim=0)
            prob, focal_logit = self._pool_lse(logits, bag_idx, n_bags, tau, weights, w_sum, mix_arg)
            return {"prob": prob, "logit": focal_logit, "log_neg": None}

        if self.pooling == "focal_topk":
            if self.topk is None:
                raise ValueError("focal_topk requires topk parameter")
            bag_logit = ragged_topk_mean(logits, bag_idx, n_bags, self.topk)
            return {"prob": bag_logit.sigmoid(), "logit": bag_logit, "log_neg": None}

        if self.pooling == "clinical_routed":
            if self.proportion_pool is not None:
                groups = [
                    (self.regime_ids == 0, self.focal_pool),
                    (self.regime_ids == 1, self.diffuse_pool),
                    (self.regime_ids == 2, self.proportion_pool),
                ]
            else:
                groups = [
                    (self.focal_mask, self.focal_pool),
                    (~self.focal_mask, self.diffuse_pool),
                ]
            prob = logits.new_empty((n_bags, self.n_targets))
            log_neg_full = None
            log_neg_mask = None

            for mask_g, pool_kind in groups:
                cols = mask_g.nonzero(as_tuple=True)[0]
                if not len(cols):
                    continue
                gl = logits[:, cols]
                if pool_kind == "focal_lse":
                    tau_f = logits.new_full((len(cols),), self.focal_tau)
                    gp, _ = self._pool_lse(gl, bag_idx, n_bags, tau_f, weights, w_sum)
                    prob[:, cols] = gp
                elif pool_kind == "focal_topk":
                    tk = self.focal_topk if self.focal_topk is not None else 0.1
                    prob[:, cols] = ragged_topk_mean(gl, bag_idx, n_bags, tk).sigmoid()
                elif pool_kind == "noisy_or":
                    lci = -F.softplus(gl)
                    if self.normalize_by_bag_size:
                        ln = ragged_sum(lci * (weights[:, None] if weights is not None else 1.0), bag_idx, n_bags) / w_sum[:, None]
                    else:
                        ln = ragged_sum(lci * (w_norm[:, None] if w_norm is not None else 1.0), bag_idx, n_bags)
                    if infer and self.logistic_sum_inference:
                        pi = gl.sigmoid() * (w_norm[:, None] if w_norm is not None else 1.0)
                        prob[:, cols] = torch.sigmoid(self.inference_beta * (ragged_sum(pi, bag_idx, n_bags) - self.inference_gamma))
                    else:
                        prob[:, cols] = -torch.expm1(ln)
                    if log_neg_full is None:
                        log_neg_full = logits.new_zeros((n_bags, self.n_targets))
                        log_neg_mask = torch.zeros(self.n_targets, dtype=torch.bool, device=device)
                    log_neg_full[:, cols] = ln
                    log_neg_mask[cols] = True
                elif pool_kind == "mean_prob":
                    pi = gl.sigmoid() * (weights[:, None] if weights is not None else 1.0)
                    prob[:, cols] = ragged_sum(pi, bag_idx, n_bags) / w_sum[:, None]
                elif pool_kind == "gated_ratio":
                    dp = self._pool_gated_ratio(
                        z,
                        dot[:, cols],
                        self.bias[cols],
                        bag_idx,
                        n_bags,
                        weights,
                        cols=cols,
                    )
                    if extra_term is not None:
                        dp = (torch.logit(dp.clamp(1e-6, 1.0 - 1e-6)) + extra_term[:, cols]).sigmoid()
                    prob[:, cols] = dp
                elif pool_kind == "focal_lse_low":
                    tau_d = logits.new_full((len(cols),), 0.1)
                    dp, _ = self._pool_lse(gl, bag_idx, n_bags, tau_d, weights, w_sum)
                    prob[:, cols] = dp
                else:
                    raise ValueError(f"Unknown routed pool_kind: {pool_kind}")

            return {
                "prob": prob,
                "logit": None,
                "log_neg": log_neg_full,
                "log_neg_mask": log_neg_mask,
            }

        raise ValueError(f"Unknown MIL pooling: {self.pooling}")


def compute_mil_per_target_loss(
    outputs: dict[str, torch.Tensor | None],
    y: torch.Tensor,
    known: torch.Tensor,
    *,
    ordinal_groups: tuple[int, int] | None = None,
    lo_ord: torch.Tensor | None = None,
    hi_ord: torch.Tensor | None = None,
    pos_weight: torch.Tensor | None = None,
    focal_gamma_neg: float = 0.0,
    balanced_eval: bool = False,
) -> torch.Tensor:
    """Return [M] mean masked loss per target column (decoupled across columns)."""
    prob = outputs["prob"]
    logit = outputs["logit"]
    log_neg = outputs["log_neg"]

    target = y.nan_to_num(0.0).clamp(0.0, 1.0)
    if log_neg is not None and focal_gamma_neg == 0.0:
        log_neg_mask = outputs.get("log_neg_mask")
        if log_neg_mask is None:
            elem_loss = noisy_or_loss_from_log_neg(log_neg, y, known)
        else:
            has_ln = log_neg_mask[None, :].expand_as(known)
            safe_ln = torch.where(has_ln, log_neg, log_neg.new_tensor(-1.0))
            ln_loss = noisy_or_loss_from_log_neg(safe_ln, y, known & has_ln)
            bce_loss = F.binary_cross_entropy(prob.clamp(1e-7, 1.0 - 1e-7), target, reduction="none")
            bce_loss = torch.where(known & ~has_ln, bce_loss, torch.zeros_like(bce_loss))
            elem_loss = ln_loss + bce_loss
    elif logit is not None and focal_gamma_neg == 0.0:
        elem_loss = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
        elem_loss = torch.where(known, elem_loss, torch.zeros_like(elem_loss))
    else:
        p_c = prob.clamp(1e-7, 1.0 - 1e-7)
        if focal_gamma_neg > 0.0:
            # Asymmetric focal loss: full weight on positives, (p^gamma_neg) downweighting on easy negatives.
            pos_term = -target * torch.log(p_c)
            neg_term = -(1.0 - target) * (p_c.detach().pow(focal_gamma_neg)) * torch.log(1.0 - p_c)
            elem_loss = pos_term + neg_term
        else:
            elem_loss = F.binary_cross_entropy(p_c, target, reduction="none")
        elem_loss = torch.where(known, elem_loss, torch.zeros_like(elem_loss))

    if balanced_eval:
        is_pos = known & (target == 1.0)
        is_neg = known & (target == 0.0)
        has_both = (is_pos.sum(dim=0) > 0) & (is_neg.sum(dim=0) > 0) & ((is_pos | is_neg).sum(dim=0) == known.sum(dim=0))
        pos_mean = torch.where(is_pos, elem_loss, torch.zeros_like(elem_loss)).sum(dim=0) / is_pos.sum(dim=0).clamp_min(1).to(prob.dtype)
        neg_mean = torch.where(is_neg, elem_loss, torch.zeros_like(elem_loss)).sum(dim=0) / is_neg.sum(dim=0).clamp_min(1).to(prob.dtype)
        plain_mean = elem_loss.sum(dim=0) / known.sum(dim=0).clamp_min(1).to(prob.dtype)
        per_col = torch.where(has_both, 0.5 * (pos_mean + neg_mean), plain_mean)
    elif pos_weight is not None:
        # Weight positive targets by moderated pos_weight while keeping mean loss scale invariant.
        sample_w = torch.where(known, 1.0 + (pos_weight[None, :] - 1.0) * target, torch.zeros_like(elem_loss))
        per_col = (elem_loss * sample_w).sum(dim=0) / sample_w.sum(dim=0).clamp_min(1.0)
    else:
        denom = known.sum(dim=0).clamp_min(1).to(prob.dtype)
        per_col = elem_loss.sum(dim=0) / denom

    if ordinal_groups is not None and lo_ord is not None and hi_ord is not None:
        o_start, o_keys = ordinal_groups
        o_end = o_start + 4 * o_keys
        cp = prob[:, o_start:o_end].reshape(prob.shape[0], o_keys, 4)
        cp_safe = torch.cummin(cp.clamp(1e-7, 1.0 - 1e-7), dim=-1).values
        ord_elem = interval_censored_nll(cp_safe, lo_ord, hi_ord, reduction="none")
        ord_valid = torch.isfinite(lo_ord) & torch.isfinite(hi_ord) & ~((lo_ord == 0) & (hi_ord == 4))
        ord_mean = ord_elem.sum(dim=0) / ord_valid.sum(dim=0).clamp_min(1).to(prob.dtype)
        ord_cols = (ord_mean[:, None].expand(o_keys, 4) / 4.0).reshape(-1)
        per_col = torch.cat([per_col[:o_start], ord_cols, per_col[o_end:]], dim=0)

    return per_col


def pava_nonincreasing(x: np.ndarray) -> np.ndarray:
    """Exact L2 projection of last axis (length 4) onto non-increasing sequences."""
    arr = np.asarray(x, dtype=np.float64)
    orig_shape = arr.shape
    flat = arr.reshape(-1, orig_shape[-1]).copy()
    m = flat.shape[1]
    # Fast exact PAVA for short ordinal sequences (m=4).
    for row in flat:
        blocks = [[row[j], 1] for j in range(m)]
        i = 0
        while i < len(blocks) - 1:
            if blocks[i][0] < blocks[i + 1][0]:
                total_w = blocks[i][1] + blocks[i + 1][1]
                avg = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / total_w
                blocks[i] = [avg, total_w]
                blocks.pop(i + 1)
                if i > 0:
                    i -= 1
            else:
                i += 1
        pos = 0
        for val, w in blocks:
            row[pos : pos + w] = val
            pos += w
    return flat.reshape(orig_shape).astype(np.float32)


def tree_propagate(probs: np.ndarray, keys: list[str], edges: list[dict]) -> np.ndarray:
    """Propagate child probabilities upward to ancestors (p_parent = max(p_parent, p_child))."""
    index = {k: i for i, k in enumerate(keys)}
    children = {k: [] for k in keys}
    for edge in edges:
        parent = edge["parent"] if isinstance(edge, dict) else edge[0]
        child = edge["child"] if isinstance(edge, dict) else edge[1]
        if parent in index and child in index:
            children[parent].append(child)
    out = probs.copy()
    done = set()

    def visit(key):
        if key in done:
            return
        for child in children[key]:
            visit(child)
            out[:, index[key]] = np.maximum(out[:, index[key]], out[:, index[child]])
        done.add(key)

    for k in keys:
        visit(k)
    return out
