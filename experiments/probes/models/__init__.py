"""Editable MIL building blocks. Bags are [instances, features] or [batch, instances, features].

A boolean mask marks real instances. Empty bags are rejected: absence of a stain
must be handled explicitly by the caller rather than disguised as tissue.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _bag(h, mask=None):
    single = h.ndim == 2
    if single:
        h = h.unsqueeze(0)
        if mask is not None:
            mask = mask.unsqueeze(0)
    if h.ndim != 3:
        raise ValueError("Expected [N,D] or [B,N,D]")
    if mask is None:
        mask = torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
    mask = mask.bool()
    if mask.shape != h.shape[:2] or not mask.any(dim=1).all():
        raise ValueError("Each bag must contain at least one valid instance")
    return h.masked_fill(~mask[..., None], 0), mask, single


def logistic_sum_model(probabilities, beta=1.0, gamma=2.0, dim=0):
    """Exact BanffNET sigmoid(beta * (sum(instance p) - gamma))."""
    return torch.sigmoid(beta * (probabilities.sum(dim=dim) - gamma))


class LinearNoisyOR(nn.Module):
    def __init__(
        self,
        input_features_size,
        output_features_size=1,
        bias=True,
        normalize_by_bag_size=False,
        apply_numerical_stabilization=True,
        logistic_sum_inference=False,
        inference_beta=1.0,
        inference_gamma=2.0,
    ):
        super().__init__()
        if normalize_by_bag_size and not apply_numerical_stabilization:
            raise ValueError("Bag normalization requires log-space stabilization")
        self.classifier = nn.Linear(input_features_size, output_features_size, bias=bias)
        self.normalize_by_bag_size = normalize_by_bag_size
        self.logistic_sum_inference = logistic_sum_inference
        self.inference_beta, self.inference_gamma = inference_beta, inference_gamma

    def log_complement(self, h, mask=None):
        """Log P(bag negative), without forming a saturated bag probability."""
        h, mask, single = _bag(h, mask)
        logits = self.classifier(h)
        log_complement = (-F.softplus(logits)).masked_fill(~mask[..., None], 0)
        total = log_complement.sum(1)
        if self.normalize_by_bag_size:
            total = total / mask.sum(1, keepdim=True)
        return total[0] if single else total

    def forward(self, h, mask=None):
        return -torch.expm1(self.log_complement(h, mask))

    def loss(self, h, targets, mask=None, reduction="mean"):
        """Fit with model.loss(h, targets, mask), never BCE(model(h), targets).

        Exact noisy-OR rounds to probability 1 for ordinary 100+ instance
        bags. Working with log P(negative) preserves the negative-target
        gradient, and log1mexp preserves small positive-target losses too.
        NaN targets are masked, including in the mean denominator.
        """
        log_negative = self.log_complement(h, mask)
        known = torch.isfinite(targets)
        target = targets.nan_to_num(0)
        if ((target[known] < 0) | (target[known] > 1)).any():
            raise ValueError("Binary targets must be in [0,1]")
        # Both branches are evaluated by torch.where: keep both log arguments
        # away from zero to avoid an unused infinite derivative at extremes.
        cutoff = -0.6931471805599453
        far = torch.minimum(log_negative, log_negative.new_tensor(cutoff))
        near = torch.maximum(log_negative, log_negative.new_tensor(cutoff))
        log_positive = torch.where(
            log_negative < cutoff, torch.log1p(-torch.exp(far)), torch.log(-torch.expm1(near))
        )
        losses = -(target * log_positive + (1 - target) * log_negative)
        losses = torch.where(known, losses, torch.zeros_like(losses))
        if reduction == "none":
            return losses
        if reduction == "sum":
            return losses.sum()
        if reduction != "mean":
            raise ValueError(reduction)
        return losses.sum() / known.sum().clamp_min(1)

    def infer(self, h, mask=None):
        if not self.logistic_sum_inference:
            return self(h, mask)
        h, mask, single = _bag(h, mask)
        p = self.classifier(h).sigmoid().masked_fill(~mask[..., None], 0)
        out = logistic_sum_model(p, self.inference_beta, self.inference_gamma, dim=1)
        return out[0] if single else out

    def infer_patch_level(self, h):
        return self.classifier(h).sigmoid()


class LinearGatedRatio(nn.Module):
    """Clean weighted mean by default; exact_reference preserves cached BanffNET.

    The reference classifies gate*h then sums *unweighted* p, divides by
    sum(gate), and clamps. This unusual reference behavior is intentionally
    explicit and separately testable, rather than silently called a mean.
    """

    def __init__(self, input_features_size, output_features_size=1, bias=True, exact_reference=False):
        super().__init__()
        self.gate = nn.Linear(input_features_size, 1, bias=bias)
        self.classifier = nn.Linear(input_features_size, output_features_size, bias=bias)
        self.exact_reference = exact_reference

    def forward(self, h, mask=None):
        h, mask, single = _bag(h, mask)
        gate = self.gate(h).sigmoid().masked_fill(~mask[..., None], 0)
        p = self.classifier(gate * h if self.exact_reference else h).sigmoid()
        numerator = (p * (mask[..., None] if self.exact_reference else gate)).sum(1)
        out = numerator / gate.sum(1).clamp_min(1e-10)
        if self.exact_reference:
            out = out.clamp(0, 1)
        return out[0] if single else out

    def infer(self, h, mask=None):
        return self(h, mask)

    def infer_patch_level(self, h):
        gate = self.gate(h).sigmoid()
        return gate * self.classifier(gate * h if self.exact_reference else h).sigmoid()


class FocalPool(nn.Module):
    """Normalized LSE on logits; learnable per-target tau and extent mixture.

    tau approaches zero for the mean and increases toward a maximum. The
    mixture blends the focal probability with mean instance probability.
    """

    def __init__(self, n_targets, tau=1.0, learnable=True, mixture=False, topk=None):
        super().__init__()
        self.raw_tau = nn.Parameter(
            torch.full((n_targets,), float(tau)).expm1().log(), requires_grad=learnable
        )
        self.mixture_logit = nn.Parameter(torch.zeros(n_targets), requires_grad=mixture)
        self.mixture, self.topk = mixture, topk

    def forward(self, logits, mask=None):
        logits, mask, single = _bag(logits, mask)
        if self.topk is not None:
            # A fraction uses each bag's own real count, never the padded length.
            pooled = []
            for x, valid in zip(logits, mask):
                values = x[valid]
                k = (
                    max(1, int(round(len(values) * self.topk)))
                    if isinstance(self.topk, float)
                    else int(self.topk)
                )
                pooled.append(values.topk(min(k, len(values)), dim=0).values.mean(0).sigmoid())
            out = torch.stack(pooled)
        else:
            tau = F.softplus(self.raw_tau).clamp_min(1e-3)
            focal = (
                (
                    torch.logsumexp((logits * tau).masked_fill(~mask[..., None], -torch.inf), 1)
                    - mask.sum(1, keepdim=True).log()
                )
                / tau
            ).sigmoid()
            out = focal
            if self.mixture:
                mean = logits.sigmoid().masked_fill(~mask[..., None], 0).sum(1) / mask.sum(1, keepdim=True)
                mix = self.mixture_logit.sigmoid()
                out = mix * focal + (1 - mix) * mean
        return out[0] if single else out


class GatedABMIL(nn.Module):
    def __init__(self, input_features_size, output_features_size, hidden=64):
        super().__init__()
        self.v = nn.Linear(input_features_size, hidden)
        self.u = nn.Linear(input_features_size, hidden)
        self.attention = nn.Linear(hidden, 1)
        self.head = nn.Linear(input_features_size, output_features_size)

    def forward(self, h, mask=None):
        h, mask, single = _bag(h, mask)
        logits = self.attention(self.v(h).tanh() * self.u(h).sigmoid()).squeeze(-1)
        attention = logits.masked_fill(~mask, -torch.inf).softmax(1)
        out = self.head((h * attention[..., None]).sum(1))
        return out[0] if single else out


class CumulativeOrdinalHead(nn.Module):
    """Four ordered cumulative probabilities for five bins (0..4)."""

    def __init__(self, in_features, n_targets):
        super().__init__()
        self.linear = nn.Linear(in_features, n_targets * 4)
        self.n_targets = n_targets

    def forward(self, x):
        raw = self.linear(x).reshape(*x.shape[:-1], self.n_targets, 4)
        logits = torch.cat([raw[..., :1], raw[..., :1] - F.softplus(raw[..., 1:]).cumsum(-1)], -1)
        return logits.sigmoid()


def interval_censored_nll(cumulative, lo, hi, reduction="mean"):
    """-log(P(bin>=lo) - P(bin>hi)); missing and [0,4] contribute zero.

    Input must already be monotonic; the head above enforces that. Bounds are
    integral 0..4 with NaN marking unknown. The mean counts informative cases.
    """
    valid = torch.isfinite(lo) & torch.isfinite(hi)
    if (
        (lo[valid] < 0)
        | (hi[valid] > 4)
        | (lo[valid] > hi[valid])
        | (lo[valid] != lo[valid].round())
        | (hi[valid] != hi[valid].round())
    ).any():
        raise ValueError("Invalid ordinal interval")
    if ((cumulative[..., 1:] - cumulative[..., :-1]) > 1e-6).any():
        raise ValueError("Cumulative probabilities must be nonincreasing")
    valid &= ~((lo == 0) & (hi == 4))
    padded = torch.cat(
        [torch.ones_like(cumulative[..., :1]), cumulative, torch.zeros_like(cumulative[..., :1])], -1
    )
    a, b = lo.nan_to_num(0).long(), hi.nan_to_num(4).long() + 1
    mass = padded.gather(-1, a[..., None]).squeeze(-1) - padded.gather(-1, b[..., None]).squeeze(-1)
    loss = -mass.clamp_min(torch.finfo(cumulative.dtype).eps).log()
    loss = torch.where(valid, loss, torch.zeros_like(loss))
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    if reduction != "mean":
        raise ValueError(reduction)
    return loss.sum() / valid.sum().clamp_min(1)


class StainLateFusion(nn.Module):
    """Fuse separately fitted H&E/PAS/Jones predictions, [biopsy, 3, target].

    Each per-stain model and its scaler must be fit on inner-train only.
    Call fit_validation(inner_val_predictions, inner_val_targets) to learn
    three shared nonnegative weights. Refit per-stain models on outer-train,
    then apply this frozen fusion to outer-heldout predictions. Neither
    targets nor predictions from outer-heldout enter fit_validation.

    Missing stains redistribute available weights. All-missing biopsies use
    an explicit caller-supplied train-only prior (default 0.5), never zeros.
    mean/max modes are fixed rules with the same missing-stain handling.
    """

    def __init__(self, mode="learned", prior=0.5):
        super().__init__()
        if mode not in ("learned", "mean", "max"):
            raise ValueError(mode)
        self.mode = mode
        self.weight_logits = nn.Parameter(torch.zeros(3), requires_grad=mode == "learned")
        self.register_buffer("prior", torch.as_tensor(prior, dtype=torch.float32))

    def forward(self, probabilities, available=None):
        if probabilities.ndim != 3 or probabilities.shape[1] != 3:
            raise ValueError("Expected [biopsy,3,target] in H&E/PAS/Jones order")
        valid = torch.isfinite(probabilities)
        if available is not None:
            if available.shape != probabilities.shape[:2]:
                raise ValueError("Stain availability must be [biopsy,3]")
            valid = valid & available[..., None].bool()
        values = probabilities.nan_to_num(0.0)
        if ((values[valid] < 0) | (values[valid] > 1)).any():
            raise ValueError("Fusion inputs must be probabilities")
        any_valid = valid.any(dim=1)
        if self.mode == "max":
            fused = values.masked_fill(~valid, -torch.inf).amax(dim=1)
        else:
            weights = (
                self.weight_logits.softmax(0)
                if self.mode == "learned"
                else torch.ones_like(self.weight_logits)
            )
            weights = weights[None, :, None] * valid
            fused = (values * weights).sum(1) / weights.sum(1).clamp_min(1e-10)
        return torch.where(any_valid, fused, self.prior.to(probabilities))

    def fit_validation(self, probabilities, targets, available=None, max_iter=50):
        if self.mode != "learned":
            return self
        probabilities = probabilities.detach()
        targets = targets.detach()
        known = torch.isfinite(targets)
        # All-missing samples cannot identify weights; exclude them from fit.
        valid = torch.isfinite(probabilities)
        if available is not None:
            valid &= available[..., None].bool()
        known &= valid.any(1)
        if not known.any():
            return self
        optimizer = torch.optim.LBFGS(
            [self.weight_logits], max_iter=max_iter, line_search_fn="strong_wolfe"
        )

        def closure():
            optimizer.zero_grad()
            p = self(probabilities, available)[known].clamp(1e-7, 1 - 1e-7)
            loss = F.binary_cross_entropy(p, targets[known])
            loss.backward()
            return loss

        optimizer.step(closure)
        return self
