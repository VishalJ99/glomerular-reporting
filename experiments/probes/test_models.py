"""Synthetic CPU checks for editable models and train-only model selection."""

import json

import numpy as np
import pytest
import torch

from experiments.probes.models import (
    CumulativeOrdinalHead,
    FocalPool,
    GatedABMIL,
    LinearGatedRatio,
    LinearNoisyOR,
    interval_censored_nll,
    logistic_sum_model,
)


def test_noisy_or_reference_and_normalization():
    h = torch.tensor([[1.0, 2.0], [3.0, 1.0], [2.0, 2.0]])
    m = LinearNoisyOR(2, 2)
    p = m.classifier(h).sigmoid()
    torch.testing.assert_close(m(h), 1 - (1 - p).prod(0))
    m.normalize_by_bag_size = True
    torch.testing.assert_close(m(h), 1 - (1 - p).prod(0).pow(1 / len(h)))
    m.logistic_sum_inference = True
    torch.testing.assert_close(m.infer(h), logistic_sum_model(p))


@pytest.mark.parametrize("exact", [False, True])
def test_gated_ratio_mask_and_reference(exact):
    m = LinearGatedRatio(3, 2, exact_reference=exact)
    h = torch.randn(2, 4, 3, requires_grad=True)
    mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
    gate = m.gate(h).sigmoid()
    p = m.classifier(h * gate if exact else h).sigmoid()
    numerator = (p * (mask[..., None] if exact else gate * mask[..., None])).sum(1)
    expected = numerator / (gate * mask[..., None]).sum(1)
    if exact:
        expected = expected.clamp(0, 1)
    torch.testing.assert_close(m(h, mask), expected)
    torch.testing.assert_close(m(h, mask)[0], m(h[0, :2]))
    m(h, mask).sum().backward()
    assert torch.isfinite(h.grad).all()
    assert h.grad[~mask].eq(0).all()


@pytest.mark.parametrize(
    "model", [FocalPool(2, mixture=True), FocalPool(2, topk=0.5), GatedABMIL(2, 3), LinearNoisyOR(2, 2)]
)
def test_pool_padding_gradients(model):
    x = torch.randn(2, 4, 2, requires_grad=True)
    mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
    out = model(x, mask)
    torch.testing.assert_close(out[0], model(x[0, :2]))
    out.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad[~mask].eq(0).all()
    if isinstance(model, FocalPool) and model.topk is None:
        assert model.raw_tau.grad is not None and torch.isfinite(model.raw_tau.grad).all()
        assert model.mixture_logit.grad is not None


def test_reject_empty_bag():
    with pytest.raises(ValueError, match="at least one"):
        LinearNoisyOR(2)(torch.randn(1, 3, 2), torch.zeros(1, 3, dtype=torch.bool))


def test_interval_nll_exact_censored_and_masked():
    cp = torch.tensor([[0.8, 0.6, 0.3, 0.1]] * 4, requires_grad=True)
    lo, hi = torch.tensor([2.0, 1.0, 0.0, float("nan")]), torch.tensor([2.0, 3.0, 4.0, float("nan")])
    loss = interval_censored_nll(cp, lo, hi, "none")
    torch.testing.assert_close(loss, torch.tensor([-np.log(0.3), -np.log(0.7), 0, 0], dtype=torch.float32))
    interval_censored_nll(cp, lo, hi).backward()
    assert torch.isfinite(cp.grad).all()
    assert cp.grad[2:].eq(0).all()
    head = CumulativeOrdinalHead(3, 2)
    out = head(torch.randn(5, 3))
    assert out.shape == (5, 2, 4)
    assert (out[..., 1:] <= out[..., :-1]).all()


def test_pool_and_train_only_selection():
    from experiments.probes.train import (
        LogisticProbe,
        calibrate_thresholds,
        cumulative_targets,
        pool,
        ridge_fit_predict,
        select_logistic,
    )

    x = torch.tensor([[1.0, 2.0], [3.0, 6.0]])
    torch.testing.assert_close(pool(x, "mean_max"), torch.tensor([2.0, 4.0, 3.0, 6.0]))
    target = cumulative_targets(np.array([[1.0, 2.0, np.nan]]), np.array([[3.0, 2.0, np.nan]]))
    np.testing.assert_equal(target[0, 0], [1.0, np.nan, np.nan, 0.0])
    np.testing.assert_equal(target[0, 1], [1.0, 1.0, 0.0, 0.0])
    torch.manual_seed(3)
    x = torch.randn(40, 4)
    y = (x[:, :2] > 0).float()
    y[::3, 1] = float("nan")
    y = torch.cat([y, torch.ones(40, 1), torch.full((40, 1), float("nan"))], 1)
    config = {"C_grid": [0.01, 1.0], "max_iter": 40}
    outer, held, inner, val = np.arange(30), np.arange(30, 40), np.arange(20), np.arange(20, 30)
    p, t, c = select_logistic(x, y, inner, val, outer, held, config)
    altered = y.clone()
    altered[held] = 1 - altered[held]
    p2, t2, c2 = select_logistic(x, altered, inner, val, outer, held, config)
    torch.testing.assert_close(p, p2)
    np.testing.assert_equal(t, t2)
    assert c == c2
    assert torch.isfinite(p).all() and p.shape == (10, 4)
    assert ((p >= 0) & (p <= 1)).all()
    assert (p[:, 3] == 0.5).all()
    assert np.isfinite(calibrate_thresholds(np.full((5, 2), np.nan), np.full((5, 2), 0.5))).all()
    predicted = ridge_fit_predict(x[:30], x[:30, 0] * 2, x[30:], 0.01)
    assert torch.mean((predicted - x[30:, 0] * 2).square()) < 0.001


def test_feature_materialization_fusion_stains_filter(tmp_path, monkeypatch):
    import pandas as pd
    from experiments.probes.train import pooled_features

    table = pd.DataFrame(
        {
            "biopsy": ["a", "a", "b", "b"],
            "stain": ["H&E", "PAS", "H&E", "Jones"],
            "kept": [True] * 4,
            "score": [0.9, 0.8, 0.9, 0.1],
            "feature_row": [100, 101, 500, 501],
        }
    )
    table.to_parquet(tmp_path / "crops_dev.parquet")
    arrays = {}
    for name, data in [
        ("one.npy", [[1, 2], [3, 4], [5, 6], [7, 8]]),
        ("two.npy", [[10], [20], [30], [40]]),
    ]:
        np.save(tmp_path / name, np.array(data, np.float16))
        arrays[name] = str(tmp_path / name)
    map_file = tmp_path / "map.json"
    map_file.write_text(json.dumps(arrays))
    monkeypatch.setenv("PER657_FEATURE_MAP", str(map_file))
    config = {"readouts": [{"arrays": ["one.npy"]}, {"arrays": ["two.npy"]}], "pooling": "mean"}
    out = pooled_features(config, tmp_path, ["a", "b"], torch.device("cpu"))
    torch.testing.assert_close(out, torch.tensor([[2.0, 3.0, 1.0, 15.0, 1.0], [6.0, 7.0, 1.0, 35.0, 1.0]]))
    config.update({"stain_mode": "concat", "stains": ["H&E", "PAS", "Jones"], "score_min": 0.5})
    out = pooled_features(config, tmp_path, ["a", "b"], torch.device("cpu"))
    assert out.shape == (2, 15)
    torch.testing.assert_close(out[1, :9], torch.tensor([5.0, 6.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))


def test_tile_mean_per_crop(tmp_path, monkeypatch):
    import pandas as pd
    from experiments.probes.train import pooled_features

    table = pd.DataFrame(
        {
            "biopsy": ["a"] * 4,
            "stain": ["PAS"] * 4,
            "det_id": ["x", "y", "y", "y"],
            "feature_row": [22, 51, 52, 53],
        }
    )
    table.to_parquet(tmp_path / "tiles_dev.parquet")
    np.save(tmp_path / "tile.npy", np.array([[2.0], [8.0], [10.0], [12.0]], np.float16))
    m = tmp_path / "map.json"
    m.write_text(json.dumps({"tile.npy": str(tmp_path / "tile.npy")}))
    monkeypatch.setenv("PER657_FEATURE_MAP", str(m))
    out = pooled_features(
        {"readouts": [{"arrays": ["tile.npy"], "view": "tile"}], "pooling": "mean_max"},
        tmp_path,
        ["a"],
        torch.device("cpu"),
    )
    # Crop means are 2 and 10; mean over four individual tiles would be 8.
    torch.testing.assert_close(out, torch.tensor([[6.0, 10.0, 1.0]]))


def test_full_cv_shapes_native_anchors_and_lineage(tmp_path, monkeypatch):
    import pandas as pd
    import experiments.probes.train as module

    n = 40
    rng = np.random.default_rng(3)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    rows = [
        {
            "biopsy": f"b{i}",
            "fold": i % 5,
            "group": f"g{i}",
            "repeat_pair": None,
            "split": "train",
            "scanner": "Leica",
        }
        for i in range(n)
    ]
    (inputs / "dev_cv_5fold.json").write_text(json.dumps({"rows": rows}))
    pd.DataFrame(
        {
            "biopsy": [r["biopsy"] for r in rows],
            "stain": ["PAS"] * n,
            "det_id": np.arange(n),
            "feature_row": np.arange(n),
        }
    ).to_parquet(inputs / "crops_dev.parquet")
    embeddings = rng.normal(size=(n, 3)).astype(np.float32)
    np.save(inputs / "features.npy", embeddings)
    presence = (embeddings[:, :1] > 0).astype(float)
    lo = np.where(presence == 1, 2.0, 0.0)
    anchors = np.tile([0.4, 2.0, 2.0, 2.0, 0.5, 0.1], (n, 1))
    anchors[:, 4] = presence[:, 0]
    np.savez(inputs / "targets.npz", presence=presence, lo=lo, hi=lo, anchors=anchors)
    m = inputs / "map.json"
    m.write_text(json.dumps({"features.npy": str(inputs / "features.npy")}))
    monkeypatch.setenv("PER657_FEATURE_MAP", str(m))
    monkeypatch.setattr(module, "make_inner_val_split", lambda ix, _: (ix[:-8], ix[-8:]))
    config = {
        "readouts": [{"arrays": ["features.npy"], "view": "resize"}],
        "pooling": "mean",
        "device": "cpu",
        "C_grid": [0.1],
        "ridge_alphas": [1.0],
        "max_iter": 20,
    }
    module.train(config, inputs, tmp_path / "out")
    with np.load(tmp_path / "out" / "oof_preds.npz") as p:
        assert p["presence"].shape == (n, 1)
        assert p["thresholds"].shape == (n, 1)
        assert p["cumulative"].shape == (n, 1, 4)
        assert p["anchors"].shape == (n, 6)
        np.testing.assert_allclose(p["anchors"][:, 1:4], 2.0, atol=1e-5)
        assert (np.diff(p["cumulative"], axis=-1) <= 0).all()
    details = json.loads((tmp_path / "out" / "fit_details.json").read_text())
    for line in details["selection"]:
        assert set(line["inner_train_indices"]).isdisjoint(line["inner_val_indices"])
        assert set(line["heldout_indices"]).isdisjoint(line["outer_train_indices"])
        assert set(line["inner_train_indices"]) | set(line["inner_val_indices"]) == set(
            line["outer_train_indices"]
        )


@pytest.mark.parametrize('n_instances', [100, 500])
@pytest.mark.parametrize('target', [0., 1.])
def test_noisy_or_stable_loss_realistic_bags(n_instances, target):
    m = LinearNoisyOR(2)
    with torch.no_grad():
        m.classifier.weight.zero_()
        # Even positive bags saturate forward at 500 instances with this logit.
        m.classifier.bias.fill_(-2. if target else 0.)
    h = torch.ones(n_instances, 2)
    y = torch.tensor([target])
    loss = m.loss(h, y)
    assert torch.isfinite(loss)
    loss.backward()
    grad = m.classifier.bias.grad
    assert torch.isfinite(grad).all() and (grad.abs() > 0).all()
    assert (grad < 0).all() if target else (grad > 0).all()
    if target == 0:
        assert m(h).item() == 1.  # Ordinary BCE on this p cannot fit negatives.
        torch.testing.assert_close(loss, n_instances * torch.nn.functional.softplus(torch.tensor(0.)))
    else:
        log_complement = -n_instances * torch.nn.functional.softplus(torch.tensor(-2.))
        expected = -torch.log1p(-log_complement.exp())
        torch.testing.assert_close(loss, expected)


def test_noisy_or_loss_exact_and_masked():
    m = LinearNoisyOR(2, 2)
    h = torch.randn(2, 3, 2)
    y = torch.tensor([[0., 1.], [float('nan'), 0.]])
    observed = torch.isfinite(y)
    reference = torch.nn.functional.binary_cross_entropy(m(h)[observed], y[observed])
    torch.testing.assert_close(m.loss(h, y), reference)
    m.loss(h, y).backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())


@pytest.mark.parametrize('mode', ['mean', 'max', 'learned'])
def test_stain_late_fusion_missing_and_validation_fit(mode):
    from experiments.probes.models import StainLateFusion
    y = torch.tensor([[0.], [1.]] * 20)
    accurate = .1 + .8 * y
    reverse = 1 - accurate
    neutral = torch.full_like(y, .5)
    val_predictions = torch.stack([accurate, reverse, neutral], dim=1)
    fusion = StainLateFusion(mode, prior=.3)
    initial = torch.nn.functional.binary_cross_entropy(fusion(val_predictions), y)
    fusion.fit_validation(val_predictions, y)
    if mode == 'learned':
        fitted = torch.nn.functional.binary_cross_entropy(fusion(val_predictions), y)
        assert fitted < initial - .2
        assert fusion.weight_logits.softmax(0)[0] > .95
    # Inference has no targets or fitting operation. Missing H&E/PAS use Jones.
    query = torch.tensor([[[.2], [.8], [.6]], [[float('nan')]] * 3])
    available = torch.tensor([[False, False, True], [False, False, False]])
    torch.testing.assert_close(fusion(query, available), torch.tensor([[.6], [.3]]))
    before = fusion.weight_logits.detach().clone()
    fusion(query, available)
    torch.testing.assert_close(fusion.weight_logits, before)
    # Per-target missingness also works without a separate availability mask.
    query[0, :2] = float('nan')
    torch.testing.assert_close(fusion(query), torch.tensor([[.6], [.3]]))
