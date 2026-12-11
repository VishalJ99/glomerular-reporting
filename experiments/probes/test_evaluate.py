"""Synthetic-only regression tests for the locked PER-657 evaluator."""

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("probe_evaluate", Path(__file__).with_name("evaluate.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


@pytest.fixture
def cohort():
    n = 100
    keys = [
        "Glomerular sclerosis",
        "Glomerular ischaemic change",
        "Mesangial matrix expansion",
        "Glomerulitis",
        "Glomerular sclerosis|extent|global",
        "Glomerular sclerosis|extent|segmental",
        "Glomerular ischaemic change|severity|severe",
        "Glomerular ischaemic change|severity|mild",
        "Mesangial matrix expansion|severity|moderate",
        "Mesangial matrix expansion|severity|mild",
        "Mesangial matrix expansion|pattern|nodular",
        "Glomerulitis|capillary luminal occlusion|complete occlusion",
    ]
    k = len(keys)
    bins = np.arange(n) % 5
    y = np.tile((bins > 0).astype(float)[:, None], (1, k))
    # Alternating explicitly stated opposing values, both restricted to lesion-present.
    for pos, neg in [(6, 7), (8, 9)]:
        y[:, pos] = np.where(bins > 0, np.arange(n) % 2, np.nan)
        y[:, neg] = np.where(bins > 0, 1 - np.arange(n) % 2, np.nan)
    lo = np.tile(bins[:, None].astype(float), (1, k))
    cumulative = (bins[:, None, None] >= np.arange(1, 5)[None, None, :]).astype(float)
    cumulative = np.repeat(cumulative, k, axis=1)
    anchors = np.column_stack([bins / 4, bins % 4, bins % 4, bins % 4, bins > 0, bins / 4]).astype(float)
    rows = [
        dict(
            biopsy=f"synthetic{i}",
            fold=i % 5,
            group=f"group{i}",
            scanner="Leica" if i % 2 else "Philips",
            repeat_pair=None,
            split="train",
        )
        for i in range(n)
    ]
    schema = dict(
        keys=keys,
        n_lesions=4,
        primary=keys[:4],
        regimes=["diffuse_pattern"] * 3 + ["focal_entity"] * 9,
        edges=[dict(parent=keys[0], child=keys[4])],
    )
    targets = dict(presence=y, lo=lo, hi=lo.copy(), anchors=anchors)
    predictions = dict(
        presence=np.where(np.isfinite(y), y * 0.8 + 0.1, 0.5),
        thresholds=np.full((n, k), 0.5),
        cumulative=cumulative,
        anchors=anchors.copy(),
    )
    meta = dict(biopsy=[r["biopsy"] for r in rows], fold=[r["fold"] for r in rows])
    splits = {r["biopsy"]: "train" for r in rows}
    splits["synthetic_locked_test"] = "test"
    return rows, schema, targets, predictions, meta, splits


def test_perfect_metrics_and_serialization(cohort):
    result = ev.evaluate_arrays(*cohort)
    assert result["summary"]["score"] == pytest.approx(1)
    for key in [
        "lesion_f1_tree",
        "lesion_auroc_9",
        "cond_attr_auroc",
        "prop_within_present_auroc",
        "prop_exact_qwk",
        "fsgs_auroc",
    ]:
        assert result["summary"][key] == pytest.approx(1)
    assert result["proportions"][0]["range_accuracy"] == 1
    assert result["anchors"][0]["mae"] == 0
    assert result["anchors"][1]["qwk"] == 1
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("field", ["group", "patient_group", "repeat_pair"])
def test_group_leakage(cohort, field):
    cohort[0][0][field] = "shared"
    cohort[0][1][field] = "shared"
    with pytest.raises(ValueError, match="leaks"):
        ev.evaluate_arrays(*cohort)


def test_test_exclusion_and_order(cohort):
    bad = copy.deepcopy(cohort)
    bad[5]["synthetic0"] = "test"
    with pytest.raises(ValueError, match="TEST"):
        ev.evaluate_arrays(*bad)
    bad = copy.deepcopy(cohort)
    bad[4]["biopsy"].reverse()
    with pytest.raises(ValueError, match="order"):
        ev.evaluate_arrays(*bad)


@pytest.mark.parametrize("key", ["presence", "thresholds", "cumulative", "anchors"])
def test_finite_prediction_enforcement(cohort, key):
    cohort[3][key].flat[0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        ev.evaluate_arrays(*cohort)


def test_cumulative_monotonicity(cohort):
    cohort[3]["cumulative"][0, 0] = [0.1, 0.2, 0.0, 0.0]
    with pytest.raises(ValueError, match="non-increasing"):
        ev.evaluate_arrays(*cohort)


def test_interval_masking_and_expected_bin(cohort):
    cohort[2]["lo"][0, 0], cohort[2]["hi"][0, 0] = 1, 3
    cohort[2]["lo"][1, 0], cohort[2]["hi"][1, 0] = 0, 4
    cohort[3]["cumulative"][0, 0] = [1, 1, 0.4, 0]
    result = ev.evaluate_arrays(*cohort)["proportions"][0]
    assert result["ge_2"]["n"] == 98  # spanning intervals never become negatives
    assert result["exact_n"] == 98
    assert result["range_n"] == 99
    assert result["range_accuracy"] == 1
    assert result["within_present"]["n"] == 79


def test_conditional_stated_labels_only(cohort):
    # In contrast tasks a missing counterpart never becomes the negative class.
    cohort[2]["presence"][1, 6:8] = np.nan
    # Parent absent masks otherwise perfectly known attribute.
    cohort[2]["presence"][2, 1] = 0
    conditional = ev.evaluate_arrays(*cohort)["conditional_attributes"]
    assert conditional[2]["n"] == 78
    assert conditional[2]["auroc"] == 1
    # Explicit binary attributes retain unknown masks inside parent-present.
    cohort[2]["presence"][3, 4] = np.nan
    assert ev.evaluate_arrays(*cohort)["conditional_attributes"][0]["n"] == 79


def test_tree_transitive_and_cycle():
    p = np.array([[0.1, 0.2, 0.9]])
    assert ev.tree_probabilities(p, ["a", "b", "c"], [("a", "b"), ("b", "c")]).tolist() == [[0.9, 0.9, 0.9]]
    assert p.tolist() == [[0.1, 0.2, 0.9]]
    with pytest.raises(ValueError, match="cycle"):
        ev.tree_probabilities(p, ["a", "b", "c"], [("a", "b"), ("b", "a")])


def test_no_silent_composite_renormalization(cohort):
    cohort[2]["anchors"][:, 0] = np.nan
    result = ev.evaluate_arrays(*cohort)
    assert result["summary"]["banff_anchor_score"] is None
    assert result["summary"]["score"] is None
    json.dumps(result, allow_nan=False)


def test_repeat_and_subset(cohort):
    rows = cohort[0]
    rows[0].update(repeat_pair="repeat", scanner="Leica")
    rows[5].update(repeat_pair="repeat", scanner="Philips")
    result = ev.evaluate_arrays(*cohort)
    assert result["repeat_consistency"]["n_pairs"] == 1
    assert result["repeat_consistency"]["presence"][0]["probability_mae"] == 0
    mask = np.arange(100) < 10
    subset = ev.evaluate_arrays(*cohort, subset=mask)
    assert subset["denominators"]["biopsies"] == 10
    assert subset["denominators"]["supported_lesions"] == 4  # cohort-locked support
    # Validate full cohort before subsetting: a hidden leaked test still fails.
    cohort[5]["synthetic99"] = "test"
    with pytest.raises(ValueError, match="TEST"):
        ev.evaluate_arrays(*cohort, subset=mask)


def test_native_anchor_range(cohort):
    cohort[3]["anchors"][0, 1] = 3.5
    with pytest.raises(ValueError, match="native range"):
        ev.evaluate_arrays(*cohort)


def test_tree_f1_uses_supplied_thresholds(cohort):
    cohort[3]["presence"][1, 0] = 0.1
    result = ev.evaluate_arrays(*cohort)
    assert result["presence"][0]["f1"] < 1
    assert result["presence"][0]["tree_f1"] == 1
    # Threshold is supplied, never optimized by evaluation.
    cohort[3]["thresholds"][:, 0] = 0.95
    result = ev.evaluate_arrays(*cohort)
    assert result["presence"][0]["tree_f1"] == 0


def test_missing_ontology_intermediate_is_rejected():
    with pytest.raises(ValueError, match="parent missing"):
        ev.tree_probabilities(np.zeros((2, 1)), ["a"], [("missing", "a")])


def test_malformed_targets_and_prediction_shape(cohort):
    bad = copy.deepcopy(cohort)
    bad[2]["hi"][0, 0] = -1
    with pytest.raises(ValueError, match="interval"):
        ev.evaluate_arrays(*bad)
    bad = copy.deepcopy(cohort)
    bad[3]["presence"] = bad[3]["presence"][:-1]
    with pytest.raises(ValueError, match="OOF presence"):
        ev.evaluate_arrays(*bad)


def test_single_class_subset_and_empty_subset(cohort):
    mask = np.arange(100) % 5 == 0
    result = ev.evaluate_arrays(*cohort, subset=mask)
    assert result["summary"]["score"] is None
    assert result["presence"][0]["auroc"] is None
    assert result["presence"][0]["n"] == 20
    empty = ev.evaluate_arrays(*cohort, subset=np.zeros(100, dtype=bool))
    assert empty["summary"]["score"] is None
    json.dumps(empty, allow_nan=False)
