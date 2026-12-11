"""Offline protocol, numerical and locked-evaluator checks."""

import csv
import os
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import expit
from sklearn.metrics import f1_score

from experiments.probes.evaluate import evaluate_arrays

from .pooling import (FUSIONS, ONLY_STAINS, POOLS, SCORES, _pool, _summary_arrays,
                      calibrate_fold_thresholds, calibrate_thresholds, crop_probabilities,
                      pool_biopsies, score_oof, text_classes, validate_recipe)
from .prompts import (CONCH22, NEG_MODES, TEMPLATE_BANKS, TEXT_SOURCES, build_prompt_plan,
                      morphological_sentence, unique_prompts)
from .tree_distance import ancestor_sets, hierarchical_metrics, hop_distances, ontology_graph, rare_tail_metrics

KEYS = ["Glomerulosclerosis", "Global glomerulosclerosis", "Segmental glomerulosclerosis",
        "Glomerulitis (endocapillary hypercellularity)", "GBM duplication (double contours)",
        "Glomerular ischaemic change", "Mesangial matrix expansion",
        "Glomerular ischaemic change|severity|severe", "Segmental glomerulosclerosis|FSGS variant|cellular",
        "GBM duplication (double contours)|extent within a glomerulus|segmental",
        "Glomerulitis (endocapillary hypercellularity)|Banff g score|g1",
        "Mesangial matrix expansion|Banff mm score|mm1"]
LEGACY_COMBOS = list(product(
    TEXT_SOURCES,
    ("minimal", "conch22", "organ_prefix", "stain_aware"),
    ("normal", "without", "normal_and_without", "sibling"),
))


def make_ontology():
    names = KEYS[:7]
    attrs = {
        names[2]: ("FSGS variant", ("cellular", "tip")),
        names[4]: ("extent within a glomerulus", ("segmental", "global")),
        names[5]: ("severity", ("mild", "severe")),
        names[3]: ("Banff g score", ("g0", "g1", "g2", "g3")),
        names[6]: ("Banff mm score", ("mm0", "mm1", "mm2")),
    }
    lesions = []
    for name in names:
        attributes = []
        if name in attrs:
            field, values = attrs[name]
            attributes.append(dict(name=field, values=[dict(value=v, definition=f"Morphology for {v}.")
                                                       for v in values]))
        lesions.append(dict(name=name, attributes=attributes, synonyms=[{"name": name + " alias"}],
                            definition="A visible tuft change. It is the general lesion for a report that says X."))
    return {"lesions": lesions}


@pytest.fixture
def cohort():
    rng = np.random.default_rng(669)
    n, k = 50, len(KEYS)
    folds = np.arange(n) % 5
    rows = [dict(biopsy=f"synthetic-{i}", group=i, fold=int(folds[i]), split="train", scanner="Leica")
            for i in range(n)]
    schema = dict(keys=KEYS, n_lesions=7, primary=KEYS[1:5],
                  edges=[(KEYS[0], KEYS[1]), (KEYS[0], KEYS[2])],
                  regimes=["diffuse_pattern", "diffuse_pattern", "focal_entity", "focal_entity",
                           "proportion", "diffuse_pattern", "diffuse_pattern", *["focal_entity"] * (k - 7)])
    labels = (rng.random((n, k)) > 0.5).astype(float)
    labels[::10] = np.nan
    bins = rng.integers(0, 5, size=(n, k)).astype(float)
    maximum = np.array([1, 3, 3, 3, 1, 1])
    anchors = (rng.random((n, 6)) * (maximum + 1)).astype(int).astype(float)
    bi = np.repeat(np.arange(n), 5)
    stain = np.tile([0, 0, 1, 2, 2], n)
    stain[bi % 4 == 0] = 0
    images = rng.normal(size=(len(bi), 12)).astype(np.float32)
    detector = rng.random(len(bi))
    return dict(rows=rows, schema=schema, targets=dict(presence=labels, lo=bins, hi=bins, anchors=anchors),
                images=images, bi=bi, stain=stain, detector=detector, folds=folds)


def predict(data, config, **options):
    plan, _ = build_prompt_plan(make_ontology(), data["schema"], config)
    texts = unique_prompts(plan)
    embeddings = np.random.default_rng(123).normal(size=(len(texts), data["images"].shape[1])).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    return score_oof(data["images"], embeddings, texts, plan, data["schema"], data["bi"], data["stain"],
                     data["detector"], data["folds"], data["targets"]["presence"], config, 20, **options)


@pytest.mark.parametrize("source,bank,negative", list(product(TEXT_SOURCES, TEMPLATE_BANKS, NEG_MODES)))
def test_prompt_combinations(cohort, source, bank, negative):
    config = dict(text_source=source, template_bank=bank, neg_mode=negative, score_mode="sibling_softmax")
    plan, digest = build_prompt_plan(make_ontology(), cohort["schema"], config)
    assert (plan, digest) == build_prompt_plan(make_ontology(), cohort["schema"], config)
    assert len(digest) == 64
    assert plan["keys"] == KEYS
    stain_specific = bank in {"stain_aware", "stain_multi", "conch22_stain"}
    assert set(plan["stains"]) == ({"H&E", "PAS", "Jones"} if stain_specific else {"all"})
    template_count = {"minimal": 1, "conch22": 22, "organ_prefix": 4, "stain_aware": 1,
                      "stain_multi": 4, "conch22_stain": 22}[bank]
    for key, targets in plan["stains"].items():
        assert len(targets) == len(KEYS)
        assert all(target["positive"] and target["negative"] for target in targets)
        assert len(targets[0]["positive"]) == template_count * (1 + ("syn" in source) + ("def" in source))
        assert any("severe glomerular ischaemic change" in text for text in targets[7]["positive"])
        assert any("cellular segmental glomerulosclerosis" in text for text in targets[8]["positive"])
        assert any("segmental GBM duplication (double contours)" in text for text in targets[9]["positive"])
        assert any("Banff g1 score" in text for text in targets[10]["positive"])
        assert any("Banff mm1 score" in text for text in targets[11]["positive"])
        assert len(targets[10]["siblings"]) == 4
        assert ("without" in " ".join(targets[0]["negative"])) == ("without" in negative)
        assert not any("a report that says" in text for text in targets[0]["positive"])
        if key == "Jones":
            assert any("Jones silver" in text for text in targets[0]["positive"])








@pytest.mark.parametrize("source", ["name_synonyms", "name_syn_def"])
def test_clean_synonyms(source):
    excluded = [{"name": "Subtype alias", "implies": {"type": "specific"}}, "  ab  ", {"name": " g1 "}]
    kept = ["Scar", {"name": "General alias", "implies": {}}]
    ontology = {"lesions": [{"name": KEYS[0], "synonyms": excluded + kept}]}
    config = dict(text_source=source)
    prefix = "a kidney glomerulus showing "
    for clean, synonyms in ((False, excluded + kept), (True, kept)):
        plan, _ = build_prompt_plan(ontology, {"keys": KEYS[:1]}, config | {"clean_synonyms": clean})
        names = [KEYS[0], *(item["name"] if isinstance(item, dict) else item for item in synonyms)]
        assert plan["stains"]["all"][0]["positive"] == [prefix + name for name in names]


@pytest.mark.parametrize("flag", ["clean_synonyms", "balanced_text_groups"])
def test_prompt_plan_requires_boolean_flags(flag):
    with pytest.raises(ValueError, match=flag):
        build_prompt_plan(make_ontology(), {"keys": KEYS[:1]}, {flag: "false"})


@pytest.mark.parametrize("synonym_count", [1, 20])
@pytest.mark.parametrize("renorm", [False, True])
def test_balanced_text_groups(synonym_count, renorm):
    aliases = [f"Scar pattern {i}" for i in range(synonym_count)]
    lesion = {"name": KEYS[0], "synonyms": aliases + [aliases[0].upper(), KEYS[0].upper()],
              "definition": "A visible tuft change."}
    config = dict(text_source="name_syn_def", balanced_text_groups=True)
    plan, _ = build_prompt_plan({"lesions": [lesion]}, {"keys": KEYS[:1]}, config)
    target = plan["stains"]["all"][0]
    groups = target["positive_groups"]
    assert [len(group) for group in groups] == [1, synonym_count, 1]
    assert [text for group in groups for text in group] == target["positive"]
    texts = unique_prompts(plan)
    index = {text: i for i, text in enumerate(texts)}
    embeddings = np.empty((len(texts), 3))
    for vector, group in zip(np.eye(3), groups):
        embeddings[[index[text] for text in group]] = vector
    embeddings[index[target["negative"][0]]] = [1, 0, 0]
    prototypes = text_classes([target], embeddings, index, None, renorm)
    assert_allclose(prototypes.positive[0], np.ones(3) / (np.sqrt(3) if renorm else 3), rtol=1e-15)


def test_balanced_groups_reuse_flat_prompt_spelling_and_omit_missing_groups():
    phrase = KEYS[0]
    lesion = {"name": phrase, "synonyms": [f"{phrase.upper()}: A VISIBLE TUFT CHANGE"],
              "definition": "A visible tuft change."}
    plan, _ = build_prompt_plan({"lesions": [lesion]}, {"keys": KEYS[:2]},
                                dict(text_source="name_syn_def", balanced_text_groups=True))
    target, missing = plan["stains"]["all"]
    assert target["positive_groups"] == [[target["positive"][0]], [target["positive"][1]], [target["positive"][1]]]
    assert missing["positive_groups"] == [missing["positive"]]


@pytest.mark.parametrize("renorm", [False, True])
def test_expand_child_text_bottom_up(renorm):
    keys = ["root", "branch", "leaf 1", "leaf 2", "isolated"]
    edges = [("Glomerular abnormality", "root"), ("root", "branch"), ("root", "leaf 2"),
             {"parent": "branch", "child": "leaf 1"}, ("branch", "leaf 2")]
    targets = [dict(positive=[key], negative=["normal"], siblings=[["normal"]]) for key in keys]
    index = {text: i for i, text in enumerate(keys + ["normal"])}
    vectors = np.eye(len(index))
    plain = text_classes(targets, vectors, index, None, renorm)
    expanded = text_classes(targets, vectors, index, None, renorm, keys=keys, edges=edges, expand_children=True)
    branch = np.array([0, 0.5, 0.25, 0.25, 0, 0])
    root = np.array([0.5, 0.125, 0.0625, 0.3125, 0, 0])
    if renorm:
        branch = np.array([0, 1 / np.sqrt(2), 0.5, 0.5, 0, 0])
        root = (vectors[0] + (branch + vectors[3]) / np.sqrt(3)) / np.sqrt(2)
        assert_allclose(np.linalg.norm(expanded.positive, axis=1), 1)
    assert_allclose(expanded.positive[:2], [root, branch], rtol=1e-15)
    assert_array_equal(expanded.positive[2:], plain.positive[2:])
    assert_array_equal(expanded.negative, plain.negative)
    assert_array_equal(expanded.siblings, plain.siblings)
    assert expanded.sibling_columns == plain.sibling_columns

    with pytest.raises(ValueError, match="cycle"):
        text_classes(targets, vectors, index, None, renorm, keys=keys,
                     edges=edges + [("leaf 1", "root")], expand_children=True)


@pytest.mark.parametrize("stain,name", [("H&E", "H&E"), ("PAS", "PAS"), ("Jones", "Jones silver")])
def test_stain_multi_templates_and_negatives(stain, name):
    config = dict(template_bank="stain_multi", neg_mode="normal_and_without_matched")
    plan, _ = build_prompt_plan(make_ontology(), {"keys": KEYS[:1]}, config)
    target = plan["stains"][stain][0]
    assert target["positive"] == [
        f"{name}-stained kidney transplant biopsy, glomerulus, Glomerulosclerosis",
        f"a {name}-stained renal glomerulus showing Glomerulosclerosis",
        f"a {name}-stained photomicrograph of a kidney glomerulus showing Glomerulosclerosis",
        f"Glomerulosclerosis in a {name}-stained kidney glomerulus",
    ]
    assert target["negative"] == [
        f"{name}-stained kidney transplant biopsy, normal glomerulus",
        f"a {name}-stained normal renal glomerulus",
        f"a {name}-stained photomicrograph of a normal kidney glomerulus",
        f"normal histology in a {name}-stained kidney glomerulus",
        f"{name}-stained kidney transplant biopsy, glomerulus without glomerulosclerosis",
        f"a {name}-stained renal glomerulus without glomerulosclerosis",
        f"a {name}-stained photomicrograph of a kidney glomerulus without glomerulosclerosis",
        f"no glomerulosclerosis in a {name}-stained kidney glomerulus",
    ]


@pytest.mark.parametrize("prefix", [False, True])
def test_exact_conch_stain_templates_and_prefix(prefix):
    ontology, schema = make_ontology(), {"keys": KEYS[:1]}
    config = dict(template_bank="conch22_stain", conch_organ_prefix=prefix,
                  neg_mode="normal_and_without_matched")
    plan, _ = build_prompt_plan(ontology, schema, config)
    legacy, _ = build_prompt_plan(ontology, schema, config | {"template_bank": "conch22"})
    assert plan["stains"]["H&E"] == legacy["stains"]["all"]
    for stain, name in [("PAS", "PAS"), ("Jones", "Jones silver")]:
        templates = CONCH22[:16] + (
            f"a {name} stained image of CLASSNAME.",
            f"a {name} stained image showing CLASSNAME.",
            f"a {name} image showing CLASSNAME.",
            f"a {name} image of CLASSNAME.",
            f"CLASSNAME, {name} stain.",
            f"CLASSNAME, {name}.",
        )
        positive = "kidney glomerulus, Glomerulosclerosis" if prefix else "Glomerulosclerosis"
        normal = "kidney glomerulus, normal histology" if prefix else "a normal kidney glomerulus"
        absence = ("kidney glomerulus, no glomerulosclerosis" if prefix
                   else "a kidney glomerulus without glomerulosclerosis")
        target = plan["stains"][stain][0]
        assert target["positive"] == [template.replace("CLASSNAME", positive) for template in templates]
        assert target["negative"] == [
            template.replace("CLASSNAME", term) for term in (normal, absence) for template in templates
        ]
        assert all("H&E" not in text for text in target["positive"] + target["negative"])


@pytest.mark.parametrize("stain,name", [("H&E", "H&E"), ("PAS", "PAS"), ("Jones", "Jones silver")])
def test_stain_aware_matched_absence(stain, name):
    ontology, schema = make_ontology(), {"keys": KEYS[:1]}
    config = dict(template_bank="stain_aware", neg_mode="normal_and_without_matched")
    plan, _ = build_prompt_plan(ontology, schema, config)
    assert plan["stains"][stain][0]["negative"] == [
        f"a {name}-stained photomicrograph of a normal kidney glomerulus",
        f"a {name}-stained photomicrograph of a kidney glomerulus without glomerulosclerosis",
    ]


@pytest.mark.parametrize("bank", ["stain_aware", "stain_multi", "conch22_stain"])
def test_legacy_absence_in_stain_banks(bank):
    ontology, schema = make_ontology(), {"keys": KEYS[:1]}
    config = dict(template_bank=bank)
    normal, _ = build_prompt_plan(ontology, schema, config)
    without, _ = build_prompt_plan(ontology, schema, config | {"neg_mode": "without"})
    combined, _ = build_prompt_plan(ontology, schema, config | {"neg_mode": "normal_and_without"})
    for stain, name in [("H&E", "H&E"), ("PAS", "PAS"), ("Jones", "Jones silver")]:
        absence = [f"a {name}-stained kidney glomerulus without glomerulosclerosis"]
        assert without["stains"][stain][0]["negative"] == absence
        assert combined["stains"][stain][0]["negative"] == normal["stains"][stain][0]["negative"] + absence




def test_definition_cleanup():
    assert morphological_sentence("Recorded absent from X. A crescent of cells. Coding notes follow.") == "A crescent of cells"
    assert morphological_sentence("It is the general lesion for a report that says scar.") == ""


@pytest.mark.parametrize("mode", ["global", "per_stain"])
@pytest.mark.parametrize("pool_options", [
    {},
    dict(pool_space="logit", pool_mode="lse", extent_pool="lse", tau=1.5),
], ids=["prob", "logit"])
def test_fold_fits_exclude_held_embeddings_and_labels(cohort, mode, pool_options):
    config = dict(image_center=mode, stain_zscore=True, text_center=True, stain_fusion="late_zscore_mean",
                  template_bank="stain_aware", cumulative_mode="train_quantile", **pool_options)
    before, a = predict(cohort, config, return_audit=True, save_fold_train_presence=True)
    held = cohort["folds"] == 2
    changed = cohort["images"].copy()
    changed[held[cohort["bi"]]] *= -20
    altered = cohort["targets"]["presence"].copy()
    altered[held] = 1 - altered[held]
    after, b = predict(cohort | {"images": changed, "targets": cohort["targets"] | {"presence": altered}},
                       config, return_audit=True, save_fold_train_presence=True)
    assert_array_equal(a[2]["image_means"], b[2]["image_means"])
    fit_crops = ~held[cohort["bi"]]
    for stain in range(3):
        mask = fit_crops if mode == "global" else fit_crops & (cohort["stain"] == stain)
        assert_allclose(a[2]["image_means"][stain], cohort["images"][mask].mean(axis=0), atol=1e-7)
    assert_allclose(a[2]["crop_stats"], b[2]["crop_stats"], atol=0, rtol=0)
    assert_allclose(a[2]["late_stats"], b[2]["late_stats"], atol=0, rtol=0)
    assert_array_equal(before["thresholds_cv_cal"][held], after["thresholds_cv_cal"][held])
    assert_array_equal(before["fold_train_presence"][2], after["fold_train_presence"][2])
    assert not np.allclose(before["presence"][held], after["presence"][held])
    assert_array_equal(before["thresholds_pure_zs"], 0.5)
    assert_array_equal(before["thresholds_pure_zs"], after["thresholds_pure_zs"])


def test_balanced_recipes_preserve_fold_isolation_and_share_prompt_cache(cohort):
    z52 = {
        "encoder": "conchz",
        "text_source": "name_syn_def",
        "clean_synonyms": True,
        "balanced_text_groups": True,
        "template_bank": "stain_aware",
        "neg_mode": "normal",
        "image_center": "none",
        "stain_zscore": True,
        "score_mode": "softmax2",
        "temperature": "model",
        "pool_mode": "lse",
        "extent_pool": "lse",
        "tau": 8.0,
        "stain_fusion": "joint",
        "tree_mode": "raw",
        "cumulative_mode": "power",
    }
    z55 = {**z52, "expand_children": True}
    ontology, schema = make_ontology(), cohort["schema"]
    assert build_prompt_plan(ontology, schema, z52) == build_prompt_plan(ontology, schema, z55)

    held = cohort["folds"] == 2
    images = cohort["images"].copy()
    images[held[cohort["bi"]]] *= -20
    labels = cohort["targets"]["presence"].copy()
    labels[held] = 1 - labels[held]
    altered = cohort | {"images": images, "targets": cohort["targets"] | {"presence": labels}}
    predictions = []
    for config in (z52, z55):
        options = dict(return_audit=True, save_fold_train_presence=True)
        before, a = predict(cohort, config, **options)
        after, b = predict(altered, config, **options)
        assert_array_equal(a[2]["crop_stats"], b[2]["crop_stats"])
        assert_array_equal(before["thresholds_cv_cal"][held], after["thresholds_cv_cal"][held])
        assert_array_equal(before["fold_train_presence"][2], after["fold_train_presence"][2])
        assert_array_equal(after["thresholds_pure_zs"], 0.5)
        assert not np.allclose(before["presence"][held], after["presence"][held])
        predictions.append(before)
    for field in ("presence", "cumulative"):
        flat, expanded = (prediction[field] for prediction in predictions)
        assert not np.allclose(flat[:, 0], expanded[:, 0])
        assert_array_equal(flat[:, 1:], expanded[:, 1:])


def test_calibration_maximizes_f1_and_masks_unknowns():
    p = np.array([[0.6], [0.55], [0.4], [0.25], [0.99]])
    y = np.array([[1.0], [0.0], [1.0], [0.0], [np.nan]])
    assert_array_equal(calibrate_thresholds(p, y), [0.4])
    assert_array_equal(calibrate_thresholds(p, np.zeros_like(y)), [0.5])
    assert_array_equal(calibrate_thresholds(np.array([[0.1], [0.2], [0.01]]),
                                           np.array([[1.0], [1.0], [np.nan]])), [0.1])




@pytest.mark.parametrize("mode,expected", [
    ("mean", 0.45), ("max", 0.8), ("topj", 0.8), ("topp", 0.8),
    ("lse", np.log((np.exp(0.1) + np.exp(0.8)) / 2)),
    ("noisyor", 1 - np.sqrt(0.9 * 0.2)),
])
def test_pooling_math(mode, expected):
    config = dict(topj=1, topp=0.5, tau=1)
    assert_allclose(_pool(np.array([[0.1], [0.8]]), mode, config), [expected])


def test_power_cumulative_preserves_extent_order():
    extent = np.array([[0.0], [0.125], [0.375], [0.625], [0.875], [1.0]])
    schema = dict(keys=["lesion"], edges=[])
    _, cumulative, _ = _summary_arrays(extent, extent, None, None, schema, {"cumulative_mode": "power"})
    assert_array_equal(cumulative, np.stack([extent, extent**2, extent**3, extent**4], axis=-1))
    assert np.all((0 <= cumulative) & (cumulative <= 1))
    assert np.all(np.diff(cumulative, axis=-1) <= 0)
    assert np.all(np.diff(cumulative[1:-1], axis=0) > 0)


@pytest.mark.parametrize("detector", [None, [1, 3, 0], [2, 2, 2], [0, 0, 0]])
@pytest.mark.parametrize("mode", ["mean", "lse", "clinical_routed"])
def test_extent_lse_and_presence_routing(detector, mode):
    values = np.array([[0.1, 0.3], [0.4, 0.2], [0.9, 0.95]], dtype=np.float32)
    weights = np.array(detector) if detector is not None else None
    effective = weights if weights is not None and weights.any() else None
    groups = [np.arange(len(values))]
    schema = dict(regimes=["diffuse_pattern", "focal_entity"])
    config = dict(pool_mode=mode, extent_pool="lse", focal_pool="lse", det_weight=weights is not None, tau=8)
    (presence, extent, _), _ = pool_biopsies(values, weights, groups, [], [True], schema, config)
    exponentiated = np.exp(8 * values.astype(np.float64))
    expected_lse = np.log(np.average(exponentiated, axis=0, weights=effective)) / 8
    assert_allclose(extent[0], expected_lse)
    if mode == "mean":
        assert_allclose(presence[0], values.mean(axis=0))
    elif mode == "lse":
        assert_array_equal(presence, extent)
    else:
        diffuse_mean = np.average(values[:, 0], weights=effective)
        focal_lse = np.log(exponentiated[:, 1].mean()) / 8
        assert_allclose(presence[0], [diffuse_mean, focal_lse])
    if detector == [2, 2, 2]:
        assert_allclose(extent[0], _pool(values, "lse", config))


@pytest.mark.parametrize("options,expected_presence", [
    (dict(pool_mode="lse"), 0.8307188749313354),
    (dict(pool_mode="clinical_routed", focal_pool="mean"), 0.5),
    (dict(pool_mode="lse", extent_pool="lse"), 0.8712429404258728),
], ids=["legacy-lse", "legacy-clinical-focal-mean", "weighted-lse-extent"])
def test_detector_weights_with_legacy_and_explicit_extent_pooling(options, expected_presence):
    values = np.array([[0.1], [0.9]], dtype=np.float32)
    weights = np.array([1, 3], dtype=np.float32)
    config = dict(det_weight=True, **options)
    (presence, extent, _), _ = pool_biopsies(
        values, weights, [np.arange(len(values))], [], [True], dict(regimes=["focal_entity"]), config
    )

    assert_array_equal(presence, np.array([[expected_presence]], dtype=np.float32))
    if "extent_pool" in options:
        assert_array_equal(extent, presence)
    else:
        assert_array_equal(extent[0], np.average(values, axis=0, weights=weights))


@pytest.mark.parametrize("fusion", ["joint", "late_mean", "late_zscore_mean", "late_max", "only_PAS"])
def test_logit_lse_precedes_sigmoid_and_stain_fusion(fusion):
    z = np.array([-1, 1, -3, 0, -2, -1, 1, -2, -4, -1, 1, -4], dtype=np.float32)
    bi = np.array([0, 1, 2, 2, 3, 0, 1, 2, 2, 0, 1, 2])
    st = np.repeat(np.arange(3), [5, 4, 3])
    means, stds = np.array([10, -6, 1]), np.array([2, 4, 0.5])
    logits = (z * stds[st] + means[st])[:, None]
    train = np.arange(4 if fusion == "joint" else 5) < 2
    by_stain = [np.flatnonzero(st == stain) for stain in range(3)]
    groups = [np.flatnonzero(bi == i) for i in range(len(train))]
    stain_groups = [[ix[st[ix] == stain] for ix in groups] for stain in range(3)]
    config = dict(pool_space="logit", stain_zscore=True, stain_fusion=fusion, pool_mode="lse",
                  extent_pool="lse", tau=1.5, banff_rule_attrs=True)
    scores, crop_stats = crop_probabilities(logits, by_stain, train[bi], config)
    assert scores.dtype == np.float32
    assert_array_equal(scores[:, 0], z)
    assert_array_equal(np.asarray(crop_stats)[:, :, 0], np.column_stack((means, stds)))
    (presence, extent, fraction), _ = pool_biopsies(
        scores, None, groups, stain_groups, train, dict(regimes=["diffuse_pattern"]), config
    )

    def lse(values):
        return np.log(np.exp(1.5 * np.asarray(values)).mean()) / 1.5

    stain_lse = [lse([-3, 0]), lse([-2, -4]), -4]
    expected, expected_fraction = {
        "joint": ([lse([-3, 0, -2, -4, -4]), -2], 0.2),
        "late_mean": ([np.mean(stain_lse), -2, 0], 1 / 6),
        "late_zscore_mean": ([np.mean(stain_lse), -2, 0], 1 / 6),
        "late_max": ([max(stain_lse), -2, 0], 0.5),
        "only_PAS": ([stain_lse[1], 0, 0], 0),
    }[fusion]
    for pooled in (presence, extent):
        assert pooled.dtype == np.float32
        assert_allclose(pooled[:, 0], expit([-1, 1, *expected]), rtol=1e-6)
    assert_allclose(fraction[2, 0], expected_fraction)
    if fusion == "only_PAS":
        assert_array_equal(fraction[3:], 0.5)


def test_logit_pooling_without_stain_zscore_uses_raw_logits():
    logits = np.array([[-2.0], [1.0]], dtype=np.float32)
    scores, stats = crop_probabilities(logits, [], None, {"pool_space": "logit"})
    assert scores is logits
    assert stats == []


@pytest.mark.parametrize("options,match", [
    (dict(score_mode="cos_pos"), "cos_pos"),
    (dict(pool_mode="noisyor"), "noisyor"),
    (dict(extent_pool="noisyor"), "noisyor"),
    (dict(pool_mode="clinical_routed", focal_pool="noisyor"), "noisyor"),
    (dict(extent_pool="clinical_routed"), "extent_pool"),
    (dict(cumulative_mode="other"), "cumulative_mode"),
    (dict(pool_space="other"), "pool_space"),
])
def test_pooling_recipe_rejects_invalid_options(options, match):
    with pytest.raises(ValueError, match=match):
        validate_recipe({"pool_space": "logit"} | options)


@pytest.mark.parametrize("flag", ["clean_synonyms", "balanced_text_groups", "expand_children"])
@pytest.mark.parametrize("value", [1, "false", None])
def test_pooling_recipe_requires_boolean_flags(flag, value):
    with pytest.raises(ValueError, match=flag):
        validate_recipe({flag: value})


def test_implicit_pooling_defaults_match_explicit_defaults(cohort):
    implicit = predict(cohort, {})
    explicit = predict(cohort, dict(cumulative_mode="linear", extent_pool="mean", pool_space="prob",
                                    clean_synonyms=False, balanced_text_groups=False, expand_children=False))
    for field in implicit:
        assert_array_equal(implicit[field], explicit[field])


@pytest.mark.parametrize("pool,fusion", list(product(POOLS, FUSIONS)))
def test_pooling_and_stain_fusion(cohort, pool, fusion):
    out = predict(cohort, dict(pool_mode=pool, stain_fusion=fusion))
    assert out["presence"].shape == (50, len(KEYS))
    assert np.isfinite(out["presence"]).all()
    if fusion in {"only_PAS", "only_Jones"}:
        assert_array_equal(out["presence"][np.arange(50) % 4 == 0], 0.5)


@pytest.mark.parametrize("fusion", ONLY_STAINS)
@pytest.mark.parametrize("mode", ["none", "global", "per_stain"])
def test_single_stain_excludes_other_stains_before_centering(cohort, fusion, mode):
    config = dict(stain_fusion=fusion, image_center=mode, biopsy_center=True, text_center=True,
                  stain_zscore=True, template_bank="stain_aware", cumulative_mode="train_quantile")
    before = predict(cohort, config)
    images = cohort["images"].copy()
    images[cohort["stain"] != ONLY_STAINS[fusion]] *= -20
    after = predict(cohort | {"images": images}, config)
    for field in before:
        assert_array_equal(before[field], after[field])


def test_clinical_routing(cohort):
    routed = predict(cohort, dict(pool_mode="clinical_routed", focal_pool="max"))
    mean = predict(cohort, dict(pool_mode="mean"))
    max_values = predict(cohort, dict(pool_mode="max"))
    focal = np.asarray(cohort["schema"]["regimes"]) == "focal_entity"
    assert_allclose(routed["presence"][:, focal], max_values["presence"][:, focal])
    assert_allclose(routed["presence"][:, ~focal], mean["presence"][:, ~focal])






def test_dag_hops_and_hierarchical_f1():
    keys = ["Parent A", "First child", "Second child", "Parent B", "Other"]
    schema = dict(keys=keys, n_lesions=len(keys),
                  edges=[(keys[0], keys[1]), (keys[0], keys[2]), (keys[3], keys[2]), (keys[3], keys[4])])
    graph = ontology_graph(schema)
    hops = hop_distances(graph)
    assert hops[keys[1]][keys[2]] == 2 < hops[keys[1]][keys[4]] == 4
    assert hops[keys[2]][keys[4]] == 2
    assert ancestor_sets(graph)[keys[2]] == {keys[0], keys[2], keys[3]}
    y = np.zeros((62, len(keys)))
    y[:21, 1] = 1
    y[21:42, 2] = 1
    y[42:, 4] = 1
    p = y.copy()
    p[0, [1, 2]] = [0, 1]
    p[5, [1, 4]] = [0, 1]
    result = hierarchical_metrics(schema, y, p, 0.5)
    assert result == hierarchical_metrics(schema, y, p, 0.5)
    assert result["hier_f1_micro"] >= f1_score(y.ravel(), p.ravel())
    assert result["mean_sym_hop"] == 3
    assert result["random_n_hops"] > 0


def test_rare_tail():
    y = np.zeros((40, 3))
    y[:5, 0] = 1
    y[:4, 1] = 1
    y[:20, 2] = 1
    schema = dict(n_lesions=3, keys=["rare", "too rare", "supported"])
    result = rare_tail_metrics(schema, y, y)
    assert result["n_rare_lesions"] == 1
    assert result["rare_tail_auroc"] == result["rare_tail_auprc"] == 1
