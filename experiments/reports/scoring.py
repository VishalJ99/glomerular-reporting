import argparse

from collections import Counter, defaultdict

from concurrent.futures import ThreadPoolExecutor, as_completed

import json

import math

from pathlib import Path

import random

import re

import sys
from .labels import BINS, bin_range, label_records

ROOT_LESION = "Glomerular abnormality"

SIZE_WORDS = {
    word: name for name, words in {
        "Few": "few, a few, occasional, rare, single, isolated, very focal, a couple, very focally",
        "Some": "some, several, focal, scattered, frequent",
        "Many": "many, most, numerous, diffuse, majority, more than half, >50%",
        "All": "all, every, each",
    }.items() for word in words.split(", ")
}

RATIO_METRICS = (
    "samples_hf1_nonroot74", "samples_hf1_all75", "samples_hf1_sup28",
    "hier_finding_f1_all75", "hier_finding_f1_nonroot74", "attr_micro_f1_scored23",
    "attr_micro_f1_all", "attr_value_agreement", "prop_agreement_informative",
    "prop_agreement_all_gt_pos", "prop_agreement_matched_pos", "prop_coverage",
    "unplaced_report_rate", "unplaced_mean_per_report", "off_scale_rate", "clean_fp_rate",
    "bleu4_sent_mean", "rouge_l_f1",
)

def size_bin(size, root_size=None):
    """Map a group size to a single bin or inclusive range."""
    word = " ".join(str(size).lower().strip(" .,").split())
    if word in SIZE_WORDS:
        return SIZE_WORDS[word]
    bounds = re.split(r"\s+to\s+|\s*[-–]\s*", word)
    if len(bounds) == 2 and all(bound in SIZE_WORDS for bound in bounds):
        bins = [SIZE_WORDS[bound] for bound in bounds]
        if bin_range(bins) is not None:
            return bins
    if word.isdecimal() and str(root_size).isdecimal():
        count, total = int(word), int(root_size)
        if 0 < count <= total:
            if count == total:
                return "All"
            if 4 * count <= total:
                return "Few"
            return "Some" if 2 * count < total else "Many"

def assign_proportions(findings, grouped):
    groups = {g["id"]: g for g in grouped["groups"]}
    root_size = next((g["size"] for g in groups.values() if g["counted_in"] is None), None)
    placements = {f["finding"]: f["group"] for f in grouped["findings"]}
    for i, finding in enumerate(findings, 1):
        group = groups.get(placements.get(f"D{i}"))
        if finding["presence"] == "present" and group:
            amount = size_bin(group["size"], root_size)
            if amount is not None:
                finding["glomeruli_affected"] = amount

def upward_closure(present, ancestors):
    return present | {parent for lesion in present for parent in ancestors[lesion]}

def f1_counts(gold, predicted):
    return 2 * len(gold & predicted), len(gold) + len(predicted)

def sample_f1(gold, predicted):
    num, den = f1_counts(gold, predicted)
    return float(num / den) if den else 1.0

def ratio(num, den):
    return float(num / den) if den else None

def text_tokens(text):
    return re.findall(r"\w+|[^\w\s]", text.lower())

def bleu_counts(pred, gold):
    counts = [len(pred), len(gold)]
    for n in range(1, 5):
        pred_ngrams = Counter(zip(*(pred[offset:] for offset in range(n))))
        gold_ngrams = Counter(zip(*(gold[offset:] for offset in range(n))))
        counts.extend((sum((pred_ngrams & gold_ngrams).values()), sum(pred_ngrams.values())))
    return counts

def bleu4(counts):
    """Clipped BLEU with effective order and add-one smoothing for zero higher-order matches."""
    pred_len, ref_len = counts[:2]
    if not counts[2]:
        return 0.0
    logs = [
        math.log(matches / total if matches else 1 / (total + 1))
        for matches, total in zip(counts[2::2], counts[3::2]) if total
    ]
    return math.exp(min(0, 1 - ref_len / pred_len) + sum(logs) / len(logs))

def rouge_l_f1(pred, gold):
    previous = [0] * (len(gold) + 1)
    for token in pred:
        current = [0]
        for i, word in enumerate(gold):
            current.append(previous[i] + 1 if token == word else max(current[-1], previous[i + 1]))
        previous = current
    return ratio(2 * previous[-1], len(pred) + len(gold))

def case_statistics(case, mapped, labels, support, ancestors, reference=None):
    """Keep only additive statistics for scoring and future paired comparisons."""
    gold = label_records(labels)
    direct = {f["lesion"] for f in mapped["out"]["findings"] if f["presence"] == "present"}
    closed = upward_closure(direct, ancestors)
    truth = gold.keys()
    gt_attrs = {f"{lesion}|{attr}|{value}" for lesion, record in gold.items() for attr, value in record["attributes"]}
    pred_attrs, props = set(), defaultdict(list)
    kept = 0
    for f in mapped["out"]["findings"]:
        kept += len(f["attributes"])
        if f["presence"] != "present":
            continue
        lesion = f["lesion"]
        pred_attrs.update(f"{lesion}|{a['attribute']}|{a['value']}" for a in f["attributes"])
        amount = bin_range(f.get("glomeruli_affected"))
        if amount is not None:
            props[lesion].append(amount)
    matched_attrs = {lesion for lesion in truth & closed if gold[lesion]["attributes"]}
    values_gt = {key for key in gt_attrs if key.split("|", 1)[0] in matched_attrs}
    values_pred = {key for key in pred_attrs if key.split("|", 1)[0] in matched_attrs}

    informative = inform_hit = valid = hit = recovered = 0
    for lesion in truth & support["lesions"]:
        expected = bin_range(gold[lesion]["amount"])
        if expected is None:
            continue
        valid += 1
        found = props.get(lesion)
        agree = bool(found and all(expected[0] <= lo <= hi <= expected[1] for lo, hi in found))
        hit += agree
        if expected != (0, len(BINS) - 1):
            informative += 1
            inform_hit += agree
            recovered += bool(found)

    unplaced, off_scale = len(mapped["out"]["unplaced"]), len(mapped.get("off_scale", []))
    clean = not (truth & support["lesions"])
    counts = {
        "samples_hf1_nonroot74": (sample_f1(truth - {ROOT_LESION}, closed - {ROOT_LESION}), 1),
        "samples_hf1_all75": (sample_f1(truth, closed), 1),
        "samples_hf1_sup28": (sample_f1(truth & support["lesions"], closed & support["lesions"]), 1),
        "hier_finding_f1_all75": f1_counts(truth, closed),
        "hier_finding_f1_nonroot74": f1_counts(truth - {ROOT_LESION}, closed - {ROOT_LESION}),
        "attr_micro_f1_scored23": f1_counts(gt_attrs & support["attributes"], pred_attrs & support["attributes"]),
        "attr_micro_f1_all": f1_counts(gt_attrs, pred_attrs),
        "attr_value_agreement": f1_counts(values_gt, values_pred),
        "prop_agreement_informative": (inform_hit, informative),
        "prop_agreement_all_gt_pos": (hit, valid),
        "prop_agreement_matched_pos": (inform_hit, recovered),
        "prop_coverage": (recovered, informative),
        "unplaced_report_rate": (bool(unplaced), 1),
        "unplaced_mean_per_report": (unplaced, 1),
        "off_scale_rate": (off_scale, kept + off_scale),
        "clean_fp_rate": (clean and bool(closed & support["lesions"]), clean),
    }
    bleu = None
    if reference is not None:
        pred_words, ref_words = text_tokens(case["generated_text"]), text_tokens(reference)
        bleu = bleu_counts(pred_words, ref_words)
        counts["bleu4_sent_mean"] = (bleu4(bleu), 1)
        rouge = rouge_l_f1(pred_words, ref_words)
        if rouge is not None:
            counts["rouge_l_f1"] = (rouge, 1)

    return {
        "case_id": case["case_id"], "has_crops": case["has_crops"],
        "lesions": {name: [int(name in truth and name in closed), int(name not in truth and name in closed),
                          int(name in truth and name not in closed)] for name in sorted(truth | closed)},
        "counts": counts, "bleu_counts": bleu,
    }

def finding_f1(totals):
    tp, fp, fn = totals.T
    den = 2 * tp + fp + fn
    positive = tp + fn > 0
    micro = ratio(2 * tp.sum(), den.sum())
    macro = float((2 * tp[positive] / den[positive]).mean()) if positive.any() else None
    return micro, macro

def patient_weights(rows, groups, draws=1000, seed=42):
    """One row for the point estimate, then shared multiplicities for linked patients."""
    import numpy as np

    group_index, columns = {}, []
    for row in rows:
        group = groups[row["case_id"]]
        columns.append(group_index.setdefault(group, len(group_index)))
    n = len(group_index)
    weights = np.ones((draws + 1, n), dtype=int)
    rng = random.Random(seed)
    for weights_row in weights[1:]:
        weights_row[:] = 0
        for _ in range(n):
            weights_row[rng.randrange(n)] += 1
    return weights[:, columns]

def score_draws(rows, weights, lesions, supported):
    import numpy as np

    supported_mask = np.array([lesion in supported for lesion in lesions], dtype=bool)
    finding_counts = np.array([
        [row["lesions"].get(lesion, (0, 0, 0)) for lesion in lesions] for row in rows
    ]).reshape(len(rows), 3 * len(lesions))
    ratio_counts = np.array([
        [row["counts"].get(metric, (0, 0)) for metric in RATIO_METRICS] for row in rows
    ]).reshape(len(rows), 2 * len(RATIO_METRICS))
    bleu = np.array([[*(row["bleu_counts"] or [0] * 10), row["bleu_counts"] is not None] for row in rows])
    all_findings = (weights @ finding_counts).reshape(len(weights), len(lesions), 3)
    all_ratios = (weights @ ratio_counts).reshape(len(weights), len(RATIO_METRICS), 2)
    all_bleu = weights @ bleu.reshape(len(rows), 11)
    for findings, ratios, bleu_stats in zip(all_findings, all_ratios, all_bleu):
        micro28, macro28 = finding_f1(findings[supported_mask])
        micro75, macro75 = finding_f1(findings)
        metrics = {
            "finding_micro_f1_sup28": micro28, "finding_macro_f1_sup28": macro28,
            "finding_micro_f1_all75": micro75, "finding_macro_f1_all75": macro75,
            **{name: ratio(*pair) for name, pair in zip(RATIO_METRICS, ratios)},
            "bleu4_corpus": bleu4(bleu_stats[:-1]) if bleu_stats[-1] else None,
        }
        metrics["prop_agreement_gt_pos"] = metrics["prop_agreement_informative"]
        yield metrics

def intervals(points, draws, paired=False):
    import numpy as np

    result = {}
    for metric, point in points.items():
        valid = [draw[metric] for draw in draws if draw[metric] is not None]
        entry = {"estimate": point, "ci95": np.percentile(valid, [2.5, 97.5]).tolist() if valid else None,
                 "n_valid_draws": len(valid)}
        if paired:
            p_positive = ratio(sum(value > 0 for value in valid), len(valid))
            p_negative = ratio(sum(value < 0 for value in valid), len(valid))
            entry["p_diff_gt_0"] = p_positive
            entry["p_two_sided"] = min(1.0, 2 * (1 - max(p_positive, p_negative))) if valid else None
        result[metric] = entry
    return result

def cohort_scores(rows, groups, lesions, supported, baseline=None, draws=1000):
    rows = sorted(rows, key=lambda row: row["case_id"])
    weights = patient_weights(rows, groups, draws)
    point, *samples = score_draws(rows, weights, lesions, supported)
    result = {"n_cases": len(rows), "metrics": intervals(point, samples)}
    if baseline is not None:
        matched = [row for row in rows if row["case_id"] in baseline]
        old = [baseline[row["case_id"]] for row in matched]
        if len(matched) == len(rows):
            estimates = [point, *samples]
        else:
            weights = patient_weights(matched, groups, draws)
            estimates = score_draws(matched, weights, lesions, supported)
        differences = [
            {metric: value - previous[metric] if value is not None and previous[metric] is not None else None
             for metric, value in current.items()}
            for current, previous in zip(estimates, score_draws(old, weights, lesions, supported))
        ]
        result["n_paired_cases"] = len(matched)
        result["paired_deltas"] = intervals(differences[0], differences[1:], paired=True)
    return result
