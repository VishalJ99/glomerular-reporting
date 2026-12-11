"""Structured finding projection from the paper's executed writer sources."""
from functools import lru_cache
from collections import Counter
from math import fsum
import numpy as np

AMOUNT_BIN_MIDPOINTS = {"None": 0.0, "Few": 0.125, "Some": 0.375, "Many": 0.75, "All": 1.0}


BINS = tuple(AMOUNT_BIN_MIDPOINTS)[1:]


BIN_INDEX = {name.lower(): i for i, name in enumerate(BINS)}


def lesion_ancestors(ontology):
    parents = {
        row["name"]: [edge["parent"] if isinstance(edge, dict) else edge for edge in row["parents"]]
        for row in ontology["lesions"]
    }

    @lru_cache(maxsize=None)
    def ancestors(name):
        return frozenset(p for parent in parents[name] for p in (parent, *ancestors(parent)))

    return {name: ancestors(name) for name in parents}


def bin_range(amount):
    """Return inclusive indices into Few/Some/Many/All, or None."""
    if isinstance(amount, str):
        amount = (amount, amount)
    if not isinstance(amount, (list, tuple)) or len(amount) != 2:
        return None
    lo, hi = (BIN_INDEX.get(str(value).strip().lower()) for value in amount)
    if lo is not None and hi is not None and lo <= hi:
        return lo, hi


def build_findings_json(lesion_records, ontology):
    if isinstance(lesion_records, dict):
        lesion_records = [{"lesion": name, **record} for name, record in lesion_records.items()]
    ancestors = lesion_ancestors(ontology)
    redundant = {parent for record in lesion_records for parent in ancestors[record["lesion"]]}
    findings = []
    for record in sorted(lesion_records, key=lambda record: record["lesion"]):
        lesion = record["lesion"]
        attributes = set()
        for attr in record.get("attributes") or []:
            if isinstance(attr, str):
                name, _, value = attr.partition(":")
            else:
                name, value = attr
            if name.strip() and value is not None and str(value).strip():
                attributes.add(f"{name.strip()}: {str(value).strip()}")
        if lesion in redundant and not attributes:
            continue
        finding = {"lesion": lesion}
        amount = bin_range(record.get("amount"))
        if amount is not None and amount != (0, len(BINS) - 1):
            lo, hi = (BINS[i].lower() for i in amount)
            finding["glomeruli_affected"] = lo if lo == hi else f"{lo} to {hi}"
        if attributes:
            finding["attributes"] = sorted(attributes)
        findings.append(finding)
    return {"findings": findings}


def label_records(labels):
    records = {
        key: {"amount": label.get("amount"), "attributes": []}
        for key, label in labels.items()
        if "|" not in key and label["presence"] == "present"
    }
    for key, label in labels.items():
        if "|" in key and label["presence"] == "present" and not label.get("assumed"):
            lesion, attr, value = key.split("|", 2)
            if lesion in records:
                records[lesion]["attributes"].append((attr, value))
    return records


def floor_records(rows, split, supported):
    dev = {}
    for row in rows:
        bx = row["report"]
        if split.get(bx) == "test":
            raise ValueError("Development labels overlap the test split")
        if bx in split:
            dev[bx] = row["labels"]
    if not dev:
        raise ValueError("No development biopsies in the split")
    candidates = {}
    for index, bx in enumerate(sorted(dev)):
        positives = frozenset(k for k in supported if dev[bx].get(k, {}).get("presence") == "present")
        candidates.setdefault(positives, []).append((index, bx))
    totals = Counter({k: sum(len(rows) for p, rows in candidates.items() if k in p) for k in supported})
    gold_count = sum(totals.values())

    def rank(positives):
        size = len(positives)
        corpus_denom = len(dev) * size + gold_count
        micro = 2 * sum(totals[k] for k in positives) / corpus_denom if corpus_denom else 0
        mean = fsum(
            len(rows) * (2 * len(positives & gold) / (size + len(gold)) if size + len(gold) else 0)
            for gold, rows in candidates.items()
        ) / len(dev)
        return micro, mean, -size, -candidates[positives][0][0]

    medoid = candidates[max(candidates, key=rank)][0][1]
    return label_records(dev[medoid])



def numeric_records(presence, schema, *, thresholds=None, cumulative=None, supported_only=False):
    """Project numeric vectors using frozen thresholds and cumulative-bin decoding.

    Presence arrays have shape (N,K), with lesion columns followed by attribute
    columns. Unknown probabilities/thresholds never call a finding present.
    Cumulative proportions may use three (Some/Many/All) or four (Few/.../All)
    thresholds. Choose the highest finite bin clearing 0.5; three-bin outputs
    fall back to Few when every finite threshold is below 0.5.
    """
    p = np.asarray(presence, dtype=float)
    if p.ndim == 1:
        p = p[None, :]
    keys, n_lesions = schema['keys'], schema['n_lesions']
    if p.ndim != 2 or p.shape[1] != len(keys):
        raise ValueError('Presence columns must align with schema keys')
    thresholds = np.full(len(keys), 0.5) if thresholds is None else np.asarray(thresholds, dtype=float)
    if thresholds.shape not in ((len(keys),), p.shape):
        raise ValueError('Thresholds must align with presence array')
    positive = np.isfinite(p) & np.isfinite(thresholds) & (p >= thresholds)
    if cumulative is not None:
        cumulative = np.asarray(cumulative, dtype=float)
        if cumulative.ndim == 2 and len(p) == 1:
            cumulative = cumulative[None, :]
        if cumulative.ndim == 3 and cumulative.shape[1] == len(keys):
            cumulative = cumulative[:, :n_lesions, :]
        if cumulative.shape not in ((len(p), n_lesions, 3), (len(p), n_lesions, 4)):
            raise ValueError('Cumulative proportions must align with lesion columns')
    supported = set(schema['supported_presence']) if supported_only else None
    result = []
    for i, row in enumerate(positive):
        records = {}
        for j, lesion in enumerate(keys[:n_lesions]):
            if not row[j] or (supported is not None and lesion not in supported):
                continue
            amount = None
            if cumulative is not None:
                probs = cumulative[i, j]
                finite = np.isfinite(probs)
                eligible = [b for b, keep in zip(BINS[-len(probs):], finite & (probs >= 0.5)) if keep]
                if eligible:
                    amount = eligible[-1]
                elif len(probs) == 3 and finite.any():
                    amount = 'Few'
            records[lesion] = {'amount': amount, 'attributes': []}
        for key, keep in zip(keys[n_lesions:], row[n_lesions:]):
            if supported is not None and key not in supported:
                continue
            lesion, attribute, value = key.split('|', 2)
            if keep and lesion in records:
                records[lesion]['attributes'].append((attribute, value))
        result.append(records)
    return result
