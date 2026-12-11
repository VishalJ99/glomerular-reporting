"""Locked PER-660 protocol. Prompt text and builders come from run_flat_pilot.py."""
from __future__ import annotations

import json
from typing import Any

from .validators import MUTUALLY_EXCLUSIVE_ATTRS

ALLOWED_FINISH_REASONS = {"stop", "end_turn", None}


SYSTEM_PROMPT = (
    "You are a renal pathologist reviewing light microscopy image crops of glomeruli "
    "from a single kidney transplant biopsy across H&E, PAS, and Jones methenamine silver "
    "serial sections, extracted by an automated glomerulus detector tuned for high recall."
)


FREE_MINIMAL_PROMPT = (
    "Write the glomerular section of the pathology report for this kidney transplant biopsy."
)


FREE_GUIDED_PROMPT = (
    "Write the glomerular section of the pathology report for this kidney transplant biopsy "
    "as a concise clinical paragraph. Describe all observed glomerular lesions, stating for "
    "each its features/severity and approximate proportion of glomeruli involved, together "
    "with the Banff g, cg, and mm scores."
)


STAIN_SPECS = [
    ("HE", "H&E", "HE"),
    ("PAS", "PAS", "PAS"),
    ("Jones", "Jones", "Jones"),
]


def load_ontology_and_schema(ONT_PATH, SCHEMA_PATH) -> tuple[dict[str, dict], list[str], dict[str, list[str]], dict[str, dict[str, list[str]]], int]:
    ont = json.loads(ONT_PATH.read_text(encoding="utf-8"))
    by_name = {l["name"]: l for l in ont["lesions"]}
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    supp = schema["supported_presence"]
    lesions = [k for k in supp if "|" not in k]
    attr_map: dict[str, list[str]] = {}
    for k in supp:
        if "|" in k:
            ln, an, _vn = k.split("|", 2)
            attr_map.setdefault(ln, [])
            if an not in attr_map[ln]:
                attr_map[ln].append(an)
    expected_attr_values: dict[str, dict[str, list[str]]] = {}
    n_elicited = 0
    for ln, anames in sorted(attr_map.items()):
        attrs_by_name = {a["name"]: a for a in by_name[ln].get("attributes", [])}
        expected_attr_values[ln] = {}
        for an in anames:
            vals = [v["value"] for v in attrs_by_name[an].get("values", [])]
            expected_attr_values[ln][an] = vals
            n_elicited += len(vals)
    return by_name, lesions, attr_map, expected_attr_values, n_elicited


def build_presence_prompt(lesion_entry: dict[str, Any]) -> str:
    name = lesion_entry["name"]
    definition = lesion_entry["definition"].strip()
    notes = [n.strip() for n in lesion_entry.get("coding_notes", []) if n and n.strip()]
    lines = [
        f"Assess this biopsy for: {name}",
        "",
        f"Definition: {definition}",
    ]
    if notes:
        lines.append("")
        lines.append("Coding notes:")
        for n in notes:
            lines.append(f"- {n}")
    lines.extend([
        "",
        "Amount bins (disjoint share of glomeruli involved):",
        "None (0%), Few (>0% to 25%), Some (>25% to 50%), Many (>50% to <100%), All (100%).",
        "",
        "Return ONLY valid JSON:",
        '{"reason": "<concise rationale>", "present": bool, "probability": float (0-1), '
        '"amount_bin": "None|Few|Some|Many|All", "affected_pct_est": int (0-100), '
        '"evidence_crops": ["<crop_id>", ...]}',
    ])
    return "\n".join(lines)


def build_attribute_prompt(
    lesion_entry: dict[str, Any],
    attr_names: list[str],
    valid_cited_crops: list[str],
) -> str:
    name = lesion_entry["name"]
    attrs_by_name = {a["name"]: a for a in lesion_entry.get("attributes", [])}
    cited_clean = valid_cited_crops[:12]
    if cited_clean:
        header = f"{name} has been identified in this biopsy (cited crops: {', '.join(cited_clean)})."
    else:
        header = f"{name} has been identified in this biopsy."
    lines = [
        header,
        "Rate its biopsy-level attributes based on all visible glomerular crops:",
        "",
    ]
    skeleton_attrs: dict[str, dict[str, str]] = {}
    for an in attr_names:
        a = attrs_by_name[an]
        if an in MUTUALLY_EXCLUSIVE_ATTRS:
            mode = "mutually exclusive, probabilities summing to 1"
        else:
            mode = "multi-label, independent 0\u20131 probability each"
        lines.append(f"- {an} ({mode}): {a['definition'].strip()}")
        val_skel: dict[str, str] = {}
        for v in a.get("values", []):
            vn = v["value"]
            vd = v["definition"].strip()
            lines.append(f"  - {vn}: {vd}")
            val_skel[vn] = "float"
        skeleton_attrs[an] = val_skel

    skel_json = json.dumps(
        {"reason": "<concise rationale>", "attributes": skeleton_attrs},
        ensure_ascii=False,
    ).replace('"float"', "float")
    lines.extend([
        "",
        "Return ONLY valid JSON:",
        skel_json,
    ])
    return "\n".join(lines)
