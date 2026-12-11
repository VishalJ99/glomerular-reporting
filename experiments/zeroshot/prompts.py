"""Build deterministic prompt classes from the frozen ontology."""

from __future__ import annotations

import hashlib
import json
import re
from itertools import product

# Mahmood Lab CONCH, 141cc09c7d4ff33d8eda562bd75169b457f71a62,
# prompts/nsclc_prompts_all_per_class.json, split "0", templates.
CONCH22 = (
    "CLASSNAME.",
    "a photomicrograph showing CLASSNAME.",
    "a photomicrograph of CLASSNAME.",
    "an image of CLASSNAME.",
    "an image showing CLASSNAME.",
    "an example of CLASSNAME.",
    "CLASSNAME is shown.",
    "this is CLASSNAME.",
    "there is CLASSNAME.",
    "a histopathological image showing CLASSNAME.",
    "a histopathological image of CLASSNAME.",
    "a histopathological photograph of CLASSNAME.",
    "a histopathological photograph showing CLASSNAME.",
    "shows CLASSNAME.",
    "presence of CLASSNAME.",
    "CLASSNAME is present.",
    "an H&E stained image of CLASSNAME.",
    "an H&E stained image showing CLASSNAME.",
    "an H&E image showing CLASSNAME.",
    "an H&E image of CLASSNAME.",
    "CLASSNAME, H&E stain.",
    "CLASSNAME, H&E.",
)
MINIMAL = ("a kidney glomerulus showing CLASSNAME",)
ORGAN_PREFIX = (
    "kidney transplant biopsy, glomerulus, CLASSNAME",
    "renal glomerulus showing CLASSNAME",
    "a photomicrograph of a kidney glomerulus with CLASSNAME",
    "CLASSNAME in a kidney glomerulus",
)
STAIN_NAMES = {"H&E": "H&E", "PAS": "PAS", "Jones": "Jones silver"}
STAIN_TEMPLATES = {stain: (f"a {name}-stained photomicrograph of a kidney glomerulus showing CLASSNAME",)
                   for stain, name in STAIN_NAMES.items()}
STAIN_MULTI_TEMPLATES = {
    stain: (
        f"{name}-stained kidney transplant biopsy, glomerulus, CLASSNAME",
        f"a {name}-stained renal glomerulus showing CLASSNAME",
        f"a {name}-stained photomicrograph of a kidney glomerulus showing CLASSNAME",
        f"CLASSNAME in a {name}-stained kidney glomerulus",
    )
    for stain, name in STAIN_NAMES.items()
}


def _article(name: str) -> str:
    return "an" if name == "H&E" else "a"


CONCH22_STAIN_TEMPLATES = {
    stain: tuple(
        template if name == "H&E" or "H&E" not in template
        else template.replace("an H&E ", f"{_article(name)} {name} ").replace("H&E", name)
        for template in CONCH22
    )
    for stain, name in STAIN_NAMES.items()
}
TEXT_SOURCES = ("name", "name_synonyms", "name_def", "name_syn_def")
TEMPLATE_BANKS = ("minimal", "conch22", "organ_prefix", "stain_aware", "stain_multi", "conch22_stain")
NEG_MODES = ("normal", "without", "normal_and_without", "sibling", "normal_and_without_matched")

_REPORT_SENTENCE = re.compile(
    r"^(?:it is the general lesion|recorded (?:absent|present)|(?:when |if )?(?:a |the )?report(?:ed|ing)?\b|"
    r"(?:use|code|record|see)\b|(?:it )?is (?:coded|recorded)\b|this (?:code|category|label)\b)", re.I
)
_REPORT_SUFFIX = re.compile(
    r"\s*(?:[;:]\s*(?:also\s+['\"]|(?:used|reported|recorded|includes|code[ds]?)\b|a finding recorded\b)"
    r"|\((?:RPS-\d+|KBC\b|recorded\b|words such as\b)"
    r"|\s+(?:as reported in|in the report|as opposed to|without being called|that the report)\b).*", re.I
)


def morphological_sentence(definition: str | None) -> str:
    """Select the first morphology sentence, omitting coding and report language."""
    for sentence in re.split(r"(?<=[.!?])\s+", " ".join((definition or "").split())):
        if _REPORT_SENTENCE.match(sentence) or (
            "described as" in sentence.casefold() and "without naming" in sentence.casefold()
        ):
            continue
        cleaned = _REPORT_SUFFIX.sub("", sentence).strip(" .;")
        if cleaned:
            return cleaned
    return ""


def phrase_case(text: str) -> str:
    # Preserve acronyms such as GBM and FSGS in natural-language phrases.
    if re.match(r"^[A-Z][a-z]", text) and not text.startswith("Banff"):
        return text[0].lower() + text[1:]
    return text


def attribute_phrase(parent: str, field: str, value: str) -> str:
    field = field.casefold()
    if field.startswith("banff ") and field.endswith(" score"):
        score = f"Banff {value} score"
        return f"{phrase_case(parent)} ({score})" if parent else score
    if field in {"severity", "extent", "extent within a glomerulus", "fsgs variant",
                 "pattern", "type", "size", "chronicity"}:
        return f"{value} {phrase_case(parent)}"
    if field == "location":
        return f"{phrase_case(parent)} in {value}"
    if field == "capillary luminal occlusion" and value.casefold() == "none":
        return f"{phrase_case(parent)} without capillary luminal occlusion"
    return f"{phrase_case(parent)} with {value}"


def _unique(strings) -> list[str]:
    unique = {}
    for text in strings:
        if text:
            unique.setdefault(text.casefold(), text)
    return list(unique.values())


def _phrase_groups(key: str, lesions: dict, source: str,
                   clean_synonyms: bool) -> tuple[list[list[str]], list[str]]:
    parts = key.split("|")
    parent = parts[0]
    lesion = lesions.get(parent, {})
    field = value = ""
    if len(parts) == 3:
        parent, field, value = parts
    elif len(parts) == 2:
        parent, field, value = "", *parts
    attrs = {attr["name"].casefold(): attr for attr in lesion.get("attributes", [])}
    values = {item["value"]: item for item in attrs.get(field.casefold(), {}).get("values", [])}
    phrase = attribute_phrase(parent, field, value) if field else key
    groups = [[phrase]]
    if source in {"name_synonyms", "name_syn_def"}:
        syn_phrases = []
        for synonym in lesion.get("synonyms", []):
            if clean_synonyms and isinstance(synonym, dict) and synonym.get("implies"):
                continue
            name = synonym["name"] if isinstance(synonym, dict) else synonym
            if clean_synonyms and len(name.strip()) < 4:
                continue
            syn_phrases.append(attribute_phrase(name, field, value) if field else name)
        syn_phrases = _unique(name for name in syn_phrases if name.casefold() != phrase.casefold())
        if syn_phrases:
            groups.append(syn_phrases)
    if source in {"name_def", "name_syn_def"}:
        definition = morphological_sentence(values.get(value, {}).get("definition") if field
                                            else lesion.get("definition"))
        if definition:
            groups.append([f"{phrase}: {phrase_case(definition)}"])
    siblings = [attribute_phrase(parent, field, other) for other in values if other != value]
    return groups, _unique(siblings)


def build_prompt_plan(ontology: dict, schema: dict, config: dict) -> tuple[dict, str]:
    """Return stain-specific, ordered prompt classes and an exact-content digest.

    Each target contains one positive class, one pooled negative class and an
    ordered set of competitors for multiclass sibling scoring. The positive
    class can also carry separate prompt groups for equal-weight pooling.
    """
    source = config.get("text_source", "name")
    bank = config.get("template_bank", "minimal")
    negative = config.get("neg_mode", "normal")
    if source not in TEXT_SOURCES or bank not in TEMPLATE_BANKS or negative not in NEG_MODES:
        raise ValueError("Unknown prompt source, template bank or negative mode")
    clean_synonyms = config.get("clean_synonyms", False)
    balanced_text_groups = config.get("balanced_text_groups", False)
    for name, value in (("clean_synonyms", clean_synonyms), ("balanced_text_groups", balanced_text_groups)):
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be a boolean")
    lesions = {lesion["name"]: lesion for lesion in ontology["lesions"]}
    schema_siblings: dict[str, list[str]] = {}
    for key in schema["keys"]:
        if "|" in key:
            group, value = key.rsplit("|", 1)
            schema_siblings.setdefault(group, []).append(value)
    banks = {"minimal": {"all": MINIMAL}, "conch22": {"all": CONCH22},
             "organ_prefix": {"all": ORGAN_PREFIX}, "stain_aware": STAIN_TEMPLATES,
             "stain_multi": STAIN_MULTI_TEMPLATES, "conch22_stain": CONCH22_STAIN_TEMPLATES}
    conch_bank = bank in {"conch22", "conch22_stain"}
    conch_organ_prefix = conch_bank and config.get("conch_organ_prefix", False)
    use_multiclass = config.get("score_mode") == "sibling_softmax"
    plan = {"keys": list(schema["keys"]), "stains": {}}
    for stain, templates in banks[bank].items():
        def render(names):
            if conch_organ_prefix:
                names = [f"kidney glomerulus, {name}" for name in names]
            return _unique(template.replace("CLASSNAME", name) for template, name in product(templates, names))

        stain_name = STAIN_NAMES.get(stain)
        if conch_bank:
            normal = render(["normal histology" if conch_organ_prefix else "a normal kidney glomerulus"])
        elif bank == "stain_aware":
            normal = [f"a {stain_name}-stained photomicrograph of a normal kidney glomerulus"]
        elif bank == "stain_multi":
            normal = [
                f"{stain_name}-stained kidney transplant biopsy, normal glomerulus",
                f"a {stain_name}-stained normal renal glomerulus",
                f"a {stain_name}-stained photomicrograph of a normal kidney glomerulus",
                f"normal histology in a {stain_name}-stained kidney glomerulus",
            ]
        elif bank == "organ_prefix":
            normal = ["kidney transplant biopsy, normal glomerulus", "normal renal glomerulus",
                      "a photomicrograph of a normal kidney glomerulus",
                      "normal histology in a kidney glomerulus"]
        else:
            normal = ["a normal kidney glomerulus"]
        targets = []
        for key in schema["keys"]:
            phrase_groups, siblings = _phrase_groups(key, lesions, source, clean_synonyms)
            names = _unique(name for group in phrase_groups for name in group)
            if not siblings and "|" in key:
                group, value = key.rsplit("|", 1)
                parts = group.split("|")
                parent, field = parts if len(parts) == 2 else ("", parts[0])
                siblings = [attribute_phrase(parent, field, other)
                            for other in schema_siblings[group] if other != value]
            rivals = ([render([name]) for name in siblings] + [normal]
                      if siblings and (use_multiclass or negative == "sibling") else [])
            term = phrase_case(names[0])
            if negative == "normal_and_without_matched":
                if bank == "stain_aware":
                    matched_absence = [
                        f"a {stain_name}-stained photomicrograph of a kidney glomerulus without {term}"
                    ]
                elif bank == "stain_multi":
                    matched_absence = [
                        f"{stain_name}-stained kidney transplant biopsy, glomerulus without {term}",
                        f"a {stain_name}-stained renal glomerulus without {term}",
                        f"a {stain_name}-stained photomicrograph of a kidney glomerulus without {term}",
                        f"no {term} in a {stain_name}-stained kidney glomerulus",
                    ]
                elif bank == "organ_prefix":
                    matched_absence = [
                        f"kidney transplant biopsy, glomerulus without {term}",
                        f"renal glomerulus without {term}",
                        f"a photomicrograph of a kidney glomerulus without {term}",
                        f"no {term} in a kidney glomerulus",
                    ]
                elif conch_bank:
                    matched_absence = render([f"no {term}" if conch_organ_prefix
                                              else f"a kidney glomerulus without {term}"])
                else:
                    matched_absence = [f"a kidney glomerulus without {term}"]
                negatives = normal + matched_absence
            else:
                absence = [f"a kidney glomerulus without {term}"]
                if bank in {"stain_aware", "stain_multi", "conch22_stain"}:
                    absence = [f"a {stain_name}-stained kidney glomerulus without {term}"]
                negatives = {
                    "normal": normal, "without": absence, "normal_and_without": normal + absence,
                    "sibling": [text for group in rivals for text in group] if rivals else normal,
                }[negative]
            target = {"positive": render(names), "negative": _unique(negatives),
                      "siblings": rivals if use_multiclass else []}
            if balanced_text_groups:
                # Reuse the spelling retained by flat case-insensitive deduplication.
                positive_text = {text.casefold(): text for text in target["positive"]}
                target["positive_groups"] = [
                    [positive_text[text.casefold()] for text in render(group)] for group in phrase_groups
                ]
            targets.append(target)
        plan["stains"][stain] = targets
    payload = json.dumps(plan, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return plan, hashlib.sha256(payload).hexdigest()


def unique_prompts(plan: dict) -> list[str]:
    return sorted({
        text for targets in plan["stains"].values() for target in targets
        for group in (target["positive"], target["negative"], *target["siblings"])
        for text in group
    })
