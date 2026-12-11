"""Shared strict typed validators and crop-ID normalization for the VLM validation pilot."""
from __future__ import annotations

import json
import math
import re
from typing import Any

VALID_AMOUNT_BINS = ("None", "Few", "Some", "Many", "All")
BIN_TO_INT = {"None": 0, "Few": 1, "Some": 2, "Many": 3, "All": 4}
MUTUALLY_EXCLUSIVE_ATTRS = {"Banff g score", "Banff mm score", "Banff cg score"}

_CROP_ID_RE = re.compile(r"^(H&E|HE|PAS|JONES|Jones)\s*#\s*0*(\d+)$", re.IGNORECASE)
_SECRET_RE = re.compile(r"(sk-or-v1-[0-9a-zA-Z_-]+|Bearer\s+[0-9a-zA-Z._-]+)", re.IGNORECASE)


def sanitize_http_error(http_code: int | None, raw_text: str) -> dict[str, Any]:
    """Extract only structured error code/type (never raw upstream echoed bodies or secrets)."""
    err_type = None
    err_code = None
    try:
        obj = json.loads(raw_text)
        e = obj.get("error") if isinstance(obj, dict) else None
        if isinstance(e, dict):
            err_type = str(e.get("type") or "")[:40] or None
            err_code = e.get("code")
            # Keep only short allowlisted diagnostic keywords (e.g. image limit / size limit)
            msg = str(e.get("message") or "").lower()
        else:
            msg = ""
    except Exception:
        msg = raw_text.lower()
    hints = [
        tag for tag, pat in (
            ("too_many_images", "image"),
            ("payload_too_large", "too large"),
            ("size_limit", "size"),
            ("budget_or_credit", "credit"),
            ("budget_or_credit", "budget"),
            ("rate_limit", "rate"),
            ("zdr_no_endpoint", "zero data retention"),
            ("no_endpoints", "no endpoints"),
            ("cache_error", "cache"),
            ("context_length", "context"),
            ("invalid_param", "invalid"),
        )
        if pat in msg
    ]
    return {
        "http_code": http_code,
        "err_type": err_type,
        "err_code": err_code,
        "hints": sorted(set(hints)),
    }


def sanitize_error_text(text: str, max_len: int = 120) -> str:
    cleaned = _SECRET_RE.sub("[REDACTED]", str(text or ""))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_len]


def is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def parse_strict_prob(val: Any) -> float | None:
    if not is_finite_number(val):
        return None
    fv = float(val)
    if 0.0 <= fv <= 1.0:
        return fv
    return None


def normalize_crop_id(raw: Any, stain_counts: dict[str, int] | None = None) -> str | None:
    if not isinstance(raw, str):
        return None
    m = _CROP_ID_RE.match(raw.strip())
    if not m:
        return None
    st_raw, num_s = m.group(1).upper(), m.group(2)
    if st_raw in ("HE", "H&E"):
        st = "HE"
    elif st_raw == "PAS":
        st = "PAS"
    elif st_raw == "JONES":
        st = "Jones"
    else:
        return None
    idx = int(num_s)
    if idx < 1:
        return None
    if stain_counts is not None and idx > int(stain_counts.get(st, 0)):
        return None
    return f"{st}#{idx:03d}"


def extract_json_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    s = (text or "").strip()
    if not s:
        return None, "empty_response"
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj, None
        return None, f"expected_dict_got_{type(obj).__name__}"
    except json.JSONDecodeError:
        pass
    start = s.find("{")
    if start >= 0:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(s[start : i + 1])
                            if isinstance(obj, dict):
                                return obj, None
                            return None, f"expected_dict_got_{type(obj).__name__}"
                        except json.JSONDecodeError as e:
                            return None, f"balanced_decode_error:{e.msg}"
    return None, "no_valid_json_object"


def validate_presence_payload(
    text: str,
    stain_counts: dict[str, int] | None = None,
) -> tuple[dict[str, Any] | None, bool, str | None, dict[str, Any]]:
    """Strictly validate presence JSON; reject empty {}, string bools, out-of-range probs, bad bins."""
    raw_obj, err = extract_json_object(text)
    meta: dict[str, Any] = {"valid_crop_ids": [], "invalid_crop_ids": []}
    if raw_obj is None:
        return None, False, err, meta

    reason = raw_obj.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return None, False, "invalid_or_missing_reason", meta

    present = raw_obj.get("present")
    if not isinstance(present, bool):
        return None, False, f"present_not_bool:{type(present).__name__}", meta

    prob = parse_strict_prob(raw_obj.get("probability"))
    if prob is None:
        return None, False, f"probability_not_unit_float:{raw_obj.get('probability')!r}", meta

    amount_bin = raw_obj.get("amount_bin")
    if not isinstance(amount_bin, str) or amount_bin.strip() not in VALID_AMOUNT_BINS:
        return None, False, f"invalid_amount_bin:{amount_bin!r}", meta
    amount_bin = amount_bin.strip()

    pct = raw_obj.get("affected_pct_est")
    if not is_finite_number(pct) or not (0.0 <= float(pct) <= 100.0):
        return None, False, f"invalid_affected_pct_est:{pct!r}", meta

    ev = raw_obj.get("evidence_crops")
    if not isinstance(ev, list) or not all(isinstance(x, str) for x in ev):
        return None, False, "evidence_crops_not_list_of_str", meta

    valid_cids: list[str] = []
    invalid_cids: list[str] = []
    seen_cids: set[str] = set()
    for item in ev:
        norm = normalize_crop_id(item, stain_counts=stain_counts)
        if norm is not None:
            if norm not in seen_cids:
                valid_cids.append(norm)
                seen_cids.add(norm)
        else:
            invalid_cids.append(item.strip()[:40])
    meta["valid_crop_ids"] = valid_cids
    meta["invalid_crop_ids"] = invalid_cids

    cleaned = {
        "reason": reason.strip(),
        "present": present,
        "probability": prob,
        "amount_bin": amount_bin,
        "affected_pct_est": float(pct),
        "evidence_crops": ev,
        "evidence_crops_normalized": valid_cids,
    }
    return cleaned, True, None, meta


def validate_attributes_payload(
    text: str,
    expected_attr_values: dict[str, list[str]],
    simplex_tol: float = 0.05,
) -> tuple[dict[str, Any] | None, bool, str | None, list[str]]:
    """Strictly validate attribute follow-up JSON across all expected (attr, value) keys."""
    raw_obj, err = extract_json_object(text)
    warnings: list[str] = []
    if raw_obj is None:
        return None, False, err, warnings

    reason = raw_obj.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return None, False, "invalid_or_missing_reason", warnings

    attrs = raw_obj.get("attributes")
    if not isinstance(attrs, dict):
        return None, False, "attributes_not_dict", warnings

    cleaned_attrs: dict[str, dict[str, float]] = {}
    for aname, vnames in expected_attr_values.items():
        sub = attrs.get(aname)
        if not isinstance(sub, dict):
            return None, False, f"missing_or_bad_attr:{aname}", warnings
        cleaned_sub: dict[str, float] = {}
        for vn in vnames:
            vp = parse_strict_prob(sub.get(vn))
            if vp is None:
                return None, False, f"bad_attr_prob:{aname}|{vn}={sub.get(vn)!r}", warnings
            cleaned_sub[vn] = vp
        if aname in MUTUALLY_EXCLUSIVE_ATTRS:
            total = sum(cleaned_sub.values())
            if abs(total - 1.0) > simplex_tol:
                return None, False, f"simplex_sum_violation:{aname}={total:.4f}", warnings
            if abs(total - 1.0) > 1e-4:
                warnings.append(f"simplex_drift:{aname}={total:.4f}")
        cleaned_attrs[aname] = cleaned_sub

    cleaned = {"reason": reason.strip(), "attributes": cleaned_attrs}
    return cleaned, True, None, warnings
