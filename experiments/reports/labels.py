from functools import lru_cache
BINS = ("Few", "Some", "Many", "All")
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
