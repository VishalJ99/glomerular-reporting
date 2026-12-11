"""Source-derived chunk aggregation; see provenance.json."""
from experiments.vlm.validators import VALID_AMOUNT_BINS,BIN_TO_INT
from .payload import canonical_evidence,crop_id_sort_key
AMOUNT_BIN_MIDPOINTS = {'None': 0.0, 'Few': 0.125, 'Some': 0.375, 'Many': 0.75, 'All': 1.0}

def aggregate_chunk_predictions(predictions, sizes, chunk_maps, full_map):
    """Combine validated predictions across all chunks of one biopsy."""
    canonical_ids = {rel: cid for cid, rel in full_map.items()}
    presence, attributes = ({}, {})
    total = sum(sizes)
    for lesion in predictions[0][0]:
        payloads = [chunk_presence[lesion] for chunk_presence, _ in predictions]
        present = any((pred['present'] for pred in payloads))
        midpoint = sum((n * AMOUNT_BIN_MIDPOINTS[pred['amount_bin']] for pred, n in zip(payloads, sizes))) / total
        amount = min(VALID_AMOUNT_BINS, key=lambda name: (abs(midpoint - AMOUNT_BIN_MIDPOINTS[name]), BIN_TO_INT[name]))
        cited = sorted({cid for pred, cmap in zip(payloads, chunk_maps) for cid in canonical_evidence(pred, cmap, canonical_ids)}, key=crop_id_sort_key)
        presence[lesion] = {'present': present, 'probability': max((pred['probability'] for pred in payloads)), 'amount_bin': 'Few' if present and amount == 'None' else amount, 'evidence_crops': cited, 'evidence_crops_normalized': cited}
        if all(('affected_pct_est' in pred for pred in payloads)):
            presence[lesion]['affected_pct_est'] = sum((n * pred['affected_pct_est'] for n, pred in zip(sizes, payloads))) / total
        for pred, (_, chunk_attr) in zip(payloads, predictions):
            if pred['present'] and lesion in chunk_attr:
                for name, values in chunk_attr[lesion].items():
                    merged = attributes.setdefault(lesion, {}).setdefault(name, {})
                    for value, probability in values.items():
                        merged[value] = max(merged.get(value, 0.0), probability)
    return (presence, attributes)
