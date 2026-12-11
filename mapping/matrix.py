"""Convert source group targets into the complete frozen biopsy target matrix."""
import argparse
import json
from pathlib import Path
from . import probe_labels

ROOT = Path(__file__).resolve().parent.parent

def labels_for(ontology, target):
    shares, drop = probe_labels.shares_index(json.loads((ROOT / 'ontology/score_shares.json').read_text()))
    n, labels, partitions, extras = probe_labels.label_report(probe_labels.onto_index(ontology), target['groups'], target['findings'], shares, drop)
    return {'N': n, 'labels': labels, 'partitions': partitions, 'extras': extras, 'rules': probe_labels.RULES}

def matrix(rows):
    """Stable key order; presence 1/0/null and ordered-bin integer bounds 0..4."""
    keys = sorted({key for row in rows for key in row['labels']})
    return {'keys': keys, 'presence': [[{'present': 1, 'absent': 0, 'unknown': None}[r['labels'][k]['presence']] for k in keys] for r in rows],
            'amount_lo': [[probe_labels.AMOUNTS.index(r['labels'][k]['amount'][0]) for k in keys] for r in rows],
            'amount_hi': [[probe_labels.AMOUNTS.index(r['labels'][k]['amount'][1]) for k in keys] for r in rows],
            'amount_order': probe_labels.AMOUNTS}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('targets', type=Path, help='JSONL: each line is a group target object')
    parser.add_argument('--ontology', type=Path, default=ROOT / 'ontology/ontology_freeze_v1.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    onto = json.loads(args.ontology.read_text())
    rows = [labels_for(onto, json.loads(line)) for line in args.targets.read_text().splitlines() if line.strip()]
    args.output.write_text(json.dumps({'rows': rows, 'matrix': matrix(rows)}, indent=2) + '\n')

if __name__ == '__main__':
    main()
