"""List recorded experiment arms or materialise a supplied training configuration."""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', help='Arm ID returned by --list')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--list', action='store_true')
    args=parser.parse_args()
    registry=json.loads(Path(__file__).with_suffix('.json').read_text())
    # Recorded main arms also occur in the historical ledger: expose each ID once.
    indexed={row['id']:row for row in registry['probe_arms']}
    indexed.update({row['id']:row for row in registry['historical_probe_recipes']+registry['historical_zeroshot_recipes']})
    entries=list(indexed.values())
    if args.list or args.id is None:
        print('\n'.join(sorted({row['id'] for row in entries})))
        return
    candidates=[row for row in entries if row['id']==args.id]
    if len(candidates)!=1:
        parser.error('Unknown or ambiguous experiment ID')
    config=candidates[0].get('config')
    if not config:
        parser.error('This is a prediction-averaging arm; no independent training configuration')
    if isinstance(config,str):
        text=(Path(__file__).resolve().parents[1]/config).read_text()
        json.loads(text)  # preserve the recovered source bytes after validating JSON
    else:
        text=json.dumps(config,indent=2)+'\n'
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(text)
    else:
        print(text,end='')


if __name__=='__main__':
    main()
