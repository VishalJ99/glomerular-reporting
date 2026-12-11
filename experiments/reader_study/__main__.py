import argparse,json
from pathlib import Path
from .aggregate import aggregate


def main():
    parser=argparse.ArgumentParser(description='Aggregate caller-owned blinded reader ratings; no write service')
    parser.add_argument('--ratings',type=Path,required=True)
    parser.add_argument('--cohort',type=Path,required=True)
    parser.add_argument('--assignments',type=Path,help='Private biopsy -> blind label -> system map, if needed')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--deck',default='structured')
    parser.add_argument('--systems',nargs='+',default=['best_probe','best_zeroshot','best_vlm_ont'])
    parser.add_argument('--draws',type=int,default=1000)
    args=parser.parse_args();read=lambda p:json.loads(p.read_text())
    result=aggregate(read(args.ratings),read(args.cohort),systems=args.systems,deck=args.deck,
                     assignments=read(args.assignments) if args.assignments else None,draws=args.draws)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
