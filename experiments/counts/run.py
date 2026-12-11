"""Frozen count/adequacy rule from Appendix D; no parameter fitting.

JSON: {"slides":[{"biopsy":"example","slide_id":"slide1","stain":"PAS",
"mpp_x":0.25,"mpp_y":0.25,"width":4000,"height":4000,
"boxes":[[x0,y0,x1,y1,tissue_confidence],...],
"detections":[{"x":centre_x,"y":centre_y,"score":confidence},...]}],
"reference_counts":{"example":12}}
Reference counts are optional and are used only for evaluation after prediction.
"""
import argparse,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np
from .geometry import sections
from .metrics import core_metrics

COUNT_THRESHOLDS={'HE':.90,'H&E':.90,'PAS':.90,'Jones':.92}


def predict(document):
    grouped=defaultdict(list);section_rows=[]
    for slide in document['slides']:
        biopsy=str(slide['biopsy']);sid=str(slide['slide_id']);stain=slide['stain']
        threshold=COUNT_THRESHOLDS[stain]
        dets=slide['detections']
        xy=np.asarray([[d['x'],d['y']] for d in dets],dtype=float).reshape(-1,2)
        score=np.asarray([d['score'] for d in dets],dtype=float)
        if not np.isfinite(xy).all() or not np.isfinite(score).all():raise ValueError('Nonfinite detection')
        merged,assignment,_=sections({**slide,'xy':xy},yolo_conf=.20,merge_rule='overlap',d_merge_um=0.)
        kept=(assignment>=0)&(score>=threshold)
        counts=np.bincount(assignment[kept],minlength=len(merged)) if len(merged) else np.zeros(0,dtype=int)
        for i,count in enumerate(counts):
            grouped[biopsy].append((int(count),sid,i))
            section_rows.append({'biopsy':biopsy,'slide_id':sid,'section_id':i,'count':int(count)})
        grouped.setdefault(biopsy,[])
    results=[]
    for biopsy,candidates in grouped.items():
        candidates.sort(key=lambda c:(-c[0],c[1],c[2]))
        # Study median_top3: second of top three; n=1/2 selects the upper observation.
        chosen=candidates[1 if len(candidates)>=3 else 0] if candidates else None
        count=chosen[0] if chosen else 0
        results.append({'biopsy':biopsy,'pred':count,'selected_slide':chosen[1] if chosen else None,
                        'selected_section':chosen[2] if chosen else None,'n_candidates':len(candidates),
                        'coverage':'ok' if chosen and count else 'zero_count' if chosen else 'no_eligible_section',
                        'adequacy_ge7':count>=7,'adequacy_ge10':count>=10})
    out={'rule':{'tissue_confidence':.20,'geometry':'overlap (IoU>=.3 or intersection/smaller-area>=.7)',
                 'glomerulus_thresholds':{'H&E':.90,'PAS':.90,'Jones':.92},'aggregation':'median_top3; fewer than3 uses max'},
         'predictions':results,'sections':section_rows}
    refs=document.get('reference_counts')
    if refs is not None:
        if set(refs)!=set(grouped):raise ValueError('Reference counts must cover exactly the predicted biopsies')
        reference=np.asarray([refs[r['biopsy']] for r in results],float)
        if not np.isfinite(reference).all() or (reference<0).any():raise ValueError('Invalid reference count')
        out['evaluation']=core_metrics([r['pred'] for r in results],reference)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=predict(json.loads(a.input.read_text()));a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
