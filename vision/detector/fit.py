"""Fit the frozen two-stage detector on reader-owned tiles and annotations.

--validate-only is a CPU/standard-library input-contract check, never a fit.
UNI2-h acquisition/terms remain the reader's responsibility.
"""
import argparse,gzip,hashlib,json,math
from pathlib import Path


def validate_inputs(data,features,audit_split):
    split=json.loads((data/'model_inputs.json').read_text())
    audit=json.loads(audit_split.read_text())['slides']
    train=split['train'];predict=split['predict']
    if not train or len(train)!=len(set(train)) or len(predict)!=len(set(predict)):
        raise ValueError('Nonempty unique train slides and unique prediction slides required')
    if any(s not in audit or audit[s]['split']!='train' for s in train):
        raise ValueError('Training slide is outside the frozen training partition')
    if any(s not in audit for s in predict):raise ValueError('Prediction slide absent from audit split')
    for sid in set(train+predict):
        if Path(sid).name!=sid or not (features/(sid+'.h5')).is_file():
            raise ValueError('Every slide needs its own basename-named tile HDF5')
    with gzip.open(data/'train_regions.json.gz','rt') as stream:regions=json.load(stream)
    if set(regions)!=set(train):raise ValueError('Training region file must contain exactly training slides')
    for sid in train:
        region=regions[sid]['merged']
        if not region.get('cells') and not region.get('rectangles'):raise ValueError('Empty complete training region')
    n=0
    for line in (data/'train_boxes.jsonl').read_text().splitlines():
        if not line.strip():continue
        row=json.loads(line)
        if row['slide'] not in train:raise ValueError('Nontraining annotation in training input')
        if any(not math.isfinite(float(row[k])) for k in ('x','y','w','h')) or row['w']<=0 or row['h']<=0:
            raise ValueError('Invalid centre-format glomerulus box')
        n+=1
    if not n:raise ValueError('Training positives required')
    return {'training_slides':len(train),'prediction_slides':len(predict),'training_annotations':n,'audit_split_sha256':hashlib.sha256(audit_split.read_bytes()).hexdigest()}


class ScalarLog:
    def __init__(self,path):self.path=path
    def scalar(self,name,value,step):
        with self.path.open('a') as f:f.write(json.dumps({'name':name,'value':float(value),'step':int(step)})+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--tiles',type=Path,required=True)
    p.add_argument('--audit-split',type=Path,required=True);p.add_argument('--output',type=Path)
    p.add_argument('--validate-only',action='store_true');a=p.parse_args()
    receipt=validate_inputs(a.data,a.tiles,a.audit_split)
    if a.validate_only:print(json.dumps(receipt));return
    if a.output is None:p.error('--output is required for fitting')
    if a.output.exists() and any(a.output.iterdir()):raise ValueError('Fit output must be empty')
    from .train import run
    config=json.loads((Path(__file__).parent/'e05.json').read_text())
    a.output.mkdir(parents=True,exist_ok=True)
    result=run(config,a.data,a.output,a.tiles,ScalarLog(a.output/'scalars.jsonl'))
    (a.output/'fit.json').write_text(json.dumps({'inputs':receipt,'recipe':config,'result':result},indent=2)+'\n')

if __name__=='__main__':main()
