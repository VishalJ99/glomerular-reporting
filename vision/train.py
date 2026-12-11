"""Fit the winning five-fold early-fusion probe on your own prepared development data.

Requires dev_cv_5fold.json, targets.npz, schema.json, crops_dev.parquet; feature
map JSON binds array basenames to your aligned embeddings. See README.md.
No WSI or report upload, upstream weight download, or job submission occurs.
"""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np
try:
    from .probe.train import train,calibrate_thresholds
except ImportError:
    from probe.train import train,calibrate_thresholds

READOUTS=['conchz__resize__features.npy','glopath__resize__cls.npy','conch__resize__noproj.npy']


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--features',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True,help='Numeric model artifacts only')
    p.add_argument('--private-work',type=Path,required=True,help='Private cohort-level fit outputs; keep out of releases')
    p.add_argument('--device',default='cuda');a=p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):raise ValueError('Model output must be empty')
    if a.output.resolve()==a.private_work.resolve():raise ValueError('Separate model output from private fit outputs')
    features=json.loads(a.features.read_text())
    if not set(READOUTS).issubset(features):raise ValueError('Feature map needs all three winning readouts')
    config=json.loads((Path(__file__).parent/'probe/configs/e32.json').read_text())
    config['readouts']=[{'arrays':[name],'view':'resize'} for name in READOUTS]
    config['device']=a.device;config['_export_dir']=str(a.output.resolve())
    os.environ['PER657_FEATURE_MAP']=str(a.features.resolve())
    a.output.mkdir(parents=True,exist_ok=True)
    train(config,a.inputs,a.private_work)
    oof=np.load(a.private_work/'oof_preds.npz',allow_pickle=False)
    gold=np.load(a.inputs/'targets.npz',allow_pickle=False)
    cuts=calibrate_thresholds(gold['presence'],oof['presence'])
    np.savez_compressed(a.output/'thresholds_refit.npz',thresholds=cuts)
    (a.output/'schema.json').write_text((a.inputs/'schema.json').read_text())
    receipt={'config':{k:v for k,v in config.items() if not k.startswith('_')},
             'input_sha256':{name:digest(a.inputs/name) for name in ('dev_cv_5fold.json','schema.json','targets.npz','crops_dev.parquet')},
             'feature_sha256':{name:digest(features[name]) for name in READOUTS},
             'artifact_sha256':{p.name:digest(p) for p in sorted(a.output.iterdir())}}
    (a.output/'training.json').write_text(json.dumps(receipt,indent=2)+'\n')

if __name__=='__main__':main()
