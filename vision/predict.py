"""One biopsy's aligned multi-stain crop embeddings -> structured-probe probabilities.

NPZ inputs: conchz [N,768], glopath [N,768], conch [N,512] float arrays,
stain [N] integers (0=H&E, 1=PAS, 2=Jones). Every row is one glomerulus.
No identifiers or paths are embedded in the output NPZ.
"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
try:
    from .probe.train import _build_mil_model,unpack_mil_predictions
except ImportError:
    from probe.train import _build_mil_model,unpack_mil_predictions


def stain_predict(x,folder,fold,stain,device='cpu'):
    name=f'fold{fold}-stain{stain}'
    state=torch.load(folder/(name+'.pt'),map_location=device,weights_only=True)
    if not state or not all(isinstance(k,str) and torch.is_tensor(v) for k,v in state.items()):
        raise ValueError('Expected tensor-only checkpoint')
    meta=json.loads((folder/(name+'.json')).read_text())
    active=state['active_columns'];prior=state['prior']
    model=_build_mil_model(meta['in_features'],len(active),torch.logit(prior[active]),
                           state['focal'],state['regimes'],meta['median_bag'],0,
                           meta['model_config'],None).to(device)
    model.load_state_dict({k[6:]:v for k,v in state.items() if k.startswith('model.')},strict=True)
    model.eval();z=torch.as_tensor(x,device=device,dtype=torch.float32).clone()
    n=meta['n_std_cols'];z[:,:n]=(z[:,:n]-state['mean'])/state['std']
    with torch.inference_mode():
        out=model.forward_outputs(z,torch.zeros(len(z),device=device,dtype=torch.long),1,
                                  weights=None,bag_extra=None,infer=True)['prob'].clamp(1e-7,1-1e-7)
    full=prior.clone();full[active]=out[0]
    return full.cpu().numpy()


def predict(features,stains,folder,device='cpu',thresholds='original'):
    folder=Path(folder);features=np.asarray(features,dtype=np.float32);stains=np.asarray(stains)
    if features.ndim!=2 or features.shape[1]!=2048 or len(features)==0:
        raise ValueError('Expected at least one crop with 2048 concatenated dimensions')
    if stains.shape!=(len(features),) or stains.dtype.kind not in 'iu' or not np.isin(stains,[0,1,2]).all():
        raise ValueError('Stain must contain integers 0=H&E,1=PAS,2=Jones, one per crop')
    if not np.isfinite(features).all():raise ValueError('Non-finite embeddings')
    schema=json.loads((folder/'schema.json').read_text());k=len(schema['keys'])
    fold_outputs=[]
    for fold in range(5):
        probabilities=[stain_predict(features[stains==st],folder,fold,st,device) for st in range(3) if np.any(stains==st)]
        raw=np.mean(probabilities,axis=0)[None,:]
        p,c,a=unpack_mil_predictions(raw,k,anchor_mode='cumulative',ordinal_post='min_accum')
        fold_outputs.append((p,c,a))
    out={key:np.mean([p[j] for p in fold_outputs],axis=0) for j,key in enumerate(('presence','cumulative','anchors'))}
    if thresholds not in ('original','refit'):raise ValueError('Unknown threshold preset')
    threshold=np.load(folder/f'thresholds_{thresholds}.npz',allow_pickle=False)['thresholds']
    if threshold.shape!=(k,) or not np.isfinite(threshold).all():raise ValueError('Threshold/schema mismatch')
    out['thresholds']=threshold[None,:]
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--embeddings',type=Path,required=True);p.add_argument('--models',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cpu')
    p.add_argument('--thresholds',choices=['original','refit'],default='original',help='Original published dev cuts (default) or recovered-fit dev cuts')
    a=p.parse_args()
    with np.load(a.embeddings,allow_pickle=False) as d:
        arrays=[d[n] for n in ('conchz','glopath','conch')]
        for x,dim in zip(arrays,(768,768,512)):
            if x.ndim!=2 or x.shape[1]!=dim:raise ValueError('Encoder readout dimension mismatch')
        features=np.concatenate(arrays,axis=1);out=predict(features,d['stain'],a.models,a.device,a.thresholds)
    a.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.output,**out)

if __name__=='__main__':main()
