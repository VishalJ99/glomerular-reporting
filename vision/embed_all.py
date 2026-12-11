"""Extract any of the eight study encoders with original model-card transforms.

Shares physical WSI crop construction with vision.embed. Requires caller-staged
hash-checked checkpoints and source packages; performs no model downloads.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .embed import batches
from .embedding.models import Encoder,read_lock,SPECS

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--models-lock',type=Path,required=True)
    parser.add_argument('--encoders',nargs='+',choices=list(SPECS),default=list(SPECS))
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.batch_size<1:raise ValueError('Batch size must be positive')
    document=json.loads(args.input.read_text());lock=read_lock(args.models_lock)
    arrays={};reference=None
    for name in args.encoders:
        encoder=Encoder(name,lock,args.device);pieces={k:[] for k in SPECS[name]['dims']};stains=[]
        for images,ids in batches(document,args.batch_size):
            result=encoder.encode(images)
            for key,value in result.items():pieces[key].append(value)
            stains.extend(ids)
        if not stains:raise ValueError('No crops supplied')
        if reference is not None and stains!=reference:raise ValueError('Crop order changed')
        reference=stains
        for key,parts in pieces.items():arrays[name+'__'+key]=np.concatenate(parts)
        del encoder
        if args.device.startswith('cuda'):
            import torch;torch.cuda.empty_cache()
    arrays['stain']=np.asarray(reference,dtype=np.int8)
    np.savez_compressed(args.output,**arrays)

if __name__=='__main__':main()
