"""Reviewed WSI boxes or already extracted RGB crops -> aligned winning embeddings.

Input JSON: {"slides":[{"path":"slide.svs","stain":"PAS","boxes":[[x0,y0,x1,y1],...]}]}
Coordinates are native level-zero pixels. Alternatively {"crops":[{"path":"crop.png",
"stain":"PAS"},...]}; prepared crops must already use the study physical field of view.
Slides are opened one at a time; no level-zero whole-slide image is materialised.
"""
import argparse,json
from pathlib import Path
import numpy as np
try:
    from .embedding.models import Encoder,read_lock
    from .embedding.crops import Slide,read_crop
except ImportError:
    from embedding.models import Encoder,read_lock
    from embedding.crops import Slide,read_crop

STAINS={'H&E':0,'PAS':1,'Jones':2}


def batches(document,batch_size):
    from PIL import Image
    images=[];stains=[]
    for entry in document.get('crops',[]):
        if entry['stain'] not in STAINS:raise ValueError('Expected H&E, PAS or Jones')
        with Image.open(entry['path']) as im:images.append(im.convert('RGB'))
        stains.append(STAINS[entry['stain']])
        if len(images)==batch_size:yield images,stains;images=[];stains=[]
    for entry in document.get('slides',[]):
        if entry['stain'] not in STAINS:raise ValueError('Expected H&E, PAS or Jones')
        with Slide(entry['path']) as slide:
            for b in entry['boxes']:
                if len(b)!=4 or not all(np.isfinite(b)) or b[2]<=b[0] or b[3]<=b[1]:raise ValueError('Invalid box')
                # The detection box is grown to >=206 um in each axis, then 10% square margin.
                cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
                w=max((b[2]-b[0])*slide.mpp0[0],206.)
                h=max((b[3]-b[1])*slide.mpp0[1],206.)
                row={'x0':cx-w/slide.mpp0[0]/2,'x1':cx+w/slide.mpp0[0]/2,
                     'y0':cy-h/slide.mpp0[1]/2,'y1':cy+h/slide.mpp0[1]/2,'crop_side_um':1.10*max(w,h)}
                images.append(read_crop(slide,row));stains.append(STAINS[entry['stain']])
                if len(images)==batch_size:yield images,stains;images=[];stains=[]
    if images:yield images,stains


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True)
    p.add_argument('--models-lock',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--batch-size',type=int,default=16)
    a=p.parse_args()
    if a.batch_size<1:raise ValueError('Batch size must be positive')
    document=json.loads(a.input.read_text());lock=read_lock(a.models_lock)
    # One encoder at a time keeps the three-backbone peak footprint bounded.
    results={};stains_reference=None
    for name,readout in [('conchz','features'),('glopath','cls'),('conch','noproj')]:
        encoder=Encoder(name,lock,a.device);arrays=[];all_stains=[]
        for images,stains in batches(document,a.batch_size):
            arrays.append(encoder.encode(images)[readout]);all_stains.extend(stains)
        if not arrays:raise ValueError('No reviewed glomerulus boxes/crops supplied')
        if stains_reference is not None and all_stains!=stains_reference:raise ValueError('Crop order changed')
        stains_reference=all_stains;results[name]=np.concatenate(arrays);del encoder
        if a.device.startswith('cuda'):
            import torch;torch.cuda.empty_cache()
    results['stain']=np.asarray(stains_reference,dtype=np.int8)
    a.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.output,**results)

if __name__=='__main__':main()
