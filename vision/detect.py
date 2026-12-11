"""Licensed frozen two-stage e05 WSI inference with an externally supplied tissue mask.

Input JSON: {"slides":[{"path":"slide.svs","stain":"PAS","tissue_mask":"mask.json"},...]}
Masks use the locked foreground scorer's level-zero 512-pixel cell convention:
{"rule":{"cell_px_l0":512},"checked_regions":[{"cells":[[row,col],...]}]}.
The original trained UNI2-h verifier is required; it is not redistributed here.
"""
import argparse,json,tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
try:
    from .detector import train as model
    from .detector.tiles import write_rgb_tiles
    from .embedding.crops import Slide
    from .foreground import grid_document
except ImportError:
    from detector import train as model
    from detector.tiles import write_rgb_tiles
    from embedding.crops import Slide
    from foreground import grid_document

THRESHOLDS={'H&E':.44,'PAS':.50,'Jones':.82}

class TileSlide(Slide):
    def read(self,*a,**kw):return np.asarray(super().read(*a,**kw))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--stage1',type=Path,required=True)
    p.add_argument('--licensed-stage2',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True);p.add_argument('--device',default='cuda')
    p.add_argument('--full-slide',action='store_true',help='Scan every native cell: distinct slower ungated route')
    a=p.parse_args();cfg=json.loads((Path(__file__).parent/'detector/e05.json').read_text())
    first=torch.load(a.stage1,map_location='cpu',weights_only=True)
    second=torch.load(a.licensed_stage2,map_location='cpu',weights_only=True)
    if set(second)!= {'state_dict','config'}:raise ValueError('Expected original licensed stage2 checkpoint')
    if second['config']!=cfg:raise ValueError('Stage2 does not match frozen e05 configuration')
    detector=model.FPNCenterNet(cfg['backbone'],cfg['fpn_dim'],pretrained=False)
    verifier=model.UNI2Verifier(unfreeze=cfg['s2_unfreeze'],pretrained=False)
    detector.load_state_dict(first,strict=True);verifier.load_state_dict(second['state_dict'],strict=True)
    detector.eval().to(a.device);verifier.eval().to(a.device)
    output={'slides':[]};a.work.mkdir(parents=True,exist_ok=True)
    document=json.loads(a.input.read_text())
    for i,entry in enumerate(document['slides']):
        stain=entry['stain']
        if stain not in THRESHOLDS:raise ValueError('Expected H&E, PAS or Jones')
        with tempfile.TemporaryDirectory(prefix='detector-',dir=a.work) as tmp:
            path=Path(tmp)/'slide.h5'
            with TileSlide(entry['path']) as slide:
                if a.full_slide:
                    import math
                    mask={'rule':{'cell_px_l0':512},'checked_regions':[{'cells':[[r,c] for r in range(math.ceil(slide.dims0[1]/512)) for c in range(math.ceil(slide.dims0[0]/512))]}]}
                elif entry.get('foreground_grid'):
                    mask=grid_document(entry['foreground_grid'])
                    if tuple(mask['slide_dimensions'])!=slide.dims0:raise ValueError('Foreground grid belongs to different slide dimensions')
                else:
                    mask=json.loads(Path(entry['tissue_mask']).read_text())
                if mask['rule']['cell_px_l0']!=512:raise ValueError('Expected 512-pixel level-zero mask cells')
                mask_path=Path(tmp)/'mask.json';mask_path.write_text(json.dumps(mask))
                patch=tuple(max(1,round(512/mpp)) for mpp in slide.mpp0)
                write_rgb_tiles(path,slide,mask_path,patch,patch,{'mpp':1.,'tile':512})
            data=model.SlideStore(Path(tmp)).load('slide')
            with torch.inference_mode(),ThreadPoolExecutor(8) as pool:
                rows=model.detect_slide(detector,verifier,data,cfg,torch.device(a.device),pool) if data['core'] else []
            boxes=[[x-w/2,y-h/2,x+w/2,y+h/2] for x,y,w,h,score in rows if score>=THRESHOLDS[stain]]
            output['slides'].append({'path':entry['path'],'stain':stain,'boxes':boxes})
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(output,indent=2)+'\n')

if __name__=='__main__':main()
