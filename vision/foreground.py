"""Original foreground-grid conversion; no replacement foreground model."""
import argparse,json,math
from pathlib import Path
CELL=512

def read_grid(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        dims = tuple(int(d) for d in data["slide_dimensions"])
        if len(dims) != 2 or min(dims) <= 0:
            raise ValueError(f"Invalid PER-545 slide dimensions: {path}")
        coverage = data["evaluated"]
        probabilities = data["probabilities"]
        expected = math.ceil(dims[1] / CELL), math.ceil(dims[0] / CELL)
        if (int(data["grid_step_level0"]) != CELL or coverage.dtype != np.bool_
                or coverage.shape != expected or probabilities.shape != (*expected, 3)):
            raise ValueError(f"Invalid PER-545 native grid: {path}")
        general = probabilities[:, :, 0]
        scored = general[coverage]
        if not np.isfinite(scored).all() or (scored < 0).any() or (scored > 1).any():
            raise ValueError(f"Invalid evaluated general probabilities: {path}")
        return np.where(coverage, general, np.nan), coverage, dims

def mask_document(fg, dimensions):
    """Same morphology as locked cores.core_labels + tissue_regions_whole.masks."""
    import numpy as np
    from scipy import ndimage

    mask = np.isfinite(fg) & (fg >= .5)
    if mask.any():
        mask = ndimage.binary_closing(np.pad(mask, 1), structure=np.ones((3, 3), bool))[1:-1, 1:-1]
        mask = ndimage.binary_fill_holes(mask)
    mask = ndimage.binary_dilation(mask, structure=np.ones((3, 3), bool))
    return {"rule": {"cell_px_l0": 512, "fg_threshold": .5, "close_cells": 1,
                     "fill_holes": True, "dilate_cells": 1},
            "checked_regions": [{"source": "mask_component", "id": 1,
                                  "cells": np.argwhere(mask).tolist()}]}, mask

def grid_document(path):
    import numpy as np
    path=Path(path)
    with np.load(path,allow_pickle=False) as data:
        if 'probabilities' in data:
            fg,_,dims=read_grid(path)
        elif 'fg' in data:
            fg=data['fg']
            dims=tuple(map(int,data['slide_dimensions'])) if 'slide_dimensions' in data else (int(data['slide_w']),int(data['slide_h']))
            if len(dims)!=2 or min(dims)<=0:raise ValueError('Invalid slide dimensions')
            if fg.shape!=(math.ceil(dims[1]/512),math.ceil(dims[0]/512)) or not np.isfinite(fg).all() or (fg<0).any() or (fg>1).any():
                raise ValueError('Expected complete native 512-pixel foreground grid')
        else:raise ValueError('Unsupported foreground grid format')
    document,_=mask_document(fg,dims)
    document['slide_dimensions']=list(dims)
    return document


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--grid',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(grid_document(a.grid),indent=2)+'\n')

if __name__=='__main__':main()
