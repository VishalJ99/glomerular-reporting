#!/usr/bin/env python3
"""Invented geometric Aperio-style slides for the real-image software smoke.

No tissue, patient data, report text or models. Requires Pillow, NumPy and
tifffile. --verify additionally opens each fixture through OpenSlide.
"""
import argparse
import json
from pathlib import Path


def create(directory, verify=False):
    import numpy as np
    from PIL import Image, ImageDraw
    import tifffile
    directory = Path(directory).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=False)
    rows = []
    colours = [('H&E', 'he', (190, 120, 175)), ('PAS', 'pas', (165, 75, 145)), ('Jones', 'jones', (90, 90, 90))]
    description = 'Aperio Image Library v12.0.16\n512x512 [0,0 512x512] (256x256) JPEG/RGB Q=90|AppMag = 20|MPP = 0.5|Synthetic = geometric smoke fixture'
    for stain, name, colour in colours:
        image = Image.new('RGB', (512, 512), 'white')
        draw = ImageDraw.Draw(image)
        for index in range(4):
            start, end = 35 + index * 14, 475 - index * 14
            draw.rectangle((start, start, end, end), outline=colour, width=3)
        draw.ellipse((130, 150, 370, 390), fill=colour)
        draw.text((12, 12), 'SYNTHETIC GEOMETRY', fill='black')
        path = directory / (name + '.svs')
        tifffile.imwrite(path, np.asarray(image), tile=(256, 256), photometric='rgb', description=description, metadata=None)
        if verify:
            import openslide
            with openslide.OpenSlide(path) as slide:
                if slide.dimensions != (512, 512) or slide.properties.get('openslide.vendor') != 'aperio' or any(float(slide.properties[f'openslide.mpp-{axis}']) != .5 for axis in ('x', 'y')):
                    raise ValueError('Synthetic slide metadata did not round-trip through OpenSlide')
        rows.append({'path': path.name, 'stain': stain, 'boxes': [[100, 120, 400, 420]]})
    manifest = directory / 'input.json'
    manifest.write_text(json.dumps({'slides': rows}, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New fixture directory')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    print(create(args.output, args.verify))
