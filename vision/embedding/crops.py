"""Patch-window readers; coordinates match the native scanner level-zero grid."""
import math
from importlib.metadata import version

from PIL import Image


class Slide:
    def __init__(self, path):
        self.path = str(path)
        if self.path.lower().endswith('.isyntax'):
            if tuple(int(x) for x in version('pyisyntax').split('.')[:3]) < (0, 1, 7):
                raise RuntimeError('pyisyntax >= 0.1.7 required for correct physical metadata')
            from isyntax import ISyntax
            self.kind = 'isyntax'
            self.s = ISyntax.open(self.path)
            self.mpp0 = (float(self.s.mpp_x), float(self.s.mpp_y))
        else:
            import openslide
            self.kind = 'openslide'
            self.s = openslide.OpenSlide(self.path)
            self.mpp0 = tuple(float(self.s.properties[f'openslide.mpp-{axis}']) for axis in ('x', 'y'))
        self.dims0 = tuple(self.s.dimensions)
        self.levels = [tuple(v) for v in self.s.level_dimensions]
        if not all(math.isfinite(v) and v > 0 for v in self.mpp0):
            self.close()
            raise ValueError('Invalid slide physical resolution')

    def close(self):
        self.s.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def read(self, k, x, y, w, h):
        """RGB window, all coordinates in selected level grid; white outside slide."""
        W, H = self.levels[k]
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x+w), min(H, y+h)
        out = Image.new('RGB', (w, h), 'white')
        if x1 <= x0 or y1 <= y0:
            return out
        if self.kind == 'isyntax':
            im = Image.fromarray(self.s.read_region(x0, y0, x1-x0, y1-y0, level=k)[:, :, :3])
        else:
            ds = self.s.level_downsamples[k]
            im = self.s.read_region((round(x0*ds), round(y0*ds)), k, (x1-x0, y1-y0))
            bg = Image.new('RGB', im.size, 'white')
            bg.paste(im, mask=im.getchannel('A'))
            im = bg
        out.paste(im, (x0-x, y0-y))
        return out


def _read_window(slide, row, L):
    """Square RGB crop on a 0.5 um lattice, from nearest finer stored level.

    Side is rounded to whole output pixels (at most .25 um deviation from the
    requested side). Centre is preserved as a floating-point native coordinate.
    """
    side = L * .5
    cx = (float(row['x0']) + float(row['x1'])) / 2
    cy = (float(row['y0']) + float(row['y1'])) / 2
    w0, h0 = slide.dims0
    eligible = [i for i, (w, h) in enumerate(slide.levels)
                if slide.mpp0[0]*w0/w <= .5 and slide.mpp0[1]*h0/h <= .5]
    k = eligible[-1] if eligible else 0
    wk, hk = slide.levels[k]
    sx, sy = wk/w0, hk/h0
    halfx, halfy = side/slide.mpp0[0]/2, side/slide.mpp0[1]/2
    box = ((cx-halfx)*sx, (cy-halfy)*sy, (cx+halfx)*sx, (cy+halfy)*sy)
    x, y = math.floor(box[0]), math.floor(box[1])
    w, h = math.ceil(box[2])-x, math.ceil(box[3])-y
    im = slide.read(k, x, y, w, h)
    return im.resize((L, L), Image.Resampling.LANCZOS,
                     box=(box[0]-x, box[1]-y, box[2]-x, box[3]-y))


def read_crop(slide, row):
    return _read_window(slide, row, round(float(row['crop_side_um'])/.5))


def read_crop_and_tiles(slide, row):
    """Read tissue once covering both arms, preserving their common centre."""
    L = round(float(row['crop_side_um'])/.5)
    N = max(L, int(row['k'])*224)
    window = _read_window(slide, row, N)
    start = (N-L)/2
    crop = window if L == N else window.resize(
        (L,L), Image.Resampling.LANCZOS, box=(start,start,start+L,start+L))
    return crop, crop_tiles(window,row)


def crop_tiles(image, row):
    """Centred non-overlapping 224-pixel tiles; fractional centres use Lanczos."""
    k = int(row['k'])
    side = k*224
    # Integer lattices can differ by half a pixel. Extend a white canvas and
    # use float crop boxes so both arms preserve exactly the same centre.
    pad = max(1, math.ceil((side-image.width)/2)+1)
    canvas = Image.new('RGB', (image.width+2*pad, image.height+2*pad), 'white')
    canvas.paste(image, (pad, pad))
    x0 = pad + (image.width-side)/2
    y0 = pad + (image.height-side)/2
    return [canvas.resize((224, 224), Image.Resampling.LANCZOS,
                          box=(x0+c*224, y0+r*224, x0+(c+1)*224, y0+(r+1)*224))
            for r in range(k) for c in range(k)]


def read_tiles(slide, row):
    return read_crop_and_tiles(slide, row)[1]
