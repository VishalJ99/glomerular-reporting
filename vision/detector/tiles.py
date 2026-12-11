import json,math,io

def tissue_tiles(mask_path, dimensions, patch, stride):
    mask = json.loads(mask_path.read_text())
    size = mask["rule"]["cell_px_l0"]
    px, py = patch
    sx, sy = stride
    width, height = dimensions
    tiles = set()
    for region in mask["checked_regions"]:
        for row, col in region["cells"]:
            # Mask cells are [row, col]; include every tile with positive-area overlap.
            x, y = col * size, row * size
            if x >= width or y >= height:
                continue
            x0, y0 = max(0, (x - px) // sx + 1), max(0, (y - py) // sy + 1)
            x1 = (min(x + size, width) - 1) // sx + 1
            y1 = (min(y + size, height) - 1) // sy + 1
            tiles.update((c * sx, r * sy) for r in range(y0, y1) for c in range(x0, x1))
    return sorted(tiles, key=lambda xy: (xy[1], xy[0]))

def dilated_tissue_tiles(mask_path, dimensions, patch, stride):
    """Tissue tiles plus their 8-neighbour context ring; return (coords, is_core)."""
    sx, sy = stride
    width, height = dimensions
    core = set(tissue_tiles(mask_path, dimensions, patch, stride))
    tiles = set(core)
    for x, y in core:
        c, r = x // sx, y // sy
        tiles.update(((c + dc) * sx, (r + dr) * sy) for dc in (-1, 0, 1) for dr in (-1, 0, 1)
                     if 0 <= (c + dc) * sx < width and 0 <= (r + dr) * sy < height)
    coords = sorted(tiles, key=lambda xy: (xy[1], xy[0]))
    return coords, [int(xy in core) for xy in coords]

def read_tile_best_level(slide, x, y, patch, target_mpp, out_side):
    """Read a level-0 region from the coarsest adequate stored level as an out_side RGB image."""
    from PIL import Image

    width, height = slide.dims0
    k = 0
    for level, (wk, hk) in enumerate(slide.levels):
        if max(slide.mpp0[0] * width / wk, slide.mpp0[1] * height / hk) <= target_mpp * 1.08:
            k = level
    wk, hk = slide.levels[k]
    sx, sy = wk / width, hk / height
    bx0, by0 = x * sx, y * sy
    bx1, by1 = (x + patch[0]) * sx, (y + patch[1]) * sy
    rx0, ry0 = math.floor(bx0), math.floor(by0)
    rx1, ry1 = math.ceil(bx1), math.ceil(by1)
    arr = slide.read(k, rx0, ry0, max(1, rx1 - rx0), max(1, ry1 - ry0))
    return Image.fromarray(arr).resize((out_side, out_side), Image.Resampling.BILINEAR,
                                       box=(bx0 - rx0, by0 - ry0, bx1 - rx0, by1 - ry0))

def read_tile(slide, x, y, patch, target_mpp, out_side):
    if hasattr(slide, "read_region_level0"):
        return slide.read_region_level0(x, y, patch, target_mpp, out_side)
    return read_tile_best_level(slide, x, y, patch, target_mpp, out_side)

def write_rgb_tiles(path, slide, mask_path, patch, stride, config):
    """Cache core and context-ring tiles as JPEG bytes instead of embeddings."""
    import h5py
    import numpy as np

    coords, is_core = dilated_tissue_tiles(mask_path, slide.dims0, patch, stride)
    side = config["tile"]
    with h5py.File(path, "w") as h5:
        h5.attrs.update(patch_size_level0=patch, stride_level0=stride, target_mpp=config["mpp"],
                        slide_dimensions=slide.dims0, mpp0=slide.mpp0, tile_px=side, format="jpeg95")
        h5["coords"] = np.asarray(coords, dtype=np.int64).reshape(-1, 2)
        h5["grid_rc"] = np.asarray([(y // stride[1], x // stride[0]) for x, y in coords],
                                   dtype=np.int32).reshape(-1, 2)
        h5["is_core"] = np.asarray(is_core, dtype=np.uint8)
        h5["valid"] = np.ones(len(coords), dtype=np.uint8)
        jpegs = h5.create_dataset("jpegs", (len(coords),), dtype=h5py.vlen_dtype(np.uint8))
        for index, (x, y) in enumerate(coords):
            buf = io.BytesIO()
            image = read_tile(slide, x, y, patch, config["mpp"], side)
            image.save(buf, format="JPEG", quality=95, subsampling=0)
            jpegs[index] = np.frombuffer(buf.getvalue(), dtype=np.uint8)
        h5.attrs["complete"] = True
