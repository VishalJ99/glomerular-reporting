"""Two-stage glomerulus detector on 1.0 mpp RGB tiles.

Stage 1, a ConvNeXt FPN CenterNet with an auxiliary elliptical mask, proposes boxes. Stage 2, a UNI2-h verifier,
rescores a centred ROI around each one. It is trained on the labelled boxes against random background and against
Stage-1 false positives mined with an early-epoch snapshot. The two scores are fused in log-odds.

Pixel units: "level-0" is the slide's native grid; "px" is the cached tile grid (scale = tile_px / stride_level0);
"grid" is the stride-4 output grid, where grid point g sits at crop pixel 4g for targets and decoding.
Boxes are (centre x, centre y, width, height).
"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy
import gzip
import io
import json
import math
import os
import time

import cv2
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")  # before h5py: no lock contention on the shared NFS tile cache
import h5py
import numpy as np
import timm
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import nms

from .evaluate import inside, prepare_regions

RUN_MINUTES = 95
FEATURE_CACHE = "rgb-tiles__1.0__512__512"

OUTPUT_STRIDE = 4
CELL_LEVEL0 = 512  # side of a complete-label region cell, as in evaluate.inside
WINDOW = 512
INFERENCE_BATCH = 64
ROI_BATCH = 128
MINE_STRIDE = 448
STAGE1_STOP_MINUTES = 38  # training stops this long after the run starts
STAGE2_STOP_MINUTES = 72
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def decode_jpeg(data):
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode a cached JPEG tile")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class SlideStore:
    """Read one slide's tile cache, keeping the tiles JPEG-compressed in RAM."""

    def __init__(self, features):
        self.features = features

    def load(self, slide):
        # Read the file before h5py takes its global lock, so threads wait on the network in parallel.
        raw = (self.features / f"{slide}.h5").read_bytes()
        with h5py.File(io.BytesIO(raw), "r") as h5:
            coords = h5["coords"][:]
            grid_rc = h5["grid_rc"][:]
            is_core = h5["is_core"][:]
            jpegs = h5["jpegs"][:]
            patch = np.broadcast_to(h5.attrs["patch_size_level0"], (2,))
            stride = np.broadcast_to(h5.attrs["stride_level0"], (2,))
            tile_px = int(h5.attrs["tile_px"])
            dimensions = tuple(int(v) for v in h5.attrs["slide_dimensions"])
        if not np.array_equal(patch, stride) or not np.array_equal(coords, grid_rc[:, ::-1] * stride):
            raise ValueError(f"{slide}: tiles must form a non-overlapping grid")
        keys = [(int(r), int(c)) for r, c in grid_rc]
        return dict(tiles={key: jpeg.tobytes() for key, jpeg in zip(keys, jpegs)},
                    core=[key for key, flag in zip(keys, is_core) if flag == 1], tile_px=tile_px,
                    scale_x=tile_px / float(stride[0]), scale_y=tile_px / float(stride[1]),
                    slide_dimensions=dimensions)

    @staticmethod
    def assemble_crop(slide_data, x0_px, y0_px, crop_px, cache=None):
        """Return a square RGB crop; areas without a cached tile are white. cache holds decoded tiles."""
        size = slide_data["tile_px"]
        crop = np.full((crop_px, crop_px, 3), 255, dtype=np.uint8)
        for r in range(y0_px // size, (y0_px + crop_px - 1) // size + 1):
            for c in range(x0_px // size, (x0_px + crop_px - 1) // size + 1):
                if (r, c) not in slide_data["tiles"]:
                    continue
                tile = cache[r, c] if cache is not None else decode_jpeg(slide_data["tiles"][r, c])
                left, right = max(x0_px, c * size), min(x0_px + crop_px, (c + 1) * size)
                top, bottom = max(y0_px, r * size), min(y0_px + crop_px, (r + 1) * size)
                crop[top - y0_px:bottom - y0_px, left - x0_px:right - x0_px] = \
                    tile[top - r * size:bottom - r * size, left - c * size:right - c * size]
        return crop


def cell_grid(cells):
    """Boolean [row, col] lookup for a set of level-0 region cells."""
    if not cells:
        return np.zeros((0, 0), dtype=bool)
    rows, cols = np.asarray(sorted(cells)).T
    grid = np.zeros((rows.max() + 1, cols.max() + 1), dtype=bool)
    grid[rows, cols] = True
    return grid


def region_mask(slide_data, x0_px, y0_px, raw_size, grid_size):
    """Mark output-grid pixel centres inside the complete-label region (same half-open rules as evaluate.inside)."""
    offsets = (np.arange(grid_size) + 0.5) * (raw_size / grid_size)
    x = (x0_px + offsets) / slide_data["scale_x"]
    y = (y0_px + offsets) / slide_data["scale_y"]
    cells = slide_data["cells"]
    rows = np.floor(y / CELL_LEVEL0).astype(np.int64)
    cols = np.floor(x / CELL_LEVEL0).astype(np.int64)
    in_rows = (rows >= 0) & (rows < cells.shape[0])
    in_cols = (cols >= 0) & (cols < cells.shape[1])
    mask = np.zeros((grid_size, grid_size), dtype=bool)
    mask[np.ix_(in_rows, in_cols)] = cells[np.ix_(rows[in_rows], cols[in_cols])]
    for left, top, right, bottom in slide_data["rectangles"]:
        mask |= np.outer((y >= top) & (y < bottom), (x >= left) & (x < right))
    return mask


def d4_transform(image, mask, boxes, turns, flip):
    """Apply counter-clockwise quarter turns, then a horizontal flip, to a square image, its mask and boxes."""
    side = image.shape[0]
    image, mask = np.rot90(image, turns), np.rot90(mask, turns)
    boxes = boxes.copy()
    for _ in range(turns):
        cx, cy, w, h = boxes.T
        boxes = np.stack([cy, side - cx, h, w], axis=1)
    if flip:
        image, mask = image[:, ::-1], mask[:, ::-1]
        boxes[:, 0] = side - boxes[:, 0]
    return np.ascontiguousarray(image), np.ascontiguousarray(mask), boxes


def photometric(image, rng, brightness):
    values = image.astype(np.float32)
    if brightness:
        values = values * rng.uniform(0.8, 1.2) + rng.uniform(-15, 15)
    values *= rng.uniform(0.90, 1.10, size=3).astype(np.float32)
    hsv = cv2.cvtColor(np.clip(values, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    hsv[..., 0] = (hsv[..., 0].astype(np.int16) + rng.integers(-6, 7)) % 180
    hsv[..., 1] = np.clip(hsv[..., 1].astype(np.float32) * rng.uniform(0.75, 1.25), 0, 255).astype(np.uint8)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if rng.random() < 0.15:
        kernel = int(rng.choice((3, 5)))
        image = cv2.GaussianBlur(image, (kernel, kernel), 0)
    return image


def augment_colour(image, rng):
    """Occasional mild pale washout, then mild photometric changes; a washed-out image is not brightened further."""
    washed_out = rng.random() < 0.15
    if washed_out:
        table = 255 * (np.arange(256) / 255) ** rng.uniform(0.50, 0.80)
        image = cv2.LUT(image, np.rint(table).astype(np.uint8))
    if rng.random() < 0.8:
        image = photometric(image, rng, brightness=not washed_out)
    return image


def build_targets(boxes, grid_size):
    """Heatmap, box regression (with its mask) and elliptical mask targets for boxes in crop pixels.

    A box centred outside the grid adds its ellipse and a heatmap tail capped below 1, with no peak or regression.
    """
    shape = (grid_size, grid_size)
    heatmap = np.zeros((1, *shape), dtype=np.float32)
    regression = np.zeros((4, *shape), dtype=np.float32)
    regression_mask = np.zeros((1, *shape), dtype=np.float32)
    ellipses = np.zeros((1, *shape), dtype=np.float32)
    nearest = np.full(shape, np.inf)
    axis = np.arange(grid_size, dtype=np.float32)
    for cx, cy, w, h in boxes / OUTPUT_STRIDE:
        ix, iy = math.floor(cx), math.floor(cy)
        centred = 0 <= cx < grid_size and 0 <= cy < grid_size
        sx, sy = np.clip((0.16 * w, 0.16 * h), 2.5, 10.0)
        gaussian = np.outer(np.exp(-(axis - iy) ** 2 / (2 * sy ** 2)), np.exp(-(axis - ix) ** 2 / (2 * sx ** 2)))
        np.maximum(heatmap[0], gaussian if centred else np.minimum(gaussian, 0.95), out=heatmap[0])
        rx, ry = max(w / 2, 1.5), max(h / 2, 1.5)
        ellipses[0][((axis[None, :] - cx) / rx) ** 2 + ((axis[:, None] - cy) / ry) ** 2 <= 1] = 1
        if not centred:
            continue
        for py in range(max(iy - 1, 0), min(iy + 2, grid_size)):
            for px in range(max(ix - 1, 0), min(ix + 2, grid_size)):
                distance = (px - cx) ** 2 + (py - cy) ** 2
                if distance < nearest[py, px]:
                    nearest[py, px] = distance
                    regression[:, py, px] = math.log(w), math.log(h), cx - px, cy - py
                    regression_mask[0, py, px] = 1
    return heatmap, regression, regression_mask, ellipses


def training_slides(data, store, names):
    """Load tile caches, complete-label regions and the training boxes inside those regions.

    "boxes" holds those in-region boxes in px; "all_boxes" holds every labelled box of the slide in level-0.
    """
    boxes = defaultdict(list)
    with (data / "train_boxes.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            boxes[row["slide"]].append(row)
    with gzip.open(data / "train_regions.json.gz", "rt") as stream:
        regions = prepare_regions(json.load(stream), names, "merged")
    with ThreadPoolExecutor(max_workers=8) as pool:
        slides = list(pool.map(store.load, names))
    for name, slide in zip(names, slides):
        region = regions[name]
        sx, sy, size = slide["scale_x"], slide["scale_y"], slide["tile_px"]
        kept = [(b["x"] * sx, b["y"] * sy, b["w"] * sx, b["h"] * sy) for b in boxes[name] if inside(b, region)]
        slide["boxes"] = np.asarray(kept, dtype=np.float64).reshape(-1, 4)
        slide["all_boxes"] = np.asarray([(b["x"], b["y"], b["w"], b["h"]) for b in boxes[name]],
                                        dtype=np.float64).reshape(-1, 4)
        slide["region"] = region
        slide["cells"] = cell_grid(region["cells"])
        slide["rectangles"] = region["rectangles"]
        # Background crop centres: region cells, else core tiles, else (no core tiles) rectangle centres.
        centres = [((c + 0.5) * CELL_LEVEL0 * sx, (r + 0.5) * CELL_LEVEL0 * sy) for r, c in sorted(region["cells"])]
        centres = centres or [((c + 0.5) * size, (r + 0.5) * size) for r, c in slide["core"]]
        slide["centres"] = centres or [((x0 + x1) / 2 * sx, (y0 + y1) / 2 * sy)
                                       for x0, y0, x1, y1 in region["rectangles"]]
    return slides


class GlomCropDataset(Dataset):
    """Randomly sampled, augmented training crops; the item index is ignored."""

    def __init__(self, slides, samples, crop_px, pos_fraction):
        self.slides, self.samples, self.crop_px, self.pos_fraction = slides, samples, crop_px, pos_fraction
        self.positives = [(i, j) for i, slide in enumerate(slides) for j in range(len(slide["boxes"]))]
        self.positive_slides = [i for i, slide in enumerate(slides) if len(slide["boxes"])]
        if not self.positives:
            raise ValueError("No training boxes inside complete-label regions")
        self.rng = None

    def __len__(self):
        return self.samples

    def __getitem__(self, index):
        if self.rng is None:  # created inside the worker, whose torch seed is unique
            self.rng = np.random.default_rng(torch.initial_seed())
        rng, crop_px = self.rng, self.crop_px
        if rng.random() < self.pos_fraction:
            if rng.random() < 0.5:
                slide = self.slides[self.positive_slides[rng.integers(len(self.positive_slides))]]
                box = rng.integers(len(slide["boxes"]))
            else:
                i, box = self.positives[rng.integers(len(self.positives))]
                slide = self.slides[i]
            centre, jitter = slide["boxes"][box, :2], 180
        else:
            slide = self.slides[rng.integers(len(self.slides))]
            centre, jitter = slide["centres"][rng.integers(len(slide["centres"]))], 256
        cx, cy = centre + rng.uniform(-jitter, jitter, size=2)
        raw_size = max(64, int(round(crop_px / rng.uniform(0.75, 1.25))))
        x0, y0 = int(round(cx - raw_size / 2)), int(round(cy - raw_size / 2))
        image = SlideStore.assemble_crop(slide, x0, y0, raw_size)
        image = cv2.resize(image, (crop_px, crop_px), interpolation=cv2.INTER_LINEAR)
        mask = region_mask(slide, x0, y0, raw_size, crop_px // OUTPUT_STRIDE)
        boxes = (slide["boxes"] - (x0, y0, 0, 0)) * (crop_px / raw_size)
        centres, sizes = boxes[:, :2], boxes[:, 2:]
        keep = ((centres + sizes / 2 > 0) & (centres - sizes / 2 < crop_px) & (sizes >= 6.0)).all(axis=1)
        image, mask, boxes = d4_transform(image, mask, boxes[keep], int(rng.integers(4)), rng.random() < 0.5)
        image = augment_colour(image, rng)
        targets = build_targets(boxes, crop_px // OUTPUT_STRIDE)
        # Images stay uint8 until normalise() on the GPU.
        return (torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))),
                *map(torch.from_numpy, targets), torch.from_numpy(mask[None]))


def normalise(images):
    """ImageNet normalisation of a uint8 NCHW batch, on its device."""
    mean = torch.tensor(MEAN, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=images.device).view(1, 3, 1, 1)
    return (images.float() / 255 - mean) / std


def conv_block(inputs, outputs, groups):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1), nn.GroupNorm(groups, outputs), nn.GELU())


def upsample(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class FPNCenterNet(nn.Module):
    def __init__(self, backbone, fpn_dim=256, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=True,
                                          out_indices=(0, 1, 2, 3))
        channels = self.backbone.feature_info.channels()
        self.lateral = nn.ModuleList(nn.Conv2d(c, fpn_dim, 1) for c in channels)
        self.smooth = nn.ModuleList(conv_block(fpn_dim, fpn_dim, 32) for _ in channels)
        self.fuse = conv_block(fpn_dim, fpn_dim, 32)
        self.heads = nn.ModuleDict({
            name: nn.Sequential(conv_block(fpn_dim, 128, 16), nn.Conv2d(128, outputs, 1))
            for name, outputs in (("hm", 1), ("reg", 4), ("mask", 1))})
        for name in ("hm", "mask"):
            nn.init.constant_(self.heads[name][-1].bias, -2.19)

    def forward(self, images):
        merged = [layer(x) for layer, x in zip(self.lateral, self.backbone(images))]
        for level in range(len(merged) - 2, -1, -1):
            merged[level] = merged[level] + upsample(merged[level + 1], merged[level].shape[-2:])
        pyramid = [layer(x) for layer, x in zip(self.smooth, merged)]
        size = pyramid[0].shape[-2:]
        fused = self.fuse(pyramid[0] + sum(upsample(x, size) for x in pyramid[1:]))
        return {name: head(fused) for name, head in self.heads.items()}


def detection_loss(outputs, heatmap, regression, regression_mask, ellipses, valid):
    """Return the unweighted heatmap, regression and mask losses."""
    logits = outputs["hm"].float()
    positive = heatmap >= 1.0 - 1e-4
    probability = logits.sigmoid()
    focal = torch.where(positive, -(1 - probability) ** 2 * F.logsigmoid(logits),
                        -(1 - heatmap) ** 4 * probability ** 2 * F.logsigmoid(-logits))
    heatmap_loss = (focal * (valid | positive)).sum() / positive.sum().clamp(min=1)

    # Mean over the supervised values (four per supervised grid pixel).
    errors = F.smooth_l1_loss(outputs["reg"].float(), regression, reduction="none")
    regression_loss = (errors * regression_mask).sum() / (4 * regression_mask.sum()).clamp(min=1)

    logits = outputs["mask"].float()
    weight = valid.float()
    bce = F.binary_cross_entropy_with_logits(logits, ellipses, reduction="none")
    bce = (bce * weight).sum() / weight.sum().clamp(min=1)
    # Dice is pooled over the batch, so crops without glomeruli do not each add a loss of their own.
    predicted, truth = logits.sigmoid() * weight, ellipses * weight
    dice = 1 - (2 * (predicted * truth).sum() + 1) / (predicted.sum() + truth.sum() + 1)
    return heatmap_loss, regression_loss, bce + dice


def cosine_schedule(optimizer, warmup, total):
    """Linear warm-up over the first warmup steps, then cosine decay to zero at step total."""
    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


@torch.no_grad()
def update_ema(pairs, step, decay):
    """Move each (average, current) tensor pair; the EMA is a plain copy for the first 50 steps."""
    decay = decay if step > 50 else 0.0
    for average, current in pairs:
        if average.is_floating_point():
            average.lerp_(current, 1 - decay)
        else:
            average.copy_(current)


def cpu_state(model):
    return {key: value.cpu().clone() for key, value in model.state_dict().items()}


def train_stage1(config, slides, tensorboard, device, deadline):
    """Train the detector until the last epoch or the deadline.

    Return the EMA model, the CPU state of the EMA after mine_epoch (the final state if training ended sooner) and what
    was completed.
    """
    crop_px = config.get("crop_size", 512)
    dataset = GlomCropDataset(slides, config.get("samples_per_epoch", 9600), crop_px, config["pos_fraction"])
    # fork: workers inherit the in-RAM tiles, and job.py's file import cannot be re-imported by spawned workers.
    loader = DataLoader(dataset, batch_size=config["batch_size"], num_workers=6, pin_memory=True,
                        persistent_workers=True, drop_last=True, multiprocessing_context="fork",
                        generator=torch.Generator().manual_seed(config["seed"]))
    model = FPNCenterNet(config.get("backbone", "convnext_base.fb_in22k_ft_in1k_384"),
                         config.get("fpn_dim", 256)).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    backbone = list(model.backbone.parameters())
    rest = [p for name, p in model.named_parameters() if not name.startswith("backbone.")]
    optimizer = torch.optim.AdamW([dict(params=backbone, lr=config["backbone_lr"]),
                                   dict(params=rest, lr=config["head_lr"])],
                                  weight_decay=config["weight_decay"])
    scheduler = cosine_schedule(optimizer, len(loader), config["epochs"] * len(loader))
    step, stopped, miner_state = 0, False, None
    for epoch in range(1, config["epochs"] + 1):
        sums, batches = torch.zeros(4, device=device), 0
        for batch in loader:
            images, *targets = (x.to(device, non_blocking=True) for x in batch)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(normalise(images))
            hm_loss, reg_loss, mask_loss = detection_loss(outputs, *targets)
            loss = hm_loss + 0.5 * reg_loss + 0.5 * mask_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            head_lr = optimizer.param_groups[1]["lr"]
            optimizer.step()
            scheduler.step()
            step += 1
            update_ema(zip(ema.state_dict().values(), model.state_dict().values()), step, config["ema_decay"])
            sums += torch.stack((loss, hm_loss, reg_loss, mask_loss)).detach()
            batches += 1
            if time.monotonic() > deadline:
                stopped = True
                break
        for name, value in zip(("loss", "hm_loss", "reg_loss", "mask_loss"), (sums / max(1, batches)).tolist()):
            tensorboard.scalar(f"train/{name}", value, epoch)
        tensorboard.scalar("train/lr", head_lr, epoch)  # head learning rate at the epoch's last step
        if epoch == config.get("mine_epoch", 4):
            miner_state = cpu_state(ema)
        if stopped:
            break
    stats = dict(train_steps=step, epochs_completed=step / len(loader), stopped_by_wall_clock=stopped)
    return ema, miner_state or cpu_state(ema), stats


def sliding_windows(core, tile_px, stride, window=WINDOW):
    """Return the stitched extent (min_x, min_y, max_x, max_y) and the origins of the windows touching core tiles.

    The extent has one stride of context around the core tiles, so core-edge pixels also fall near a window centre.
    The last window in each direction is aligned to the far edge, covering the extent when the stride does not divide it.
    """
    rows, cols = zip(*core)
    min_x, max_x = min(cols) * tile_px - stride, (max(cols) + 1) * tile_px + stride
    min_y, max_y = min(rows) * tile_px - stride, (max(rows) + 1) * tile_px + stride
    xs, ys = ([*range(low, high - window, stride), high - window]
              for low, high in ((min_x, max_x), (min_y, max_y)))
    core = set(core)
    windows = [(x, y) for y in ys for x in xs
               if any((r, c) in core
                      for r in range(y // tile_px, (y + window - 1) // tile_px + 1)
                      for c in range(x // tile_px, (x + window - 1) // tile_px + 1))]
    return (min_x, min_y, max_x, max_y), windows


def mean_inside(grid_map, left, top, right, bottom, fallback):
    """Mean of a [row, col] map over the grid points inside a box in grid units; fallback if the map has none."""
    patch = grid_map[max(math.ceil(top), 0):max(math.floor(bottom) + 1, 0),
                     max(math.ceil(left), 0):max(math.floor(right) + 1, 0)]
    return float(patch.mean()) if patch.size else fallback


def detect_slide_stage1(model, slide, config, device, pool, stride=None, decoded=None):
    """Stitch overlapping windows over the core tiles, then return level-0 (x, y, w, h, s_hm, s_mask) rows.

    s_hm is the heatmap peak and s_mask the mean stitched mask probability inside the box. decoded holds the slide's
    decoded tiles, if the caller already has them.
    """
    (min_x, min_y, max_x, max_y), windows = sliding_windows(slide["core"], slide["tile_px"],
                                                            stride or config.get("window_stride", 320))
    if decoded is None:
        decoded = dict(zip(slide["tiles"], pool.map(decode_jpeg, slide["tiles"].values())))
    side = WINDOW // OUTPUT_STRIDE
    hann = torch.hann_window(side, periodic=False, device=device)
    weight = 0.1 + 0.9 * torch.outer(hann, hann)
    height, width = (max_y - min_y) // OUTPUT_STRIDE, (max_x - min_x) // OUTPUT_STRIDE
    canvas = torch.zeros((6, height, width), device=device)  # heatmap, 4 regression, mask
    weights = torch.zeros((height, width), device=device)

    def assemble(origin):
        return SlideStore.assemble_crop(slide, *origin, WINDOW, cache=decoded)

    for offset in range(0, len(windows), INFERENCE_BATCH):
        chunk = windows[offset:offset + INFERENCE_BATCH]
        images = np.stack(list(pool.map(assemble, chunk)))
        images = torch.from_numpy(images).permute(0, 3, 1, 2).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(normalise(images))
        stacked = torch.cat((outputs["hm"].float().sigmoid(), outputs["reg"].float(),
                             outputs["mask"].float().sigmoid()), dim=1)
        for (x, y), values in zip(chunk, stacked):
            gx, gy = (x - min_x) // OUTPUT_STRIDE, (y - min_y) // OUTPUT_STRIDE
            canvas[:, gy:gy + side, gx:gx + side] += values * weight
            weights[gy:gy + side, gx:gx + side] += weight
    canvas /= weights.clamp(min=1e-8)  # uncovered pixels stay zero

    heatmap = canvas[0]
    peaks = (F.max_pool2d(heatmap[None, None], 5, stride=1, padding=2)[0, 0] == heatmap)
    gy, gx = torch.nonzero(peaks & (heatmap >= config.get("score_thresh", 0.015)), as_tuple=True)
    scores = heatmap[gy, gx]
    scores, order = scores.topk(min(config.get("pre_nms_topk", 2000), len(scores)))
    gy, gx = gy[order], gx[order]
    log_w, log_h, off_x, off_y = canvas[1:5, gy, gx]
    centre_x, centre_y = gx + off_x.clamp(-2.0, 2.0), gy + off_y.clamp(-2.0, 2.0)  # grid units
    width_px = (log_w.clamp(0.0, 6.0).exp() * OUTPUT_STRIDE).clamp(20.0, 450.0)
    height_px = (log_h.clamp(0.0, 6.0).exp() * OUTPUT_STRIDE).clamp(20.0, 450.0)
    cx = (min_x + centre_x * OUTPUT_STRIDE) / slide["scale_x"]
    cy = (min_y + centre_y * OUTPUT_STRIDE) / slide["scale_y"]
    w, h = width_px / slide["scale_x"], height_px / slide["scale_y"]
    corners = torch.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), dim=1)
    keep = nms(corners, scores, config.get("nms_iou", 0.45))[:config.get("stage1_max_dets", 300)]
    rows = torch.stack((cx, cy, w, h, scores), dim=1)[keep].cpu().tolist()
    grid_boxes = torch.stack((centre_x, centre_y, width_px / OUTPUT_STRIDE, height_px / OUTPUT_STRIDE), dim=1)
    mask = canvas[5].cpu().numpy()
    return [(*row, mean_inside(mask, x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2, fallback=row[4]))
            for row, (x, y, bw, bh) in zip(rows, grid_boxes[keep].cpu().tolist())]


def max_iou(box, boxes):
    """Largest IoU between a (cx, cy, w, h) box and an (n, 4) array of such boxes; 0 when there are none."""
    box = np.asarray(box, dtype=np.float64)
    low = np.maximum(box[:2] - box[2:] / 2, boxes[:, :2] - boxes[:, 2:] / 2)
    high = np.minimum(box[:2] + box[2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2)
    overlap = np.clip(high - low, 0, None).prod(axis=1)
    return float((overlap / (box[2] * box[3] + boxes[:, 2] * boxes[:, 3] - overlap)).max(initial=0.0))


def hard_negatives(detections, truths, region, max_score):
    """Level-0 boxes of the Stage-1 detections to train as negatives.

    Unlabelled detections scoring above max_score are left out, as many are glomeruli the labellers missed.
    """
    return [(x, y, w, h) for x, y, w, h, score, _ in detections
            if 0.02 <= score <= max_score and inside(dict(x=x, y=y), region) and max_iou((x, y, w, h), truths) < 0.1]


def mine_hard_negatives(miner_state, slides, config, device):
    """Run the early-epoch detector on a seeded sample of training slides.

    Return (slide index, cx, cy, w, h) rows in px.
    """
    model = FPNCenterNet(config.get("backbone", "convnext_base.fb_in22k_ft_in1k_384"), config.get("fpn_dim", 256),
                         pretrained=False)
    model.load_state_dict(miner_state)
    model.to(device).eval().requires_grad_(False)
    usable = [i for i, slide in enumerate(slides) if slide["core"]]
    rng = np.random.default_rng(config["seed"])
    chosen = rng.choice(usable, size=min(config.get("mine_slides", 80), len(usable)), replace=False)
    rows = []
    with torch.inference_mode(), ThreadPoolExecutor(8) as pool:
        for i in sorted(chosen.tolist()):
            slide = slides[i]
            sx, sy = slide["scale_x"], slide["scale_y"]
            detections = detect_slide_stage1(model, slide, config, device, pool, stride=MINE_STRIDE)
            rows.extend((i, x * sx, y * sy, w * sx, h * sy) for x, y, w, h in hard_negatives(
                detections, slide["all_boxes"], slide["region"], config.get("hard_neg_max_score", 0.65)))
    return np.asarray(rows, dtype=np.float64).reshape(-1, 5)


def sample_random_negatives(slides, count, rng):
    """Draw (slide index, cx, cy, w, h) px boxes inside complete-label regions, away from every labelled box.

    Box sizes are drawn from the training boxes.
    """
    sizes = np.concatenate([slide["boxes"][:, 2:] for slide in slides])
    rows = []
    while len(rows) < count:
        i = rng.integers(len(slides))
        slide = slides[i]
        sx, sy = slide["scale_x"], slide["scale_y"]
        cx, cy = slide["centres"][rng.integers(len(slide["centres"]))] + rng.uniform(-128, 128, size=2)
        w, h = sizes[rng.integers(len(sizes))]
        box = (cx / sx, cy / sy, w / sx, h / sy)
        if inside(dict(x=box[0], y=box[1]), slide["region"]) and max_iou(box, slide["all_boxes"]) < 0.05:
            rows.append((i, cx, cy, w, h))
    return np.asarray(rows, dtype=np.float64).reshape(-1, 5)


def crop_roi(slide, cx_px, cy_px, w_px, h_px, roi_scale=2.2, out_size=224, cache=None):
    """Square RGB crop centred on a box, roi_scale times its longer side (128 to 512 px), resized to out_size."""
    side = int(round(np.clip(roi_scale * max(w_px, h_px), 128.0, 512.0)))
    x0, y0 = int(round(cx_px - side / 2)), int(round(cy_px - side / 2))
    crop = SlideStore.assemble_crop(slide, x0, y0, side, cache=cache)
    return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_LINEAR)


class UNI2Verifier(nn.Module):
    """UNI2-h on a centred ROI: a glomerulus logit from its class token and mean spatial token.

    The last unfreeze blocks, the final norm and the head train.
    """

    def __init__(self, backbone="MahmoodLab/UNI2-h", unfreeze=4, pretrained=True):
        super().__init__()
        self.vit = timm.create_model(
            (f"hf-hub:{backbone}" if pretrained else "vit_giant_patch14_224"), pretrained=pretrained, patch_size=14, depth=24, num_heads=24, init_values=1e-5,
            embed_dim=1536, mlp_ratio=2.66667 * 2, no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked,
            act_layer=nn.SiLU, reg_tokens=8, dynamic_img_size=True, num_classes=0)
        self.freeze_until = len(self.vit.blocks) - unfreeze
        self.vit.requires_grad_(False)
        for module in (*self.vit.blocks[self.freeze_until:], self.vit.norm):
            module.requires_grad_(True)
        width = 2 * self.vit.num_features
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Dropout(0.2), nn.Linear(width, 256), nn.GELU(),
                                  nn.Linear(256, 1))

    def forward(self, images):
        vit = self.vit
        with torch.no_grad():  # the frozen prefix keeps nothing for the backward pass
            tokens = vit.norm_pre(vit.patch_drop(vit._pos_embed(vit.patch_embed(images))))
            for block in vit.blocks[:self.freeze_until]:
                tokens = block(tokens)
        tokens = tokens.detach()
        for block in vit.blocks[self.freeze_until:]:
            tokens = block(tokens)
        tokens = vit.norm(tokens)
        spatial = tokens[:, vit.num_prefix_tokens:]  # without the class and register tokens
        return self.head(torch.cat((tokens[:, 0], spatial.mean(dim=1)), dim=1)).squeeze(1)


def verifier_param_groups(model, backbone_lr, head_lr):
    return [dict(params=[p for p in model.vit.parameters() if p.requires_grad], lr=backbone_lr),
            dict(params=list(model.head.parameters()), lr=head_lr)]


class ROIVerifierDataset(Dataset):
    """Randomly sampled, jittered and augmented ROIs, labelled 1 for a glomerulus; the item index is ignored.

    The three pools hold (slide index, cx, cy, w, h) rows in px.
    """

    def __init__(self, slides, positives, hard, background, samples, roi_scale, out_size):
        self.slides, self.pools = slides, (positives, hard if len(hard) else background, background)
        self.samples, self.roi_scale, self.out_size = samples, roi_scale, out_size
        self.rng = None

    def __len__(self):
        return self.samples

    def __getitem__(self, index):
        if self.rng is None:  # created inside the worker, whose torch seed is unique
            self.rng = np.random.default_rng(torch.initial_seed())
        rng = self.rng
        kind = rng.choice(3, p=(0.5, 0.3, 0.2))  # positive, mined hard negative, random negative
        i, cx, cy, w, h = self.pools[kind][rng.integers(len(self.pools[kind]))]
        # Positives move more, to cover the offsets of Stage-1 boxes.
        shift, low, high = (0.12, 0.85, 1.18) if kind == 0 else (0.08, 0.90, 1.12)
        dx, dy = rng.uniform(-shift, shift, size=2) * (w, h)
        zoom = rng.uniform(low, high)
        image = crop_roi(self.slides[int(i)], cx + dx, cy + dy, w * zoom, h * zoom, self.roi_scale, self.out_size)
        image = np.rot90(image, int(rng.integers(4)))
        if rng.random() < 0.5:
            image = image[:, ::-1]
        image = augment_colour(np.ascontiguousarray(image), rng)
        return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))), torch.tensor(float(kind == 0))


def train_stage2(config, slides, hard, background, tensorboard, device, deadline):
    """Train the verifier until the last epoch or the deadline; return the EMA model and what was completed."""
    positives = np.asarray([(i, *box) for i, slide in enumerate(slides) for box in slide["boxes"]])
    dataset = ROIVerifierDataset(slides, positives, hard, background, config.get("s2_samples_per_epoch", 20000),
                                 config.get("s2_roi_scale", 2.2), config.get("s2_size", 224))
    loader = DataLoader(dataset, batch_size=config.get("s2_batch_size", 64), num_workers=6, pin_memory=True,
                        persistent_workers=True, drop_last=True, multiprocessing_context="fork",
                        generator=torch.Generator().manual_seed(config["seed"] + 1))
    model = UNI2Verifier(config.get("s2_backbone", "MahmoodLab/UNI2-h"), config.get("s2_unfreeze", 4)).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    # Frozen weights never change, so only the trainable ones are averaged.
    averaged = [(a, p) for a, p in zip(ema.parameters(), model.parameters()) if p.requires_grad]
    optimizer = torch.optim.AdamW(
        verifier_param_groups(model, config.get("s2_backbone_lr", 3e-5), config.get("s2_head_lr", 3e-4)),
        weight_decay=config["weight_decay"])
    epochs = config.get("s2_epochs", 6)
    scheduler = cosine_schedule(optimizer, len(loader), epochs * len(loader))
    smoothing = config.get("s2_label_smoothing", 0.03)
    step, stopped = 0, False
    for epoch in range(1, epochs + 1):
        total, batches = torch.zeros((), device=device), 0
        for batch in loader:
            images, labels = (x.to(device, non_blocking=True) for x in batch)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(normalise(images))
            targets = labels * (1 - 2 * smoothing) + smoothing
            loss = F.binary_cross_entropy_with_logits(logits.float(), targets)
            loss.backward()
            head_lr = optimizer.param_groups[1]["lr"]
            optimizer.step()
            scheduler.step()
            step += 1
            update_ema(averaged, step, config.get("s2_ema_decay", 0.99))
            total += loss.detach()
            batches += 1
            if time.monotonic() > deadline:
                stopped = True
                break
        tensorboard.scalar("stage2/loss", (total / max(1, batches)).item(), epoch)
        tensorboard.scalar("stage2/lr", head_lr, epoch)  # head learning rate at the epoch's last step
        if stopped:
            break
    return ema, dict(train_steps=step, epochs_completed=step / len(loader), stopped_by_wall_clock=stopped)


def tta_views(images):
    """Four D4 views of an NCHW batch: unchanged, rotated 90 and 180 degrees, and flipped horizontally."""
    return images, torch.rot90(images, 1, (2, 3)), torch.rot90(images, 2, (2, 3)), images.flip(3)


def verify_slide(model, slide, detections, config, device, pool, decoded):
    """Return the Stage-2 probability of each detection, from its mean logit over the four views."""
    sx, sy = slide["scale_x"], slide["scale_y"]

    def assemble(detection):
        x, y, w, h = detection[:4]
        return crop_roi(slide, x * sx, y * sy, w * sx, h * sy, config.get("s2_roi_scale", 2.2),
                        config.get("s2_size", 224), cache=decoded)

    scores = []
    for offset in range(0, len(detections), ROI_BATCH):
        images = np.stack(list(pool.map(assemble, detections[offset:offset + ROI_BATCH])))
        images = normalise(torch.from_numpy(images).permute(0, 3, 1, 2).to(device))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = torch.stack([model(view).float() for view in tta_views(images)]).mean(dim=0)
        scores.extend(logits.sigmoid().cpu().tolist())
    return np.asarray(scores)


def fuse_scores(s_hm, s_mask, s_uni2, stage1_weight):
    """Weighted mean, in log-odds, of the Stage-1 score (heatmap and mask) and the Stage-2 score."""
    p1 = np.clip(0.75 * s_hm + 0.25 * s_mask, 1e-5, 1 - 1e-5)
    p2 = np.clip(s_uni2, 1e-5, 1 - 1e-5)
    logit = stage1_weight * np.log(p1 / (1 - p1)) + (1 - stage1_weight) * np.log(p2 / (1 - p2))
    return 1 / (1 + np.exp(-logit))


def detect_slide(detector, verifier, slide, config, device, pool):
    """Propose with Stage 1, rescore with Stage 2 and return level-0 (x, y, w, h, score) rows."""
    decoded = dict(zip(slide["tiles"], pool.map(decode_jpeg, slide["tiles"].values())))
    detections = detect_slide_stage1(detector, slide, config, device, pool, decoded=decoded)
    if not detections:
        return []
    s_uni2 = verify_slide(verifier, slide, detections, config, device, pool, decoded)
    values = np.asarray(detections)
    scores = fuse_scores(values[:, 4], values[:, 5], s_uni2, config.get("fuse_stage1_weight", 0.45))
    rows = torch.from_numpy(np.column_stack((values[:, :4], scores)))
    corners = torch.cat((rows[:, :2] - rows[:, 2:4] / 2, rows[:, :2] + rows[:, 2:4] / 2), dim=1)
    keep = nms(corners, rows[:, 4], config.get("nms_iou", 0.45))[:config.get("max_dets", 300)]
    return rows[keep].tolist()


def run(config, data, output, features, tensorboard):
    run_start = time.monotonic()
    split = json.loads((data / "model_inputs.json").read_text())
    torch.manual_seed(config["seed"])
    if not torch.cuda.is_available():
        raise RuntimeError("The reserved CUDA device is not available")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    cv2.setNumThreads(0)  # data workers and the decode pool provide the parallelism
    store = SlideStore(features)
    slides = training_slides(data, store, split["train"])
    train_boxes = sum(len(s["boxes"]) for s in slides)
    # A box here would be trained as a positive on blank white pixels.
    boxes_without_tile = sum((int(cy // s["tile_px"]), int(cx // s["tile_px"])) not in s["tiles"]
                             for s in slides for cx, cy, _, _ in s["boxes"])
    detector, miner_state, stage1 = train_stage1(config, slides, tensorboard, device,
                                                 run_start + STAGE1_STOP_MINUTES * 60)
    torch.save({"state_dict": detector.state_dict(), "config": config}, output / "stage1.pt")
    detector.cpu()
    hard = mine_hard_negatives(miner_state, slides, config, device)
    del miner_state
    background = sample_random_negatives(slides, config.get("random_neg_count", 16000),
                                         np.random.default_rng(config["seed"] + 1))
    verifier, stage2 = train_stage2(config, slides, hard, background, tensorboard, device,
                                    run_start + STAGE2_STOP_MINUTES * 60)
    del slides  # both data loaders and their workers ended with their training functions
    torch.save({"state_dict": verifier.state_dict(), "config": config}, output / "stage2.pt")
    detector.to(device)

    empty, detections = [], 0
    with torch.inference_mode(), ThreadPoolExecutor(8) as pool, (output / "predictions.jsonl").open("w") as stream:
        for name in split["predict"]:
            slide = store.load(name)
            if not slide["core"]:
                empty.append(name)
                continue
            for x, y, w, h, score in detect_slide(detector, verifier, slide, config, device, pool):
                stream.write(json.dumps(dict(slide=name, x=x, y=y, w=w, h=h, score=score)) + "\n")
                detections += 1
    return {"train_slides": len(split["train"]), "train_boxes": train_boxes,
            "train_boxes_without_tile": boxes_without_tile, **stage1,
            "stage2/hard_neg_count": len(hard), "stage2/random_neg_count": len(background),
            **{f"stage2/{key}": value for key, value in stage2.items()}, "predictions": detections,
            "scored_slides": len(split["predict"]) - len(empty), "empty_feature_slides": empty,
            "cuda_device": torch.cuda.get_device_name(device)}
