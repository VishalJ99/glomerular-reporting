"""Executed VLM image-prefix layout with portable caller-owned inventory input."""
import base64
import hashlib
import io
import json
from pathlib import Path
from PIL import Image
from . import prompts
QUALITY = 85
GRID_GAP = 4
LAYOUTS = ("single", "grid2x2", "grid3x3")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return sha256(json_bytes(value))


def verified_case(root, biopsy, inventory, *, crop_subset=None, **scope):
    root = Path(root).resolve()
    expected = inventory[biopsy]["crops"]
    selected = list(expected) if crop_subset is None else list(crop_subset)
    require(set(selected) <= expected.keys(), "crop_subset_outside_inventory")
    data = {}
    for name in selected:
        path = (root / name).resolve()
        require(path.is_relative_to(root), "crop_outside_root")
        raw = path.read_bytes()
        require(sha256(raw) == expected[name]["sha256"], "crop_sha256_mismatch")
        data[name] = raw
    return data

def encoded_image(paths, tiles):
    side = 448 * tiles + GRID_GAP * (tiles - 1)
    canvas = Image.new("RGB", (side, side), "white")
    positions = ((x * (448 + GRID_GAP), y * (448 + GRID_GAP))
                 for y in range(tiles) for x in range(tiles))
    for raw, position in zip(paths, positions):
        with Image.open(io.BytesIO(raw)) as source:
            crop = source.convert("RGB")
            if crop.size != (448, 448):
                crop = crop.resize((448, 448), Image.Resampling.LANCZOS)
            canvas.paste(crop, position)
    out = io.BytesIO()
    canvas.save(out, format="JPEG", quality=QUALITY, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode("ascii")

def text_part(value):
    return {"type": "text", "text": value}

class Prefix:
    def __init__(self, root, biopsy, inventory, layout, limit=0, *, crop_subset=None, **scope):
        require(crop_subset is None or limit == 0, "invalid_crop_subset")
        data = verified_case(root, biopsy, inventory, crop_subset=crop_subset, **scope)
        parts, crop_map, counts = [], {}, {}
        images = 0
        tiles = LAYOUTS.index(layout) + 1
        step = tiles ** 2
        for stain, label, _ in prompts.STAIN_SPECS:
            paths = [name for name in data if name.startswith(stain + "/")]
            if limit:
                paths = paths[:max(0, limit - len(crop_map))]
            counts[stain] = len(paths)
            if not paths:
                continue
            ids = [f"{stain}#{i:03d}" for i in range(1, len(paths) + 1)]
            crop_map.update(zip(ids, paths))
            paths = [data[name] for name in paths]
            if tiles == 2:
                parts.append(text_part(
                    f"=== {label} stain ({len(paths)} crops in {(len(paths) + 3) // 4} 2x2 grids; "
                    "TL=top-left, TR=top-right, BL=bottom-left, BR=bottom-right) ==="
                ))
            elif tiles == 3:
                parts.append(text_part(
                    f"=== {label} stain ({len(paths)} crops in {(len(paths) + 8) // 9} 3x3 grids; "
                    "R=row and C=column, numbered from the top left) ==="
                ))
            else:
                parts.append(text_part(f"=== {label} stain ({len(paths)} crops) ==="))
            for i in range(0, len(paths), step):
                images += 1
                label_part = ids[i]
                if tiles > 1:
                    chunk = ids[i:i + step] + ["blank"] * step
                    positions = ("TL", "TR", "BL", "BR") if tiles == 2 else (
                        f"R{y}C{x}" for y in range(1, 4) for x in range(1, 4)
                    )
                    slots = " | ".join(f"{position}: {cid}" for position, cid in zip(positions, chunk))
                    label_part = f"G{images:02d} [{slots}]"
                parts.append(text_part(label_part))
                parts.append({"type": "image_url", "image_url": {"url": encoded_image(paths[i:i + step], tiles)}})
        require(bool(crop_map) or inventory[biopsy].get("empty_case") is True, "no_kept_crops")
        parts.append(text_part("--- END OF BIOPSY CROPS ---"))
        self.serialized = json_bytes(parts)
        self.crop_map = crop_map
        self.meta = {
            "crop_inventory_case_sha256": digest(inventory[biopsy]),
            "prefix_sha256": digest({"system": prompts.SYSTEM_PROMPT, "parts_sha256": sha256(self.serialized)}),
            "crop_map_sha256": digest(crop_map), "stain_counts": counts, "n_crops": len(crop_map),
            "n_images": images, "n_parts": len(parts) + 2,  # user suffix and system
            "prefix_bytes": len(self.serialized),
        }
