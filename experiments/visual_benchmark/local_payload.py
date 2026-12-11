"""Local grid encoding/prefix selected and adapted from original protocol.Prefix."""
import json,hashlib,base64,io
from PIL import Image
from experiments.vlm import prompts
LAYOUTS=("single","grid2x2","grid3x3")
GRID_GAP=4
QUALITY=85
def json_bytes(value):return json.dumps(value,ensure_ascii=False,separators=(",",":")).encode()
def sha256(value):return hashlib.sha256(value).hexdigest()
def digest(value):return sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode())
def encoded_image(paths, tiles):
    side = 448 * tiles + GRID_GAP * (tiles - 1)
    canvas = Image.new('RGB', (side, side), 'white')
    positions = ((x * (448 + GRID_GAP), y * (448 + GRID_GAP)) for y in range(tiles) for x in range(tiles))
    for raw, position in zip(paths, positions):
        with Image.open(io.BytesIO(raw)) as source:
            crop = source.convert('RGB')
            if crop.size != (448, 448):
                crop = crop.resize((448, 448), Image.Resampling.LANCZOS)
            canvas.paste(crop, position)
    out = io.BytesIO()
    canvas.save(out, format='JPEG', quality=QUALITY, optimize=True)
    return 'data:image/jpeg;base64,' + base64.b64encode(out.getvalue()).decode('ascii')

def text_part(value):
    return {'type': 'text', 'text': value}

class Prefix:

    def __init__(self, by_stain, layout):
        limit = 0
        data = {stain + '/' + p.name: p.read_bytes() for stain, paths in by_stain.items() for p in paths}
        parts, crop_map, counts = ([], {}, {})
        images = 0
        tiles = LAYOUTS.index(layout) + 1
        step = tiles ** 2
        for stain, label, _ in prompts.STAIN_SPECS:
            paths = [name for name in data if name.startswith(stain + '/')]
            if limit:
                paths = paths[:max(0, limit - len(crop_map))]
            counts[stain] = len(paths)
            if not paths:
                continue
            ids = [f'{stain}#{i:03d}' for i in range(1, len(paths) + 1)]
            crop_map.update(zip(ids, paths))
            paths = [data[name] for name in paths]
            if tiles == 2:
                parts.append(text_part(f'=== {label} stain ({len(paths)} crops in {(len(paths) + 3) // 4} 2x2 grids; TL=top-left, TR=top-right, BL=bottom-left, BR=bottom-right) ==='))
            elif tiles == 3:
                parts.append(text_part(f'=== {label} stain ({len(paths)} crops in {(len(paths) + 8) // 9} 3x3 grids; R=row and C=column, numbered from the top left) ==='))
            else:
                parts.append(text_part(f'=== {label} stain ({len(paths)} crops) ==='))
            for i in range(0, len(paths), step):
                images += 1
                label_part = ids[i]
                if tiles > 1:
                    chunk = ids[i:i + step] + ['blank'] * step
                    positions = ('TL', 'TR', 'BL', 'BR') if tiles == 2 else (f'R{y}C{x}' for y in range(1, 4) for x in range(1, 4))
                    slots = ' | '.join((f'{position}: {cid}' for position, cid in zip(positions, chunk)))
                    label_part = f'G{images:02d} [{slots}]'
                parts.append(text_part(label_part))
                parts.append({'type': 'image_url', 'image_url': {'url': encoded_image(paths[i:i + step], tiles)}})
        assert crop_map, 'no_kept_crops'
        parts.append(text_part('--- END OF BIOPSY CROPS ---'))
        self.serialized = json_bytes(parts)
        self.crop_map = crop_map
        self.meta = {'crop_inventory_case_sha256': digest({key: sha256(value) for key,value in data.items()}), 'prefix_sha256': digest({'system': prompts.SYSTEM_PROMPT, 'parts_sha256': sha256(self.serialized)}), 'crop_map_sha256': digest(crop_map), 'stain_counts': counts, 'n_crops': len(crop_map), 'n_images': images, 'n_parts': len(parts) + 2, 'prefix_bytes': len(self.serialized)}

    def build_body_bytes(self, *, model, provider_tag, effort, max_tokens, user_suffix, prompt_cache_key=None):
        content=json.loads(self.serialized)+[text_part(user_suffix)]
        return json_bytes({"model":model,"messages":[{"role":"system","content":prompts.SYSTEM_PROMPT},{"role":"user","content":content}],"max_tokens":max_tokens,"temperature":0.0,"seed":0,"chat_template_kwargs":{"enable_thinking":False}})


    @property
    def crop_id_map(self): return self.crop_map
    @property
    def n_crops(self): return self.meta['n_crops']
    @property
    def n_imgs(self): return self.meta['n_images']
    @property
    def stain_counts(self): return self.meta['stain_counts']
    @property
    def prefix_sha256(self): return self.meta['prefix_sha256'][:16]
    @property
    def n_parts_prefix(self): return self.meta['n_parts']-2
