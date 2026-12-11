"""Source-derived frontier payload/chunk implementation; see provenance.json."""
from __future__ import annotations
import json,hashlib,base64,io,math,re,uuid
from pathlib import Path
from typing import Any
from PIL import Image
from experiments.vlm.prompts import SYSTEM_PROMPT, STAIN_SPECS
STAIN_ORDER=tuple(x[0] for x in STAIN_SPECS)
def encode_jpeg_bytes(img: Image.Image, quality: int=85) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=quality, optimize=True)
    return buf.getvalue()

def load_crop_b64_single(path: Path, quality: int=85, reencode_all: bool=False) -> str:
    from PIL import Image
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        is_native_ok = raw[:2] == b'\xff\xd8' and im.size == (448, 448) and (im.mode == 'RGB')
        if is_native_ok and (not reencode_all):
            return base64.b64encode(raw).decode('ascii')
        im_rgb = im.convert('RGB')
        if im_rgb.size != (448, 448):
            im_rgb = im_rgb.resize((448, 448), Image.Resampling.LANCZOS)
        return base64.b64encode(encode_jpeg_bytes(im_rgb, quality=quality)).decode('ascii')

def make_2x2_grid_b64(paths: list[Path], quality: int=85, gap: int=4) -> str:
    from PIL import Image
    side = 448 * 2 + gap
    canvas = Image.new('RGB', (side, side), (255, 255, 255))
    positions = [(0, 0), (448 + gap, 0), (0, 448 + gap), (448 + gap, 448 + gap)]
    for p, (x, y) in zip(paths, positions):
        with Image.open(p) as im:
            im_rgb = im.convert('RGB')
            if im_rgb.size != (448, 448):
                im_rgb = im_rgb.resize((448, 448), Image.Resampling.LANCZOS)
            canvas.paste(im_rgb, (x, y))
    return base64.b64encode(encode_jpeg_bytes(canvas, quality=quality)).decode('ascii')

def prompt_hashes_digest(hashes: dict) -> str:
    return hashlib.sha256(json.dumps(hashes, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()

class CachedPrefix:
    """Pre-serialized byte-identical system + uniformly 3-digit labeled image prefix."""

    def __init__(self, biopsy: str, layout: str, quality: int=85, reencode_all: bool=True, grid_gap: int=4, cache_bp: bool=True, cache_ttl: str | None=None, message_mode: str='single_user', limit_crops: int=0, by_stain: dict[str, list[Path]] | None=None, crop_subset: list[str] | None=None) -> None:
        self.biopsy = biopsy
        self.layout = layout
        self.quality = quality
        self.reencode_all = reencode_all
        self.grid_gap = grid_gap
        self.cache_bp = cache_bp
        self.cache_ttl = cache_ttl
        self.message_mode = message_mode
        if by_stain is None:
            raise ValueError('by_stain must be supplied explicitly')
        if crop_subset is not None:
            by_stain = subset_crops(by_stain, crop_subset)
        if limit_crops > 0:
            per = max(4, limit_crops // 3 // 4 * 4)
            rem = limit_crops
            limited = {}
            for folder, _lbl, _tag in STAIN_SPECS:
                take = min(len(by_stain[folder]), per if folder != 'Jones' else rem)
                limited[folder] = by_stain[folder][:take]
                rem -= len(limited[folder])
            by_stain = limited
        parts: list[dict[str, Any]] = []
        crop_id_map: dict[str, str] = {}
        n_crops = 0
        n_imgs = 0
        grid_idx = 0
        for folder, label, tag in STAIN_SPECS:
            paths = by_stain[folder]
            if not paths:
                continue
            ids = [f'{tag}#{i + 1:03d}' for i in range(len(paths))]
            for cid, p in zip(ids, paths):
                crop_id_map[cid] = f'{folder}/{p.name}'
            n_crops += len(paths)
            if layout == 'single':
                parts.append({'type': 'text', 'text': f'=== {label} stain ({len(paths)} crops) ==='})
                for cid, p in zip(ids, paths):
                    b64 = load_crop_b64_single(p, quality=quality, reencode_all=reencode_all)
                    parts.append({'type': 'text', 'text': cid})
                    parts.append({'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{b64}', 'detail': 'high'}})
                    n_imgs += 1
            elif layout == 'grid2x2':
                n_grids = (len(paths) + 3) // 4
                parts.append({'type': 'text', 'text': f'=== {label} stain ({len(paths)} crops in {n_grids} 2x2 grids; TL=top-left, TR=top-right, BL=bottom-left, BR=bottom-right) ==='})
                corners = ('TL', 'TR', 'BL', 'BR')
                for i in range(0, len(paths), 4):
                    grid_idx += 1
                    chunk_p = paths[i:i + 4]
                    chunk_id = ids[i:i + 4]
                    slots = [f"{c}: {(chunk_id[j] if j < len(chunk_id) else 'blank')}" for j, c in enumerate(corners)]
                    parts.append({'type': 'text', 'text': f"G{grid_idx:02d} [{' | '.join(slots)}]"})
                    b64 = make_2x2_grid_b64(chunk_p, quality=quality, gap=grid_gap)
                    parts.append({'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{b64}', 'detail': 'high'}})
                    n_imgs += 1
            else:
                raise ValueError(f'Unknown layout: {layout}')
        end_block: dict[str, Any] = {'type': 'text', 'text': '--- END OF BIOPSY CROPS ---'}
        if cache_bp:
            cc: dict[str, str] = {'type': 'ephemeral'}
            if cache_ttl:
                cc['ttl'] = cache_ttl
            end_block['cache_control'] = cc
        parts.append(end_block)
        self.crop_id_map = crop_id_map
        self.n_crops = n_crops
        self.n_imgs = n_imgs
        self.n_parts_prefix = len(parts)
        self.stain_counts = {f: len(by_stain[f]) for f, _, _ in STAIN_SPECS}
        parts_json = json.dumps(parts, ensure_ascii=False, separators=(',', ':'))
        assert parts_json.endswith(']')
        self._parts_prefix_bytes = parts_json[:-1].encode('utf-8')
        self.prefix_mb = len(self._parts_prefix_bytes) / 1000000.0
        self.prefix_sha256 = hashlib.sha256(self._parts_prefix_bytes).hexdigest()[:16]
        self._sys_json = json.dumps(SYSTEM_PROMPT, ensure_ascii=False)

    def build_body_bytes(self, *, model: str, provider_tag: str, effort: str, max_tokens: int, user_suffix: str, prompt_cache_key: str | None=None) -> bytes:
        suffix_part = json.dumps({'type': 'text', 'text': user_suffix}, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        head = ('{"model":' + json.dumps(model) + ',"messages":[{"role":"system","content":' + self._sys_json + '},{"role":"user","content":').encode('utf-8')
        tail_obj: dict[str, Any] = {'max_tokens': max_tokens, 'reasoning': {'effort': effort}, 'usage': {'include': True}, 'provider': {'zdr': True, 'data_collection': 'deny', 'only': [provider_tag], 'allow_fallbacks': False}}
        if prompt_cache_key:
            tail_obj['prompt_cache_key'] = prompt_cache_key
        tail_inner = json.dumps(tail_obj, ensure_ascii=False, separators=(',', ':'))[1:]
        if self.message_mode == 'multiturn':
            suffix_str = json.dumps(user_suffix, ensure_ascii=False).encode('utf-8')
            tail = ']},{"role":"assistant","content":"Reviewed."},{"role":"user","content":'.encode('utf-8') + suffix_str + ('}],' + tail_inner).encode('utf-8')
            return head + self._parts_prefix_bytes + tail
        tail = (']}],' + tail_inner).encode('utf-8')
        return head + self._parts_prefix_bytes + b',' + suffix_part + tail

def slide_key(raw: str) -> str:
    value = raw.strip().casefold()
    try:
        return str(uuid.UUID(value))
    except ValueError:
        return value

def stratified_crop_order(inv_crops: dict | None, kept_relpaths) -> list[str]:
    return sorted(kept_relpaths, key=lambda rel: (STAIN_ORDER.index(rel.split('/', 1)[0]), slide_key(inv_crops[rel]['slide']) if inv_crops is not None else '', rel))

def canonical_crop_map(by_stain: dict[str, list[Path]]) -> dict[str, str]:
    return {f'{tag}#{i:03d}': f'{stain}/{path.name}' for stain, _, tag in STAIN_SPECS for i, path in enumerate(sorted(by_stain[stain]), 1)}

def subset_crops(by_stain: dict[str, list[Path]], subset: list[str]) -> dict[str, list[Path]]:
    kept = set(subset)
    return {stain: [p for p in sorted(paths) if f'{stain}/{p.name}' in kept] for stain, paths in by_stain.items()}

def payload_limits(cfg: dict, layout: str, by_stain: dict[str, list[Path]], suffix: str, prefix: CachedPrefix | None=None, prompt_cache_key: str | None=None, provider_tag: str='openai', effort: str='low') -> dict:
    sizes = [len(paths) for paths in by_stain.values()]
    n_crops = sum(sizes)
    n_imgs = n_crops if layout == 'single' else sum(((n + 3) // 4 for n in sizes))
    checks = {'max_images': n_imgs, 'max_parts': 2 * n_imgs + sum((n > 0 for n in sizes)) + 2, 'max_context_tok': n_crops * cfg['est_tok_per_crop'][layout] + cfg['max_tokens'] + len(suffix) + 120}
    if prefix is not None:
        checks['max_payload_mb'] = len(prefix.build_body_bytes(model=cfg['model'], provider_tag=provider_tag, effort=effort, max_tokens=cfg['max_tokens'], user_suffix=suffix, prompt_cache_key=prompt_cache_key)) / 1000000.0
    return checks

def test_payload_limits(cfg, layout, by_stain, suffix, *args, **kwargs) -> list[str]:
    """Check shape before encoding, then the serialized request with the longest suffix."""
    return [name for name, value in payload_limits(cfg, layout, by_stain, suffix, *args, **kwargs).items() if value > cfg['limits'][name]]

def plan_chunks(crops, inv_crops, cfg, layout, suffix, build_prefix, *, chunk_max_crops=0, provider_tag='openai', effort='low', prompt_cache_key=None):
    ordered = stratified_crop_order(inv_crops, canonical_crop_map(crops).values())
    count = len(ordered)
    first = max(2, math.ceil(count / (chunk_max_crops or cfg['limits']['max_images'])))
    last = min(first, count) if chunk_max_crops else count
    for k in range(first, last + 1):
        plan = []
        for idx in range(k):
            subset = ordered[idx::k]
            by_stain = subset_crops(crops, subset)
            if test_payload_limits(cfg, layout, by_stain, suffix):
                break
            prefix = build_prefix(subset)
            checks = payload_limits(cfg, layout, by_stain, suffix, prefix, prompt_cache_key, provider_tag, effort)
            if any((value > cfg['limits'][name] for name, value in checks.items())):
                break
            metadata = {'chunk_idx': idx, 'num_chunks': k, 'n_crops': prefix.n_crops, 'n_imgs': prefix.n_imgs, 'n_parts': prefix.n_parts_prefix + 1, 'payload_mb': checks['max_payload_mb'], 'stain_counts': prefix.stain_counts, 'prefix_sha256': prefix.prefix_sha256, 'crop_map_sha256': prompt_hashes_digest(prefix.crop_id_map)}
            plan.append((subset, metadata, prefix.crop_id_map))
        if len(plan) == k:
            return plan
    raise ValueError('No stratified chunk geometry fits the configured request limits.')

def validate_chunk_maps(full_map, metas, chunk_maps) -> None:
    if not isinstance(metas, list) or not isinstance(chunk_maps, list) or len(metas) < 2 or (len(metas) != len(chunk_maps)):
        raise ValueError('Invalid chunk geometry or crop maps.')

    def canonical_paths(cmap):
        by_stain = {stain: [] for stain in STAIN_ORDER}
        for rel in cmap.values():
            stain, sep, filename = rel.partition('/')
            if stain not in by_stain or not sep or (not filename) or ('/' in filename):
                raise ValueError('Invalid relative crop path in chunk geometry.')
            by_stain[stain].append(Path(filename))
        if canonical_crop_map(by_stain) != cmap:
            raise ValueError('Chunk geometry requires canonical crop numbering.')
        return {stain: len(files) for stain, files in by_stain.items()}
    canonical_paths(full_map)
    paths = []
    for idx, (meta, cmap) in enumerate(zip(metas, chunk_maps)):
        if type(meta['chunk_idx']) is not int or meta['chunk_idx'] != idx or type(meta['num_chunks']) is not int or (meta['num_chunks'] != len(metas)) or (meta['n_crops'] != len(cmap)) or (not cmap) or (meta['stain_counts'] != canonical_paths(cmap)) or (meta['crop_map_sha256'] != prompt_hashes_digest(cmap)) or (not re.fullmatch('[0-9a-f]{16}', meta['prefix_sha256'])):
            raise ValueError('Chunk metadata differs from its crop map.')
        paths.extend(cmap.values())
    if len(paths) != len(full_map) or len(set(paths)) != len(paths) or set(paths) != set(full_map.values()):
        raise ValueError('Chunk crop maps must cover the full biopsy exactly once.')

def crop_id_sort_key(cid: str) -> tuple[int, int]:
    stain, number = cid.split('#')
    return (STAIN_ORDER.index(stain), int(number))

def canonical_evidence(payload: dict, cmap: dict, canonical_ids: dict) -> list[str]:
    ids = {canonical_ids[cmap[cid]] for cid in payload.get('evidence_crops_normalized', [])}
    return sorted(ids, key=crop_id_sort_key)

MODEL_DEFAULTS=json.loads((Path(__file__).parent/'presets.json').read_text())['historical_payload_configs']
