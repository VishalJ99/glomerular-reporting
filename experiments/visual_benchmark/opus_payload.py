"""Direct Anthropic bytes and planner selected from the actual Opus study runner."""
import json,hashlib
from . import payload as flat
MODEL='claude-opus-5-5'
EFFORT='medium'
MAX_IMAGES,MAX_PARTS,MAX_CONTEXT_TOK,MAX_PAYLOAD_MB=600,1200,900000,29.5
MAX_TOKENS=10240
def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()

def text_block(text, **extra):
    return encoded(dict(type='text', text=text, **extra))

def suffix_bytes(suffix):
    return b',' + text_block(suffix) + b']}]}'

def image_block(path):
    data = flat.load_crop_b64_single(path, quality=85, reencode_all=True)
    return encoded(dict(type='image', source=dict(type='base64', media_type='image/jpeg', data=data)))

def prefix_blocks(crop_map, images):
    for (folder, label, _) in flat.STAIN_SPECS:
        ids = [cid for cid in crop_map if cid.startswith(folder + '#')]
        if ids:
            yield text_block(f'=== {label} stain ({len(ids)} crops) ===')
        for cid in ids:
            yield text_block(cid)
            yield images[crop_map[cid]]
    yield BREAKPOINT

def prefix_parts(crop_map, images):
    yield HEADER
    for (index, block) in enumerate(prefix_blocks(crop_map, images)):
        if index:
            yield b','
        yield block

def plan(crops, inventory, suffix):
    full = flat.canonical_crop_map(crops)
    ordered = flat.stratified_crop_order(inventory, full.values())
    images = {f'{stain}/{p.name}': image_block(p) for (stain, paths) in crops.items() for p in paths}
    tail = suffix_bytes(suffix)
    for k in range(1, len(full) + 1):
        units = []
        for subset in (ordered[i::k] for i in range(k)):
            stains = flat.subset_crops(crops, subset)
            cmap = flat.canonical_crop_map(stains)
            counts = {stain: len(paths) for (stain, paths) in stains.items()}
            n = len(cmap)
            parts = 2 * n + sum((bool(count) for count in counts.values())) + 2
            context = n * flat.MODEL_DEFAULTS['opus']['est_tok_per_crop']['single'] + MAX_TOKENS + len(tail) + 120
            if n > MAX_IMAGES or parts > MAX_PARTS or context > MAX_CONTEXT_TOK:
                break
            (digest, size) = (hashlib.sha256(), len(tail))
            for part in prefix_parts(cmap, images):
                digest.update(part)
                size += len(part)
            if size > MAX_PAYLOAD_MB * 1000000.0:
                break
            units.append((cmap, dict(n_crops=n, n_imgs=n, n_parts=parts, payload_mb=size / 1000000.0, stain_counts=counts, prefix_sha256=digest.hexdigest(), crop_map_sha256=flat.prompt_hashes_digest(cmap))))
        if len(units) == k:
            if k > 1:
                for (i, (_, meta)) in enumerate(units):
                    meta.update(chunk_idx=i, num_chunks=k)
            return units
    raise ValueError('No stratified geometry fits the Anthropic limits.')

HEADER=encoded(dict(model=MODEL,max_tokens=MAX_TOKENS,thinking={'type':'adaptive'},output_config={'effort':EFFORT},system=[dict(type='text',text=flat.SYSTEM_PROMPT)]))[:-1]
HEADER+=b',"messages":[{"role":"user","content":['
BREAKPOINT=text_block('--- END OF BIOPSY CROPS ---',cache_control={'type':'ephemeral'})

class Prefix:
    def __init__(self, by_stain):
        self.crop_id_map=flat.canonical_crop_map(by_stain)
        images={f'{stain}/{p.name}':image_block(p) for stain,paths in by_stain.items() for p in paths}
        self.prefix=b''.join(prefix_parts(self.crop_id_map,images))
        self.n_crops=self.n_imgs=len(self.crop_id_map)
        self.stain_counts={stain:len(paths) for stain,paths in by_stain.items()}
        self.n_parts_prefix=2*self.n_crops+sum(bool(n) for n in self.stain_counts.values())+1
        self.prefix_sha256=hashlib.sha256(self.prefix).hexdigest()[:16]
    def build_body_bytes(self,*,user_suffix,**unused):
        return self.prefix+suffix_bytes(user_suffix)
