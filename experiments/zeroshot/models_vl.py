"""Author text towers and image projection readouts selected from PER-669."""
from __future__ import annotations
import os
from pathlib import Path
from dataclasses import dataclass
import numpy as np
SOURCE_ARRAYS = {'conch': ('conch__resize__proj.npy', 512), 'conchz': ('conchz__resize__features.npy', 768), 'musk': ('musk__resize__ms.npy', 2048), 'keep': ('keep__resize__image.npy', 768)}
DIMS = {'conch': 512, 'conchz': 768, 'musk': 1024, 'keep': 768}
PARITY_LIMITS = {'conch': 0.999, 'conchz': 0.9999, 'musk': 0.999, 'keep': 0.0001}

@dataclass
class VLModel:
    encoder: object
    tokenizer: object
    temperature: float
    learned_temperature: float | None

    def encode_text(self, texts: list[str]) -> np.ndarray:
        import torch
        from torch.nn import functional as F
        model, name, device = (self.encoder.model, self.encoder.name, self.encoder.device)
        batches = []
        with torch.inference_mode():
            for start in range(0, len(texts), 64):
                batch = texts[start:start + 64]
                if name == 'conch':
                    from conch.open_clip_custom import tokenize
                    vectors = F.normalize(model.encode_text(tokenize(self.tokenizer, batch).to(device)), dim=-1)
                elif name == 'conchz':
                    vectors = model.encode_text(model.tokenizer(batch).to(device), normalize=True)
                elif name == 'musk':
                    from musk import utils
                    ids, mask = zip(*(utils.xlm_tokenizer(text, self.tokenizer, max_len=100) for text in batch))
                    vectors = model(text_description=torch.tensor(ids, dtype=torch.long, device=device), padding_mask=torch.tensor(mask, dtype=torch.long, device=device), with_head=True, out_norm=True)[1]
                else:
                    tokens = self.tokenizer(batch, max_length=256, padding='max_length', truncation=True, return_tensors='pt')
                    vectors = model.encode_text({key: value.to(device) for key, value in tokens.items()})
                batches.append(vectors.float().cpu().numpy())
        result = np.concatenate(batches)
        norms = np.linalg.norm(result, axis=1)
        if result.shape != (len(texts), DIMS[name]) or not np.isfinite(result).all() or (not np.allclose(norms, 1, atol=0.003, rtol=0)):
            raise ValueError(f'{name}: invalid text embeddings')
        return result

def project_images(vl: VLModel, features: np.ndarray) -> np.ndarray:
    import torch
    from torch.nn import functional as F
    name, model, device = (vl.encoder.name, vl.encoder.model, vl.encoder.device)
    x = torch.from_numpy(features.astype(np.float32)).to(device)
    with torch.inference_mode():
        if name == 'conchz':
            output = model.project_image_features(x, normalize=True)
        elif name == 'musk':
            output = F.normalize(model.vision_head(x[:, :1024].to(vl.encoder.dtype)), dim=-1)
        else:
            output = F.normalize(x, dim=-1)
    array = output.float().cpu().numpy()
    if array.shape != (len(features), DIMS[name]) or not np.isfinite(features).all() or (not np.isfinite(array).all()) or (not np.allclose(np.linalg.norm(array, axis=1), 1, atol=0.003, rtol=0)):
        raise ValueError(f'{name}: invalid image projection')
    return array

def temperature_from_model(name, model):
    """Return the used logit multiplier and author learned multiplier separately."""
    learned=float(model.logit_scale.exp().item()) if hasattr(model,'logit_scale') else None
    used=100.0 if name=='musk' else learned
    if used is None or not np.isfinite(used) or used<=0:
        raise ValueError(f'{name}: invalid author temperature')
    return used,learned


def load_vl(name, models_lock, device='cuda'):
    """Load only caller-staged, hash-checked artifacts; never download models."""
    if name not in DIMS:raise ValueError('Expected conch, conchz, musk or keep')
    from vision.embedding.models import load_encoder
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    encoder=load_encoder(name,models_lock,device)
    model=encoder.model
    used,learned=temperature_from_model(name,model)
    if name=='conch':
        from conch.open_clip_custom import get_tokenizer
        tokenizer=get_tokenizer()
    elif name=='musk':
        from transformers import XLMRobertaTokenizer
        tokenizer=XLMRobertaTokenizer(str(Path(encoder.lock['sources']['musk']['path'])/'musk/models/tokenizer.spm'))
    elif name=='keep':
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(encoder.entry['snapshot'],trust_remote_code=True,local_files_only=True)
    elif name=='conchz':tokenizer=model.tokenizer
    else:raise ValueError('Zero-shot author text towers exist for conch, conchz, musk and keep only')
    return VLModel(encoder,tokenizer,used,learned)


def encode_crops(vl, images):
    readout={'conch':'proj','conchz':'features','musk':'ms','keep':'image'}[vl.encoder.name]
    return project_images(vl,vl.encoder.encode(images)[readout])
