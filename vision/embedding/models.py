"""Pinned image encoders and an independent model-card parity path (PER-637).

Heavy dependencies are imported only when an encoder is loaded. No credentials are
read by this module; all artifacts must already have been staged.
"""
from __future__ import annotations

import contextlib
from functools import partial
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

SPECS = {
    'uni2h': {'repo': 'MahmoodLab/UNI2-h', 'dims': {'cls': 1536}, 'arms': ['resize', 'tile']},
    'virchow2': {'repo': 'paige-ai/Virchow2', 'dims': {'cls': 1280, 'mean_patch': 1280}, 'arms': ['resize', 'tile']},
    'hoptimus1': {'repo': 'bioptimus/H-optimus-1', 'dims': {'cls': 1536}, 'arms': ['resize', 'tile']},
    'musk': {'repo': 'xiangjx/musk', 'dims': {'ms': 2048}, 'arms': ['resize']},
    'conch': {'repo': 'MahmoodLab/CONCH', 'dims': {'proj': 512, 'noproj': 512}, 'arms': ['resize']},
    'conchz': {'repo': 'MahmoodLab/CONCH-Z', 'dims': {'features': 768}, 'arms': ['resize']},
    'keep': {'repo': 'Astaxanthin/KEEP', 'dims': {'image': 768}, 'arms': ['resize']},
    'glopath': {'repo': None, 'dims': {'cls': 768}, 'arms': ['resize']},
}
SOURCES = {
    'musk': ('lilab-stanford/MUSK', '714b666969c1911e5efe70d991140a21030f4ef3'),
    'conch': ('mahmoodlab/CONCH', '141cc09c7d4ff33d8eda562bd75169b457f71a62'),
    'glopath': ('jiangnansss/Code-for-GloPath', '1f39131e0f74781de816d5020073a683971357e8'),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_lock(path=None):
    path = path or os.environ.get('GLOM_MODELS_LOCK')
    if not path:
        raise ValueError('Pass models.lock.json or set GLOM_MODELS_LOCK')
    return json.loads(Path(path).read_text())


def _uni_kwargs():
    import timm
    import torch
    return dict(img_size=224, patch_size=14, depth=24, num_heads=24,
                init_values=1e-5, embed_dim=1536, mlp_ratio=2.66667 * 2,
                num_classes=0, no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked,
                act_layer=torch.nn.SiLU, reg_tokens=8, dynamic_img_size=True)


def _load_state(path):
    import torch
    if Path(path).suffix == '.safetensors':
        from safetensors.torch import load_file
        return load_file(str(path), device='cpu')
    return torch.load(path, map_location='cpu', weights_only=True)


def _backbone(path):
    state = _load_state(path)
    # The released preliminary checkpoint is a flat DINO multicrop state dict.
    if not state or any(not (k.startswith('backbone.') or k.startswith('head.')) for k in state):
        raise ValueError('Expected flat GloPath backbone.* + head.* checkpoint')
    return {k.removeprefix('backbone.'): v for k, v in state.items() if k.startswith('backbone.')}


def _source_module(path):
    path = Path(path)
    spec = importlib.util.spec_from_file_location('per637_' + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    if path.name == 'vision_transformer.py':
        # Author ViT imports an unqualified utils; scope it to the pinned sibling.
        previous = sys.modules.get('utils')
        sys.modules['utils'] = _source_module(path.with_name('utils.py'))
        try:
            spec.loader.exec_module(mod)
        finally:
            if previous is None:
                sys.modules.pop('utils', None)
            else:
                sys.modules['utils'] = previous
    else:
        spec.loader.exec_module(mod)
    return mod


def _keep_model(entry):
    """Official KEEP with a scoped timm 1.0 factory-keyword compatibility shim.

    Author RenameLayerScale names its parameter `weight`, whereas stock timm uses
    `gamma`. Preserve that name, multiplication and strict checkpoint compatibility;
    only accept modern timm's device/dtype constructor keywords. The author module's
    global LayerScale assignment is always restored before leaving this function.
    """
    import torch
    import timm.models.vision_transformer as vit
    original = vit.LayerScale
    try:
        official = _source_module(Path(entry['snapshot']) / 'modeling_keep.py')

        class CompatibleLayerScale(official.RenameLayerScale):
            def __init__(self, dim, init_values=1e-5, inplace=False, device=None, dtype=None):
                torch.nn.Module.__init__(self)
                self.inplace = inplace
                self.weight = torch.nn.Parameter(init_values * torch.ones(dim, device=device, dtype=dtype))

        vit.LayerScale = CompatibleLayerScale
        config = official.KEEPConfig.from_pretrained(entry['snapshot'], local_files_only=True)
        model = official.KEEPModel(config)
        model.load_state_dict(_load_state(entry['weight']), strict=True)
        return model
    finally:
        vit.LayerScale = original


def _transforms(name, model):
    from torchvision import transforms as T
    if name in ('uni2h', 'virchow2'):
        from timm.data import resolve_data_config, create_transform
        return create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
    if name == 'hoptimus1':
        # UNI2-h's pinned resolved Resize uses bilinear interpolation and
        # antialias=True. Keep the full field of view; timm's H-optimus default
        # instead resizes to 256 and crops to 224 (PER-637 Amendment 5).
        return T.Compose([
            T.Resize(224, interpolation=T.InterpolationMode.BILINEAR, antialias=True),
            T.ToTensor(), T.Normalize(
                mean=(0.707223, 0.578729, 0.703617), std=(0.211883, 0.230117, 0.177517))])
    if name == 'musk':
        from timm.data.constants import IMAGENET_INCEPTION_MEAN, IMAGENET_INCEPTION_STD
        return T.Compose([T.Resize(384, interpolation=T.InterpolationMode.BICUBIC, antialias=True),
                          T.CenterCrop((384, 384)), T.ToTensor(),
                          T.Normalize(IMAGENET_INCEPTION_MEAN, IMAGENET_INCEPTION_STD)])
    if name == 'conchz':
        return model.eval_transform
    if name == 'keep':
        return T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
                          T.CenterCrop((224, 224)), T.ToTensor(),
                          T.Normalize((.485, .456, .406), (.229, .224, .225))])
    if name == 'glopath':
        import cv2
        import numpy as np
        import torch
        def transform(image):
            a = cv2.resize(np.asarray(image.convert('RGB')), (224, 224), interpolation=cv2.INTER_LINEAR)
            # Albumentations Normalize uses this float32 affine calculation.
            a = a.astype(np.float32)
            a -= np.asarray((.485, .456, .406), dtype=np.float32) * 255
            a *= 1 / (np.asarray((.229, .224, .225), dtype=np.float32) * 255)
            return torch.from_numpy(a.transpose(2, 0, 1).copy())
        return transform
    raise ValueError(name)


def _build(name, entry, lock, reference=False):
    import torch
    import timm
    path = entry['snapshot'] if name != 'glopath' else entry['checkpoint']
    if name == 'uni2h':
        if reference:
            # Model-card hub entry point, redirected to the exact staged snapshot.
            model = timm.create_model('local-dir:' + path, pretrained=True, **_uni_kwargs())
        else:
            model = timm.create_model('vit_giant_patch14_224', pretrained=False, **_uni_kwargs())
            model.load_state_dict(_load_state(entry['weight']), strict=True)
            cfg = json.loads((Path(path) / 'config.json').read_text())
            model.pretrained_cfg = cfg['pretrained_cfg']
    elif name == 'virchow2':
        model = timm.create_model('local-dir:' + path, pretrained=True,
                                  mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU)
    elif name == 'hoptimus1':
        # Card hub loader, using only the exact staged snapshot offline.
        model = timm.create_model('local-dir:' + path, pretrained=True,
                                  init_values=1e-5, dynamic_img_size=False)
    elif name == 'musk':
        source = Path(lock['sources']['musk']['path']).resolve()
        sys.path.insert(0, str(source))
        from musk import utils, modeling
        # Reject an already imported package from a different checkout.
        if Path(modeling.__file__).resolve() != source / 'musk/modeling.py':
            raise ValueError('MUSK was imported from outside the pinned source')
        model = timm.create_model('musk_large_patch16_384')
        # The card loader uses the already verified snapshot; no hub lookup occurs
        # when model.safetensors exists in local_dir.
        utils.load_model_and_may_interpolate('hf_hub:xiangjx/musk', model,
                                             'model|module', '', local_dir=path)
        model.to(dtype=torch.float16)
    elif name == 'conch':
        sys.path.insert(0, lock['sources']['conch']['path'])
        from conch.open_clip_custom import create_model_from_pretrained
        model, transform = create_model_from_pretrained('conch_ViT-B-16', checkpoint_path=entry['weight'])
        return model, transform
    elif name == 'keep':
        model = _keep_model(entry)
    elif name == 'conchz':
        from transformers import AutoModel
        model = AutoModel.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    elif name == 'glopath':
        if reference:
            src = Path(lock['sources']['glopath']['path']) / '1-Codes/0-pretrian/vision_transformer.py'
            model = _source_module(src).vit_base(patch_size=16, num_classes=0)
        else:
            model = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=0,
                                      qkv_bias=True, norm_layer=partial(torch.nn.LayerNorm, eps=1e-6))
        model.load_state_dict(_backbone(path), strict=True)
    else:
        raise ValueError(f'Unsupported model {name}; gated top-ups require a reviewed adapter')
    if reference and name == 'hoptimus1':
        from torchvision import transforms as T
        # Literal card snippet, applied to a 224px input by reference_encode.
        # Do not inherit timm geometry or the production transform here.
        transform = T.Compose([T.ToTensor(), T.Normalize(
            mean=(0.707223, 0.578729, 0.703617), std=(0.211883, 0.230117, 0.177517))])
    else:
        transform = _transforms(name, model)
    if reference and name == 'musk':
        from torchvision import transforms
        from timm.data.constants import IMAGENET_INCEPTION_MEAN, IMAGENET_INCEPTION_STD
        # Literal model-card preprocessing, separate from production construction.
        transform = transforms.Compose([
            transforms.Resize(384, interpolation=3, antialias=True),
            transforms.CenterCrop((384, 384)), transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_INCEPTION_MEAN, std=IMAGENET_INCEPTION_STD)])
    if reference and name == 'keep':
        from torchvision import transforms
        # Model-card block kept separate from production preprocessing.
        transform = transforms.Compose([
            transforms.Resize(size=224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(size=(224, 224)), transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])
    if reference and name == 'glopath':
        import albumentations as A
        from albumentations.pytorch import ToTensorV2
        import numpy as np
        # Literal author validTrans, with the handoff's explicit RGB input.
        author_transform = A.Compose([A.Resize(224, 224),
            A.Normalize(mean=[.485, .456, .406], std=[.229, .224, .225]), ToTensorV2(p=1)], p=1)
        transform = lambda image: author_transform(image=np.asarray(image.convert('RGB')))['image']
    return model, transform


def _readouts(name, model, x):
    if name == 'musk':
        return {'ms': model(image=x, with_head=False, out_norm=False,
                            ms_aug=True, return_global=True)[0]}
    if name == 'virchow2':
        out = model(x)
        if out.shape[1:] != (261, 1280):
            raise ValueError(f'Unexpected Virchow2 token shape {out.shape}')
        return {'cls': out[:, 0], 'mean_patch': out[:, 5:].mean(1)}
    if name == 'conch':
        return {'proj': model.encode_image(x, proj_contrast=True, normalize=True),
                'noproj': model.encode_image(x, proj_contrast=False, normalize=False)}
    if name == 'conchz':
        return {'features': model.encode_image_features(x)}
    if name == 'keep':
        return {'image': model.encode_image(x)}
    return {'cls': model(x)}


class Encoder:
    def __init__(self, name, lock, device):
        import torch
        self.name, self.lock, self.device = name, lock, str(device)
        self.entry = lock['models'][name]
        if self.entry.get('status') != 'ready':
            raise ValueError(f'{name} is not staged')
        if name == 'glopath':
            if sha256(self.entry['checkpoint']) != self.entry['sha256']:
                raise ValueError('GloPath checkpoint changed after staging')
        else:
            for file, digest in self.entry['files'].items():
                if sha256(Path(self.entry['snapshot']) / file) != digest:
                    raise ValueError(f'{name}: staged artifact changed: {file}')
        if name in lock.get('sources', {}):
            source = lock['sources'][name]
            for file, digest in source['files'].items():
                if sha256(Path(source['path']) / file) != digest:
                    raise ValueError(f'{name}: pinned source changed: {file}')
        self.model, self.transform = _build(name, self.entry, lock)
        self.model.eval().to(device)
        self.dtype = torch.float16 if name in ('virchow2', 'hoptimus1', 'musk') else torch.bfloat16 if name == 'uni2h' else None

    def to(self, device):
        self.device = str(device)
        self.model.to(device)
        return self

    def metadata(self):
        import importlib.metadata
        packages = {}
        package_names = ('torch', 'torchvision', 'timm', 'transformers', 'huggingface-hub', 'albumentations', 'opencv-python-headless')
        if self.name == 'musk':
            package_names += ('einops', 'fairscale')
        for package in package_names:
            try:
                packages[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                pass
        metadata = dict(name=self.name, **(self.entry | SPECS[self.name]),
                    transform=repr(self.transform) if self.name != 'glopath' else 'OpenCV INTER_LINEAR 224x224; RGB; ImageNet Normalize',
                    precision=str(self.dtype or 'float32'), packages=packages,
                    conch_normalize={'proj': True, 'noproj': False} if self.name == 'conch' else None,
                    source=self.lock.get('sources', {}).get(self.name),
                    compatibility='Official RenameLayerScale with scoped device/dtype keyword support; strict state loading' if self.name == 'keep' else None)
        if self.name == 'musk':
            metadata['readout_aliases'] = {'cls': {'readout': 'ms', 'slice': [0, 1024]}}
        return metadata

    def _context(self):
        import torch
        return torch.autocast('cuda', dtype=self.dtype) if self.device.startswith('cuda') and self.dtype and self.name != 'musk' else contextlib.nullcontext()

    def encode(self, images):
        import numpy as np
        import torch
        if not images:
            return {k: np.empty((0, d), dtype=np.float32) for k, d in SPECS[self.name]['dims'].items()}
        x = torch.stack([self.transform(im.convert('RGB')) for im in images]).to(self.device)
        if self.name == 'musk':
            x = x.to(dtype=torch.float16)
        with torch.inference_mode(), self._context():
            output = _readouts(self.name, self.model, x)
        arrays = {k: v.float().cpu().numpy() for k, v in output.items()}
        for key, dim in SPECS[self.name]['dims'].items():
            if arrays[key].shape != (len(images), dim) or not np.isfinite(arrays[key]).all():
                raise ValueError(f'{self.name}/{key}: invalid shape or non-finite values')
        return arrays

    def reference_encode(self, images):
        """Separate model + transform; one image per call; explicit official readouts.

        This intentionally does not call encode() or _readouts(). GloPath additionally
        compares timm against the authors' own ViT implementation and validTrans.
        """
        import numpy as np
        import torch
        self.model.to('cpu')
        if self.device.startswith('cuda'):
            torch.cuda.empty_cache()
        model = None
        result = {key: [] for key in SPECS[self.name]['dims']}
        try:
            model, transform = _build(self.name, self.entry, self.lock, reference=True)
            model.eval().to(self.device)
            with torch.inference_mode(), self._context():
                if self.name == 'musk':
                    # MultiScaleForward concatenates scale-1 CLS with scale-2
                    # mean CLS. Verify exact identity on the parity batch before
                    # treating the first 1024 columns as the plain CLS readout.
                    x = torch.stack([transform(image.convert('RGB')) for image in images])
                    x = x.to(device=self.device, dtype=torch.float16)
                    ms = model(image=x, with_head=False, out_norm=False,
                               ms_aug=True, return_global=True)[0]
                    cls = model(image=x, with_head=False, out_norm=False,
                                ms_aug=False, return_global=True)[0]
                    if ms.shape != (len(images), 2048) or cls.shape != (len(images), 1024):
                        raise ValueError('Unexpected MUSK model-card readout dimensions')
                    if not torch.equal(ms[:, :1024], cls):
                        raise ValueError('MUSK plain CLS is not an exact slice of MS; retain both readouts')
                    del x, ms, cls
                for image in images:
                    image = image.convert('RGB')
                    if self.name == 'hoptimus1' and image.size != (224, 224):
                        from torchvision import transforms as T
                        # Independent adaptation to the card's 224px input;
                        # already sized tiles go straight to the literal snippet.
                        image = T.Resize(224, interpolation=T.InterpolationMode.BILINEAR,
                                         antialias=True)(image)
                    x = transform(image).unsqueeze(0).to(self.device)
                    if self.name == 'musk':
                        x = x.to(dtype=torch.float16)
                        values = {
                            'ms': model(image=x, with_head=False, out_norm=False,
                                        ms_aug=True, return_global=True)[0]}
                    elif self.name == 'virchow2':
                        output = model(x)
                        values = {'cls': output[:, 0], 'mean_patch': output[:, 5:].mean(1)}
                    elif self.name == 'conch':
                        values = {'proj': model.encode_image(x, normalize=True, proj_contrast=True),
                                  'noproj': model.encode_image(x, normalize=False, proj_contrast=False)}
                    elif self.name == 'conchz':
                        values = {'features': model.encode_image_features(x)}
                    elif self.name == 'keep':
                        values = {'image': model.encode_image(x)}
                    else:
                        values = {'cls': model(x)}
                    for key, value in values.items():
                        result[key].append(value.float().cpu().numpy())
            arrays = {key: np.concatenate(value) for key, value in result.items()}
            if any(not np.isfinite(value).all() for value in arrays.values()):
                raise ValueError('Non-finite official reference')
            return arrays
        finally:
            del model
            if self.device.startswith('cuda'):
                torch.cuda.empty_cache()
            self.model.to(self.device)


def load_encoder(name, lock_path=None, device='cuda'):
    return Encoder(name, read_lock(lock_path), device)
