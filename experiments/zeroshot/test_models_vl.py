"""Numeric/fake-tower checks; no models, checkpoints or images downloaded."""
import types,unittest
import numpy as np
from .models_vl import DIMS,SOURCE_ARRAYS,temperature_from_model

class Scalar:
    def __init__(self,value):self.value=value
    def exp(self):return Scalar(np.exp(self.value))
    def item(self):return self.value

class AdapterTests(unittest.TestCase):
    def test_learned_and_musk_temperature(self):
        model=types.SimpleNamespace(logit_scale=Scalar(np.log(7.0)))
        for name in ('conch','conchz','keep'):
            used,learned=temperature_from_model(name,model)
            self.assertAlmostEqual(used,7.0);self.assertAlmostEqual(learned,7.0)
        used,learned=temperature_from_model('musk',model)
        self.assertEqual(used,100.0);self.assertAlmostEqual(learned,7.0)
        with self.assertRaises(ValueError):temperature_from_model('keep',object())
    def test_all_four_readout_dimensions(self):
        self.assertEqual(set(DIMS),{'conch','conchz','musk','keep'})
        self.assertEqual(SOURCE_ARRAYS['musk'][1],2048)
        self.assertEqual(DIMS['musk'],1024)
    def test_author_image_projections(self):
        try:import torch
        except ImportError:self.skipTest('torch environment required for numeric projection checks')
        from .models_vl import VLModel,project_images,encode_crops
        from torch.nn import functional as F
        class Model:
            vision_head=staticmethod(lambda x:x)
            project_image_features=staticmethod(lambda x,normalize:F.normalize(x,dim=-1))
        readouts={'conch':'proj','conchz':'features','musk':'ms','keep':'image'}
        for name,dim in DIMS.items():
            n=2048 if name=='musk' else dim
            features=np.arange(1,2*n+1,dtype=np.float32).reshape(2,n)
            encoder=types.SimpleNamespace(name=name,model=Model(),device='cpu',dtype=torch.float32,encode=lambda images,x=features,k=readouts[name]:{k:x})
            vl=VLModel(encoder,None,100.0,None)
            actual=encode_crops(vl,[object(),object()])
            expected=features[:,:1024] if name=='musk' else features
            expected=expected/np.linalg.norm(expected,axis=1,keepdims=True)
            self.assertEqual(actual.shape,(2,dim));np.testing.assert_allclose(actual,expected,rtol=2e-6,atol=1e-7)
            np.testing.assert_allclose(np.linalg.norm(actual,axis=1),1,atol=1e-6)
