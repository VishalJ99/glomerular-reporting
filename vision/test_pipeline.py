"""Bounded CPU checks: fitted payload reload, stain omission, crop geometry."""
import json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from vision.probe.train import _build_mil_model
from vision.probe.export import save_refit
from vision.predict import stain_predict

class PackageImportTest(unittest.TestCase):
    def test_entrypoints_resolve_the_probe_training_module(self):
        import importlib
        probe=importlib.import_module('vision.probe.train')
        inference=importlib.import_module('vision.predict')
        entry=importlib.import_module('vision.train')
        self.assertEqual(Path(probe.__file__).resolve(),(Path(__file__).parent/'probe/train.py').resolve())
        self.assertIs(inference._build_mil_model,probe._build_mil_model)
        self.assertIs(entry.train,probe.train)
        self.assertEqual(probe.RaggedMILModel.__module__,'vision.probe.models.mil')

class ExportTest(unittest.TestCase):
    def test_tensor_roundtrip_matches_raw_forward(self):
        torch.manual_seed(7)
        cfg={'pooling':'clinical_routed','focal_pool':'focal_lse','diffuse_pool':'noisy_or',
             'proportion_pool':'mean_prob','normalize_by_bag_size':True,'bottleneck_dim':128,
             'bottleneck_dropout':.2}
        x=torch.randn(9,2048);prior=torch.tensor([.2,.5,.7]);active=torch.tensor([0,2]);focal=torch.tensor([1,0,0],dtype=torch.bool)
        regimes=torch.tensor([0,1,2]);model=_build_mil_model(2048,2,torch.logit(prior[active]),focal[active],regimes[active],9,0,cfg,None)
        model.eval();mu=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(1e-6)
        with torch.no_grad():expected=model.forward_outputs((x-mu)/sd,torch.zeros(9,dtype=torch.long),1,weights=None,bag_extra=None,infer=True)['prob'].clamp(1e-7,1-1e-7)[0]
        with tempfile.TemporaryDirectory() as tmp:
            save_refit({**cfg,'_export_dir':tmp},42,model,{'features':x,'bag_extra':None},2048,prior,active,focal,regimes,9,10,.02)
            actual=stain_predict(x.numpy(),Path(tmp),0,0)
            np.testing.assert_allclose(actual[active],expected.numpy(),atol=1e-7,rtol=1e-6)
            self.assertEqual(actual[1],prior[1].item())
            state=torch.load(Path(tmp)/'fold0-stain0.pt',weights_only=True)
            self.assertTrue(all(torch.is_tensor(v) for v in state.values()))
            self.assertFalse(any('optimizer' in k for k in state))


class CropTest(unittest.TestCase):
    def test_physical_minimum_and_stain_order(self):
        from unittest.mock import patch
        from PIL import Image
        from vision import embed
        class SyntheticSlide:
            mpp0=(.25,.25);dims0=(2048,2048);levels=[(2048,2048),(1024,1024),(512,512)]
            def __init__(self,path):pass
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self,k,x,y,w,h):return Image.new('RGB',(w,h),'white')
        doc={'slides':[{'path':'synthetic.svs','stain':'PAS','boxes':[[10,10,110,110],[500,500,600,600]]}]}
        with patch.object(embed,'Slide',SyntheticSlide):
            result=list(embed.batches(doc,1))
        self.assertEqual([s for _,s in result],[[1],[1]])
        self.assertEqual([im[0].size for im,_ in result],[(453,453),(453,453)])

class ForegroundTest(unittest.TestCase):
    def test_native_grid_ignores_unevaluated_predictions(self):
        from vision.foreground import grid_document
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'grid.npz'
            probabilities=np.ones((3,3,3),dtype=np.float32)
            np.savez(path,slide_dimensions=[1536,1536],grid_step_level0=512,
                     evaluated=np.zeros((3,3),dtype=bool),probabilities=probabilities)
            result=grid_document(path)
            self.assertEqual(result['checked_regions'][0]['cells'],[])

    def test_native_grid_rejects_foreign_geometry(self):
        from vision.foreground import grid_document
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'grid.npz'
            np.savez(path,slide_dimensions=[1536,1536],grid_step_level0=256,
                     evaluated=np.ones((3,3),dtype=bool),probabilities=np.ones((3,3,3),dtype=np.float32))
            with self.assertRaises(ValueError):grid_document(path)

if __name__=='__main__':unittest.main()
