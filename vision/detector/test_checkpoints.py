import tempfile,unittest
from pathlib import Path
import torch
from .checkpoints import load_stage1

class Stage1CheckpointTest(unittest.TestCase):
    def test_released_and_native_states_load_strictly(self):
        source=torch.nn.Linear(2,1);config={'seed':648,'backbone':'synthetic'}
        with tempfile.TemporaryDirectory() as tmp:
            for name,payload in [('released.pt',source.state_dict()),('native.pt',{'state_dict':source.state_dict(),'config':config})]:
                with self.subTest(format=name):
                    path=Path(tmp)/name;torch.save(payload,path)
                    restored=torch.nn.Linear(2,1);restored.load_state_dict(load_stage1(path,config),strict=True)
                    for a,b in zip(source.parameters(),restored.parameters()):torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_native_configuration_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'native.pt';torch.save({'state_dict':{'weight':torch.ones(1)},'config':{'seed':1}},path)
            with self.assertRaisesRegex(ValueError,'configuration'):load_stage1(path,{'seed':648})

    def test_nontensor_flat_payload_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'bad.pt';torch.save({'weight':torch.ones(1),'optimizer':'not a tensor'},path)
            with self.assertRaisesRegex(ValueError,'tensor values'):load_stage1(path,{})

if __name__=='__main__':unittest.main()
