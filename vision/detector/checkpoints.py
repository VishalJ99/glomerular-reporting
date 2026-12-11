"""Safe stage1 loading for released tensors and native reader-training output."""
import torch


def load_stage1(path,config):
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    if not isinstance(checkpoint,dict):raise ValueError('Expected stage1 tensor dictionary or native checkpoint')
    if 'state_dict' in checkpoint:
        if set(checkpoint)!={'state_dict','config'}:
            raise ValueError('Expected native stage1 state_dict and config only')
        if checkpoint['config']!=config:raise ValueError('Stage1 does not match frozen e05 configuration')
        state=checkpoint['state_dict']
    else:
        state=checkpoint
    if not isinstance(state,dict) or not state or not all(isinstance(k,str) and torch.is_tensor(v) for k,v in state.items()):
        raise ValueError('Stage1 state must contain tensor values only')
    return state
