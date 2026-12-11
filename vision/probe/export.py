"""Persist only fitted tensors and anonymous numerical metadata for e32 refits."""
from pathlib import Path
import json
import torch


def save_refit(config, seed, model, subset, n_std_cols, prior, act_cols,
               focal, regimes, median_bag, epoch, wd):
    destination = config.get('_export_dir')
    if not destination:
        return
    if subset['bag_extra'] is not None:
        raise ValueError('The paper e32 export has no bag covariates')
    folder = Path(destination)
    folder.mkdir(parents=True, exist_ok=True)
    name = f'fold{(seed-42)//10}-stain{(seed-42)%10}'
    if not 0 <= (seed-42)//10 < 5 or not 0 <= (seed-42)%10 < 3:
        raise ValueError('Expected paper e32 five-fold three-stain seed schedule')
    x = subset['features'][:, :n_std_cols]
    tensors = {'model.'+k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
    tensors.update(mean=x.mean(0).cpu(), std=x.std(0, unbiased=False).clamp_min(1e-6).cpu(),
                   prior=prior.cpu(), active_columns=act_cols.cpu(),
                   focal=focal[act_cols].cpu(), regimes=regimes[act_cols].cpu())
    assert all(torch.is_tensor(v) for v in tensors.values())
    torch.save(tensors, folder / (name+'.pt'))
    metadata = dict(seed=int(seed), epoch=int(epoch), weight_decay=float(wd),
                    in_features=int(subset['features'].shape[1]), n_std_cols=int(n_std_cols),
                    median_bag=float(median_bag), model_config={k:v for k,v in config.items() if not k.startswith('_')})
    (folder/(name+'.json')).write_text(json.dumps(metadata, indent=2)+'\n')
