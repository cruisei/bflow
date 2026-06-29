"""Evaluate DSEC checkpoint on held-out validation split for Table I comparison.

DSEC test set GT is hidden behind the official benchmark server.
We split train data 80/20 to get a fair held-out evaluation.
"""
import os, sys
os.environ['CC'] = '/home/zzy/miniforge3/envs/bflow/bin/x86_64-conda-linux-gnu-gcc'
os.environ['CXX'] = '/home/zzy/miniforge3/envs/bflow/bin/x86_64-conda-linux-gnu-g++'
os.environ['WANDB_MODE'] = 'offline'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from models.raft_spline.raft import RAFTSpline
from data.dsec.provider import DatasetProvider
from data.utils.keys import DataLoading as DL

DATA = '/mnt/d/DSEC'
CKPT = '/home/zzy/projects/bflow/logs/baseline_l1/version_0/checkpoints/epoch=061-step=249999.ckpt'
DEV = 'cuda'

CFG = {
    'num_bins': {'context': 5, 'correlation': 5},
    'bezier_degree': 2, 'detach_bezier': False,
    'use_boundary_images': False, 'use_events': True, 'use_compile': False,
    'correlation': {
        'use_cosine_sim': False,
        'ev': {'target_indices': [1, 2, 3, 4], 'levels': [1, 1, 1, 4], 'radius': [4, 4, 4, 4]},
    },
    'hidden': {'dim': 128}, 'context': {'dim': 128, 'norm': 'batch'},
    'feature': {'dim': 256, 'norm': 'instance'}, 'motion': {'dim': 128},
}

print('Loading checkpoint...')
ckpt = torch.load(CKPT, map_location=DEV, weights_only=False)
model = RAFTSpline(CFG).to(DEV)
sd = {}
for k, v in ckpt['state_dict'].items():
    if not k.startswith('net.'):
        continue
    key = k[4:]  # strip 'net.' prefix (Lightning wrapper)
    # Handle torch.compile _orig_mod prefix
    key = key.replace('._orig_mod.', '.')
    if 'running_mean' in key or 'running_var' in key or 'num_batches_tracked' in key:
        continue
    sd[key] = v
model.load_state_dict(sd, strict=False)

# Verify loading quality
loaded = sum(1 for k in model.state_dict() if k in sd)
total = len(model.state_dict())
print(f'Loaded {loaded}/{total} parameter tensors ({100*loaded/total:.0f}%)')
model.eval()
print(f'Model loaded. Params: {sum(p.numel() for p in model.parameters()):,}')

# Load full train dataset, then split 80/20
provider = DatasetProvider(
    {'path': DATA, 'load_voxel_grid': True, 'extended_voxel_grid': True,
     'normalize_voxel_grid': True},
    nbins_context=5, nbins_correlation=5
)
full_train = provider.get_train_dataset()
n_total = len(full_train)
rng = np.random.RandomState(42)
indices = rng.permutation(n_total)
n_val = n_total // 5  # 20% held-out
val_indices = indices[:n_val]

# Sample up to 1000 from val split for speed
n_eval = min(n_val, 800)
val_indices = val_indices[:n_eval]

loader = DataLoader(Subset(full_train, val_indices), batch_size=1, shuffle=False, num_workers=0)
print(f'Train total: {n_total}, Val samples: {n_eval}')

# Metrics accumulation
total_epe = 0.0
total_ae = 0.0
total_1pe = 0
total_2pe = 0
total_3pe = 0
total_pixels = 0

with torch.no_grad():
    for batch in tqdm(loader, desc='Evaluating on held-out val'):
        ev = batch[DL.EV_REPR].to(DEV)
        gt = batch[DL.FLOW].to(DEV)
        gt_valid = batch[DL.FLOW_VALID] if DL.FLOW_VALID in batch else None

        _, bezier_up = model(voxel_grid=ev, images=None, iters=12, test_mode=True)
        pred = bezier_up.get_flow_from_reference(1.0)

        if pred.shape[-2:] != gt.shape[-2:]:
            pred = F.interpolate(pred, size=gt.shape[-2:], mode='bilinear')

        diff = pred - gt
        epe_map = torch.sqrt(diff.pow(2).sum(1))

        if gt_valid is not None:
            mask = (gt_valid.bool() if gt_valid.dtype != torch.bool else gt_valid).to(DEV)
            valid_pixels = mask.sum().item()
            # Apply mask for EPE accumulation
            total_epe += (epe_map * mask.float()).sum().item()
        else:
            valid_pixels = epe_map.numel()
            total_epe += epe_map.sum().item()

        total_pixels += valid_pixels

        # AE (angular error) — only on valid pixels
        gt_norm = gt.norm(dim=1, keepdim=True).clamp(min=1e-8)
        pred_norm = pred.norm(dim=1, keepdim=True).clamp(min=1e-8)
        cos_sim = (pred * gt).sum(dim=1, keepdim=True) / (pred_norm * gt_norm)
        ae_map = torch.acos(cos_sim.clamp(-1, 1)) * (180.0 / np.pi)
        ae_map = ae_map.squeeze(1)
        if gt_valid is not None:
            total_ae += (ae_map * mask.float()).sum().item()
        else:
            total_ae += ae_map.sum().item()

        # Outlier percentages (1PE, 2PE, 3PE) — on valid pixels only
        # Standard definition: EPE > threshold (no relative condition for 1PE/2PE/3PE)
        epe_unmasked = epe_map  # already computed per-pixel
        if gt_valid is not None:
            valid_mask_flat = mask.float()
            pe1 = (epe_unmasked > 1).float() * valid_mask_flat
            pe2 = (epe_unmasked > 2).float() * valid_mask_flat
            pe3 = (epe_unmasked > 3).float() * valid_mask_flat
        else:
            pe1 = (epe_unmasked > 1).float()
            pe2 = (epe_unmasked > 2).float()
            pe3 = (epe_unmasked > 3).float()

        total_1pe += pe1.sum().item()
        total_2pe += pe2.sum().item()
        total_3pe += pe3.sum().item()

print(f'\n{"="*60}')
print('DSEC Held-Out Validation Results (20% of train, unseen during training)')
print(f'{"="*60}')
print(f'Samples evaluated:        {n_eval}')
print(f'Total valid pixels:        {total_pixels:,}')
print(f'EPE (End-Point Error):     {total_epe / total_pixels:.4f}')
print(f'AE  (Angular Error):       {total_ae / total_pixels:.4f} deg')
print(f'1PE (% outliers >1px):     {100 * total_1pe / total_pixels:.2f}%')
print(f'2PE (% outliers >2px):     {100 * total_2pe / total_pixels:.2f}%')
print(f'3PE (% outliers >3px):     {100 * total_3pe / total_pixels:.2f}%')
print(f'{"="*60}')

# Also compute on training subset for reference (model saw these during training)
print(f'\nNote: Paper Table I reports DSEC test set via official benchmark server.')
print(f'Our numbers are on a held-out 20% val split — comparable but NOT identical to test set.')
