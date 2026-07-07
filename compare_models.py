"""对比两个 checkpoint 在相同样本上的预测 / Side-by-side model comparison."""
import os, sys
os.environ['CC'] = '/home/zzy/miniforge3/envs/bflow/bin/x86_64-conda-linux-gnu-gcc'
os.environ['CXX'] = '/home/zzy/miniforge3/envs/bflow/bin/x86_64-conda-linux-gnu-g++'
os.environ['WANDB_MODE'] = 'offline'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from torch.utils.data import DataLoader, Subset
from pathlib import Path

from models.raft_spline.raft import RAFTSpline
from data.dsec.provider import DatasetProvider
from data.utils.keys import DataLoading as DL
from visualize_flow import flow_to_color, draw_flow_streamlines

DEV = 'cuda'
DATA = '/mnt/d/DSEC'
PRETRAINED_CKPT = '/mnt/d/DSEC/E_LU4_BD2.ckpt'
OUR_CKPT = '/home/zzy/projects/bflow/logs/baseline_l1/version_0/checkpoints/epoch=061-step=249999.ckpt'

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

def load_model(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location=DEV, weights_only=False)
    model = RAFTSpline(CFG).to(DEV).eval()
    sd = {}
    for k, v in ckpt['state_dict'].items():
        if not k.startswith('net.'):
            continue
        key = k[4:]
        key = key.replace('._orig_mod.', '.')  # handle torch.compile wrap
        sd[key] = v
    model.load_state_dict(sd, strict=False)
    return model

def eval_one(model, batch):
    ev = batch[DL.EV_REPR].to(DEV)
    gt = batch[DL.FLOW].to(DEV)
    gt_valid = batch.get(DL.FLOW_VALID, None)
    with torch.no_grad():
        _, bezier_up = model(voxel_grid=ev, images=None, iters=12, test_mode=True)
        pred = bezier_up.get_flow_from_reference(1.0)
        if pred.shape[-2:] != gt.shape[-2:]:
            pred = F.interpolate(pred, size=gt.shape[-2:], mode='bilinear')
    diff = pred - gt
    epe = torch.sqrt(diff.pow(2).sum(1))
    if gt_valid is not None:
        mask = gt_valid.bool().to(DEV)
        epe_val = epe[mask].mean().item()
    else:
        epe_val = epe.mean().item()
    return pred[0].cpu(), epe[0].cpu(), epe_val

print('Loading models...')
model_pretrained = load_model(PRETRAINED_CKPT)
model_ours = load_model(OUR_CKPT)
print('Both models loaded.')

print('Loading data...')
provider = DatasetProvider(
    {'path': DATA, 'load_voxel_grid': True, 'extended_voxel_grid': True,
     'normalize_voxel_grid': True}, nbins_context=5, nbins_correlation=5)
ds = provider.get_train_dataset()

# Pick samples with good GT coverage
rng = np.random.RandomState(123)
indices = rng.choice(len(ds), 20, replace=False)
loader = DataLoader(Subset(ds, indices), batch_size=1, shuffle=False, num_workers=0)

# Find 3 samples with decent valid fraction
samples = []
for i, batch in enumerate(loader):
    gt_valid = batch.get(DL.FLOW_VALID, None)
    if gt_valid is not None:
        vf = gt_valid.float().mean().item()
    else:
        vf = 1.0
    samples.append((indices[i], batch, vf))
samples.sort(key=lambda x: -x[2])  # sort by valid fraction descending
top_samples = samples[:3]

# ── Generate comparison figure ──
fig = plt.figure(figsize=(20, 14))
gs = GridSpec(3, 4, figure=fig, hspace=0.3, wspace=0.2)

for row, (idx, batch, vf) in enumerate(top_samples):
    gt = batch[DL.FLOW].to(DEV)
    gt_valid = batch.get(DL.FLOW_VALID, None)
    gt_np = gt[0].cpu()
    ev = batch[DL.EV_REPR]

    pred_p, epe_p, epe_val_p = eval_one(model_pretrained, batch)
    pred_o, epe_o, epe_val_o = eval_one(model_ours, batch)

    max_flow = max(gt_np.norm(dim=0).max().item(), pred_p.norm(dim=0).max().item(),
                   pred_o.norm(dim=0).max().item())

    # Column 0: GT
    ax = fig.add_subplot(gs[row, 0])
    gt_rgb = flow_to_color(gt_np, max_flow=max_flow)
    valid_mask = gt_valid[0].bool() if gt_valid is not None else torch.ones_like(gt_np[0], dtype=torch.bool)
    gt_rgb[~valid_mask.numpy()] = 0.3
    ax.imshow(gt_rgb)
    draw_flow_streamlines(ax, gt_np, step=20, color='white', lw=0.3, alpha=0.5)
    ax.set_title(f'GT Flow (valid={vf:.0%})', fontsize=10)
    ax.axis('off')

    # Column 1: Pretrained
    ax = fig.add_subplot(gs[row, 1])
    ax.imshow(flow_to_color(pred_p, max_flow=max_flow))
    draw_flow_streamlines(ax, pred_p, step=20, color='white', lw=0.3, alpha=0.5)
    ax.set_title(f'Pretrained (EPE={epe_val_p:.2f})', fontsize=10)
    ax.axis('off')

    # Column 2: Ours
    ax = fig.add_subplot(gs[row, 2])
    ax.imshow(flow_to_color(pred_o, max_flow=max_flow))
    draw_flow_streamlines(ax, pred_o, step=20, color='white', lw=0.3, alpha=0.5)
    ax.set_title(f'Ours 250k (EPE={epe_val_o:.2f})', fontsize=10)
    ax.axis('off')

    # Column 3: EPE maps side by side
    ax = fig.add_subplot(gs[row, 3])
    epe_compare = np.hstack([epe_p.numpy(), epe_o.numpy()])
    ax.imshow(epe_compare, cmap='hot', aspect='auto')
    ax.axvline(epe_p.shape[1], color='cyan', linewidth=1, linestyle='--')
    ax.set_title(f'EPE: Pretrained (L) vs Ours (R)', fontsize=10)
    ax.axis('off')

    print(f'Sample {idx} (valid={vf:.0%}): Pretrained EPE={epe_val_p:.2f}, Ours EPE={epe_val_o:.2f}')

fig.suptitle('Model Comparison: Pretrained vs Ours (250k steps from scratch)', fontsize=14, y=0.995)
out_path = Path('compare_models.png')
fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
plt.close(fig)
print(f'\nSaved: {out_path}')
