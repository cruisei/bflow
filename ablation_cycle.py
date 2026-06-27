"""
Cycle Consistency Ablation Experiments
Tests 4 variants on DSEC data (5000 steps each, 100 samples)
"""
import os, sys, time, copy
os.environ['CC'] = '/home/zzy/miniforge3/envs/bflow/bin/x86_64-conda-linux-gnu-gcc'
os.environ['CXX'] = '/home/zzy/miniforge3/envs/bflow/bin/x86_64-conda-linux-gnu-g++'
os.environ['WANDB_MODE'] = 'offline'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

from models.raft_spline.raft import RAFTSpline
from models.raft_utils.utils import coords_grid
from utils.losses import cycle_consistency_loss, l1_loss_channel_masked, charbonnier_loss
from data.multiflow2d.provider import DatasetProvider as MFProvider
from data.dsec.provider import DatasetProvider as DSProvider

DATA = '/mnt/d/DSEC'
DEV = 'cuda'
STEPS = 5000
SUBSET = 100

CFG_DSEC = {
    'num_bins': {'context': 5, 'correlation': 5},
    'bezier_degree': 2, 'detach_bezier': False,
    'use_boundary_images': False, 'use_events': True, 'use_compile': False,
    'correlation': {
        'use_cosine_sim': False,
        'ev': {'target_indices': [1, 2, 3, 4], 'levels': [1, 1, 1, 4], 'radius': [4, 4, 4, 4]},
    },
    'hidden': {'dim': 128}, 'context': {'dim': 128, 'norm': 'instance'},
    'feature': {'dim': 256, 'norm': 'instance'}, 'motion': {'dim': 128},
}

def get_dsec_data():
    prov = DSProvider({'path': DATA, 'load_voxel_grid': True, 'extended_voxel_grid': True,
                        'normalize_voxel_grid': True}, nbins_context=5, nbins_correlation=5)
    ds = prov.get_train_dataset()
    rng = np.random.RandomState(42)
    idx = rng.choice(len(ds), SUBSET, replace=False)
    return DataLoader(Subset(ds, idx), batch_size=1, shuffle=True, num_workers=0)

def train_loop(model, loader, steps, loss_fn, desc=''):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    history = []
    pbar = tqdm(range(steps), desc=desc)
    from data.utils.keys import DataLoading as DL
    for step in pbar:
        try: batch = next(iter(loader))
        except StopIteration: break
        opt.zero_grad()
        ev = batch[DL.EV_REPR].to(DEV)
        imgs = batch[DL.IMG] if DL.IMG in batch else None
        if imgs is not None:
            imgs = [img.to(DEV) for img in imgs]
        bpreds = model(voxel_grid=ev, images=imgs, iters=12, test_mode=False)
        gt = batch[DL.FLOW].to(DEV)
        fp = bpreds[-1].get_flow_from_reference(1.0)
        if fp.shape[-2:] != gt.shape[-2:]: fp = F.interpolate(fp, size=gt.shape[-2:], mode='bilinear')
        total, l1_val, cycle_val = loss_fn(model, bpreds, ev, fp, gt)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        history.append({'l1': l1_val, 'cycle': cycle_val, 'total': total.item()})
        if step % 500 == 0:
            pbar.set_postfix({'L1': f'{l1_val:.3f}', 'CL': f'{cycle_val:.3f}'})
    return history

def eval_epe(model, loader):
    from data.utils.keys import DataLoading as DL
    model.eval()
    epes = []
    with torch.no_grad():
        for batch in loader:
            ev = batch[DL.EV_REPR].to(DEV)
            imgs = batch[DL.IMG] if DL.IMG in batch else None
            if imgs is not None:
                imgs = [img.to(DEV) for img in imgs]
            _, bu = model(voxel_grid=ev, images=imgs, iters=12, test_mode=True)
            gt = batch[DL.FLOW].to(DEV)
            fp = bu.get_flow_from_reference(1.0)
            gt_t = gt
            if fp.shape[-2:] != gt_t.shape[-2:]: fp = F.interpolate(fp, size=gt_t.shape[-2:], mode='bilinear')
            epes.append(torch.sqrt((fp-gt_t).pow(2).sum(1)).mean().item())
    return np.mean(epes)

# ── Shared model init ─────────────────────────────────────
def fresh_model():
    return RAFTSpline(CFG_DSEC).to(DEV)

N, H, W = 1, 480, 640
c0 = coords_grid(1, 1, 1, device=DEV)  # placeholder, will be updated per batch

# ══════════════════════════════════════════════════════════
# Experiment 1: detach_mid=True vs False
# ══════════════════════════════════════════════════════════
print('='*60)
print('EXP 1: detach_mid=True vs False')
print('='*60)

def make_loss_fn(detach_mid):
    def fn(model, bpreds, ev, fp, gt):
        l1 = l1_loss_channel_masked(fp, gt)
        N, _, H, W = fp.shape
        c0_grid = coords_grid(N, H, W, device=DEV)
        cyc = cycle_consistency_loss(bpreds[-1], c0_grid, t_mid=0.5, t_end=1.0, detach_mid=detach_mid)
        return l1 + 0.1 * cyc, l1.item(), cyc.item()
    return fn

loader = get_dsec_data()
m1a = fresh_model()
h1a = train_loop(m1a, loader, STEPS, make_loss_fn(True), 'detach_mid=True')

loader2 = get_dsec_data()
m1b = fresh_model()
h1b = train_loop(m1b, loader2, STEPS, make_loss_fn(False), 'detach_mid=False')

# Eval
eloader = DataLoader(Subset(DSProvider({'path': DATA, 'load_voxel_grid': True, 'extended_voxel_grid': True,
    'normalize_voxel_grid': True}, nbins_context=5, nbins_correlation=5).get_train_dataset(),
    np.random.RandomState(99).choice(100, 30, replace=False)), batch_size=1, shuffle=False, num_workers=0)
e1a = eval_epe(m1a, eloader)
e1b = eval_epe(m1b, eloader)

print(f'\nEXP1 Results: detach_mid=True  → EPE={e1a:.4f}')
print(f'              detach_mid=False → EPE={e1b:.4f}')
print(f'              Best: {"detach_mid=False" if e1b < e1a else "detach_mid=True"}')

del m1a, m1b, loader, loader2

# ══════════════════════════════════════════════════════════
# Experiment 2: DSEC pretrained + Cycle fine-tuning
# ══════════════════════════════════════════════════════════
print('\n' + '='*60)
print('EXP 2: Pretrained DSEC model + Cycle fine-tuning')
print('='*60)

CKPT_PATH = '/mnt/d/DSEC/E_LU4_BD2.ckpt'
ct = torch.load(CKPT_PATH, map_location=DEV, weights_only=False)
m2 = RAFTSpline(CFG_DSEC).to(DEV)
# Strip net. prefix and remove old running_stats keys (old InstanceNorm format)
s = {}
for k, v in ct['state_dict'].items():
    if not k.startswith('net.'): continue
    key = k[4:]
    if 'running_mean' in key or 'running_var' in key or 'num_batches_tracked' in key:
        continue
    s[key] = v
m2.load_state_dict(s, strict=False)
e2_pre = eval_epe(m2, eloader)
print(f'Pretrained baseline EPE: {e2_pre:.4f}')

def pt_cycle_loss(model, bpreds, ev, fp, gt):
    l1 = l1_loss_channel_masked(fp, gt)
    N, _, H, W = fp.shape
    c0g = coords_grid(N, H, W, device=DEV)
    cyc = cycle_consistency_loss(bpreds[-1], c0g, t_mid=0.5, t_end=1.0, detach_mid=True)
    return l1 + 0.3 * cyc, l1.item(), cyc.item()

pt_loader = get_dsec_data()
h2 = train_loop(m2, pt_loader, 2000, pt_cycle_loss, 'Pretrained+Cycle')
e2_post = eval_epe(m2, eloader)
print(f'\nEXP2 Results: Pretrained  = {e2_pre:.4f}')
print(f'              +Cycle (2k) = {e2_post:.4f} ({(e2_post/e2_pre-1)*100:+.1f}%)')
del m2

# ══════════════════════════════════════════════════════════
# Experiment 3: Multi-point Cycle (t_mid=[0.25,0.5,0.75])
# ══════════════════════════════════════════════════════════
print('\n' + '='*60)
print('EXP 3: Single-point vs Multi-point Cycle')
print('='*60)

def multi_cycle_loss(model, bpreds, ev, fp, gt):
    l1 = l1_loss_channel_masked(fp, gt)
    N, _, H, W = fp.shape
    c0g = coords_grid(N, H, W, device=DEV)
    cyc = 0
    for t_mid in [0.25, 0.5, 0.75]:
        cyc += cycle_consistency_loss(bpreds[-1], c0g, t_mid=t_mid, t_end=1.0, detach_mid=True)
    cyc /= 3
    return l1 + 0.1 * cyc, l1.item(), cyc.item()

def single_cycle_loss(model, bpreds, ev, fp, gt):
    l1 = l1_loss_channel_masked(fp, gt)
    N, _, H, W = fp.shape
    c0g = coords_grid(N, H, W, device=DEV)
    cyc = cycle_consistency_loss(bpreds[-1], c0g, t_mid=0.5, t_end=1.0, detach_mid=True)
    return l1 + 0.1 * cyc, l1.item(), cyc.item()

m3a = fresh_model()
ldr3a = get_dsec_data()
h3a = train_loop(m3a, ldr3a, STEPS, single_cycle_loss, 'Single t_mid=0.5')
e3a = eval_epe(m3a, eloader)

m3b = fresh_model()
ldr3b = get_dsec_data()
h3b = train_loop(m3b, ldr3b, STEPS, multi_cycle_loss, 'Multi t_mid=[0.25,0.5,0.75]')
e3b = eval_epe(m3b, eloader)

print(f'\nEXP3 Results: Single point  = {e3a:.4f}')
print(f'              Multi point   = {e3b:.4f}')
print(f'              Delta: {e3b-e3a:+.4f} ({(e3b/e3a-1)*100:+.1f}%)')
del m3a, m3b

# ══════════════════════════════════════════════════════════
# Experiment 4: Cycle + Charbonnier
# ══════════════════════════════════════════════════════════
print('\n' + '='*60)
print('EXP 4: Cycle vs Cycle+Charbonnier vs Charbonnier-only')
print('='*60)

def cycle_charbonnier_loss(model, bpreds, ev, fp, gt):
    l1 = l1_loss_channel_masked(fp, gt)
    charb = charbonnier_loss(fp, gt)
    N, _, H, W = fp.shape
    c0g = coords_grid(N, H, W, device=DEV)
    cyc = cycle_consistency_loss(bpreds[-1], c0g, t_mid=0.5, t_end=1.0, detach_mid=True)
    return l1 + 0.1 * cyc + 0.1 * charb, l1.item(), cyc.item()

def charb_only_loss(model, bpreds, ev, fp, gt):
    l1 = l1_loss_channel_masked(fp, gt)
    charb = charbonnier_loss(fp, gt)
    return l1 + 0.1 * charb, l1.item(), 0.0

m4a = fresh_model(); ldr4a = get_dsec_data()
h4a = train_loop(m4a, ldr4a, STEPS, single_cycle_loss, 'Cycle-only')
e4a = eval_epe(m4a, eloader)

m4b = fresh_model(); ldr4b = get_dsec_data()
h4b = train_loop(m4b, ldr4b, STEPS, cycle_charbonnier_loss, 'Cycle+Charbonnier')
e4b = eval_epe(m4b, eloader)

m4c = fresh_model(); ldr4c = get_dsec_data()
h4c = train_loop(m4c, ldr4c, STEPS, charb_only_loss, 'Charbonnier-only')
e4c = eval_epe(m4c, eloader)

print(f'\nEXP4 Results:')
print(f'  Cycle-only        = {e4a:.4f}')
print(f'  Cycle+Charbonnier = {e4b:.4f} (vs cycle: {(e4b/e4a-1)*100:+.1f}%)')
print(f'  Charbonnier-only  = {e4c:.4f} (vs cycle: {(e4c/e4a-1)*100:+.1f}%)')

# ══════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════
print('\n' + '='*60)
print('ABLATION SUMMARY')
print('='*60)
print(f'EXP1 detach_mid:  True={e1a:.4f}  False={e1b:.4f}  → {"False better" if e1b<e1a else "True better"}')
print(f'EXP2 pretrained:  Before={e2_pre:.4f}  After={e2_post:.4f}  → {(e2_post/e2_pre-1)*100:+.1f}%')
print(f'EXP3 multi-point: Single={e3a:.4f}  Multi={e3b:.4f}  → {(e3b/e3a-1)*100:+.1f}%')
print(f'EXP4 charbonnier: Cycle={e4a:.4f}  C+Ch={e4b:.4f}  Ch-only={e4c:.4f}')
