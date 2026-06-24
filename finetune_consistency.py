"""
Cycle Consistency 真实数据微调 & 评估
验证自洽性约束在 MultiFlow 真实数据上的效果
"""
import os, sys, argparse, copy, time
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CC'] = '/home/zzy/miniforge3/envs/bflow/bin/x86_64-conda-linux-gnu-gcc'
os.environ['CXX'] = '/home/zzy/miniforge3/envs/bflow/bin/x86_64-conda-linux-gnu-g++'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

from models.raft_spline.raft import RAFTSpline
from models.raft_spline.bezier import BezierCurves
from models.raft_utils.utils import coords_grid
from utils.losses import cycle_consistency_loss, l1_loss_channel_masked
from data.multiflow2d.provider import DatasetProvider
from data.utils.keys import DataLoading

# ── Config ──────────────────────────────────────────────────
CKPT_PATH = Path("/mnt/d/bflowmultiflow/E_LU5_BD10.ckpt")
DATA_PATH = "/mnt/d/bflowmultiflow"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 1
NUM_STEPS = 500
LR = 1e-5
CONSISTENCY_WEIGHT = 0.1
SUBSET_SIZE = 100       # few-shot: only use N training samples

MODEL_CFG = {
    'num_bins': {'context': 41, 'correlation': 25},
    'bezier_degree': 10,
    'detach_bezier': False,
    'use_boundary_images': False,
    'use_events': True,
    'use_compile': False,  # disable for fine-tuning stability
    'correlation': {
        'use_cosine_sim': False,
        'ev': {
            'target_indices': [8, 16, 24, 32, 40],
            'levels': [1, 1, 1, 1, 4],
            'radius': [4, 4, 4, 4, 4],
        },
    },
    'hidden': {'dim': 128},
    'context': {'dim': 128, 'norm': 'batch'},
    'feature': {'dim': 256, 'norm': 'instance'},
    'motion': {'dim': 128},
}

# ── Load model ──────────────────────────────────────────────
def load_model(ckpt_path, device):
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model = RAFTSpline(MODEL_CFG)
    state = {k[4:] if k.startswith('net.') else k: v
             for k, v in ckpt['state_dict'].items() if k.startswith('net.')}
    model.load_state_dict(state, strict=True)
    model = model.to(device)
    return model

# ── Data ────────────────────────────────────────────────────
def get_data_loaders(data_path, subset_size, batch_size):
    """Split val set into train/eval subsets (no train.tar needed for few-shot demo)."""
    provider = DatasetProvider(
        {'path': data_path, 'load_voxel_grid': True,
         'extended_voxel_grid': True, 'normalize_voxel_grid': True,
         'flow_every_n_ms': 50, 'downsample': False,
         'photo_augm': False, 'return_img': True, 'return_ev': True},
        nbins_context=41
    )
    ds = provider.get_val_dataset()
    n_total = len(ds)
    rng = np.random.RandomState(42)
    all_idx = rng.permutation(n_total)
    n_train = min(subset_size, n_total // 2)
    train_idx = all_idx[:n_train]
    eval_idx = all_idx[n_train:n_train + min(50, n_total - n_train)]

    train_subset = Subset(ds, train_idx)
    eval_subset = Subset(ds, eval_idx)

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=True)
    eval_loader = DataLoader(eval_subset, batch_size=1, shuffle=False, num_workers=0)
    return train_loader, eval_loader

# ── Training step ───────────────────────────────────────────
def finetune_step(model, batch, optimizer, consistency_weight, device, global_step):
    """One training step with L1 + cycle consistency loss."""
    model.train()
    optimizer.zero_grad()

    ev_repr = batch[DataLoading.EV_REPR].to(device)
    gt_flow_list = batch[DataLoading.FLOW]          # list of M tensors
    gt_flow_ts = batch[DataLoading.FLOW_TIMESTAMPS]  # normalized timestamps

    images = [img.to(device) for img in batch[DataLoading.IMG]]

    # Forward
    bezier_preds = model(voxel_grid=ev_repr, images=images, iters=12, test_mode=False)

    # --- Extract eval timestamps from the first sample ---
    ts_tensor = gt_flow_ts[0] if isinstance(gt_flow_ts, list) else gt_flow_ts
    eval_timestamps = [ts_tensor[i].item() for i in range(len(ts_tensor))]

    # --- L1 loss at each GT timestamp ---
    l1_total = 0.0
    num_ts = len(eval_timestamps)
    for i, t_val in enumerate(eval_timestamps):
        flow_pred = bezier_preds[-1].get_flow_from_reference(t_val)
        gt = gt_flow_list[i].to(device)
        # Ensure same spatial dims
        if flow_pred.shape[-2:] != gt.shape[-2:]:
            flow_pred = F.interpolate(flow_pred, size=gt.shape[-2:], mode='bilinear')
        l1_total += l1_loss_channel_masked(flow_pred, gt)

    l1_total /= num_ts

    # --- Cycle consistency loss (self-supervised, no GT needed) ---
    cycle_loss = 0.0
    num_cycle_checks = min(3, num_ts - 1)
    for i in range(num_cycle_checks):
        # Pick a random mid-timestamp and the end timestamp
        mid_t = eval_timestamps[len(eval_timestamps)//2]
        end_t = eval_timestamps[-1]
        cycle_loss += cycle_consistency_loss(
            bezier_preds[-1], mid_t, end_t, detach_mid=True
        )
    cycle_loss /= max(num_cycle_checks, 1)

    total_loss = l1_total + consistency_weight * cycle_loss

    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    return {
        'l1': l1_total.item(),
        'cycle': cycle_loss.item() if isinstance(cycle_loss, torch.Tensor) else cycle_loss,
        'total': total_loss.item(),
    }

# ── Evaluation ──────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, val_loader, device, label=""):
    """Quick evaluation on a subset of validation data."""
    model.eval()
    from models.raft_utils.utils import coords_grid

    epe_vals = []
    dt = 1.0/40.0  # nbins_context=41

    for batch in val_loader:
        ev_repr = batch[DataLoading.EV_REPR].to(device)
        gt_flow_list = batch[DataLoading.FLOW]
        gt_flow_ts = batch[DataLoading.FLOW_TIMESTAMPS]
        images = [img.to(device) for img in batch[DataLoading.IMG]]

        bezier_low, bezier_up = model(voxel_grid=ev_repr, images=images, iters=12, test_mode=True)

        ts_tensor = gt_flow_ts[0] if isinstance(gt_flow_ts, list) else gt_flow_ts
        eval_ts = [ts_tensor[i].item() for i in range(len(ts_tensor))]

        for i, t_val in enumerate(eval_ts):
            flow_pred = bezier_up.get_flow_from_reference(t_val)
            gt = gt_flow_list[i].to(device)
            if flow_pred.shape[-2:] != gt.shape[-2:]:
                flow_pred = F.interpolate(flow_pred, size=gt.shape[-2:], mode='bilinear')
            epe = torch.sqrt((flow_pred - gt).pow(2).sum(1)).mean().item()
            epe_vals.append(epe)

    avg_epe = np.mean(epe_vals)
    print(f"  [{label}] Avg EPE: {avg_epe:.4f} (over {len(epe_vals)} timestamps)")
    return avg_epe

# ── Main ────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=NUM_STEPS)
    parser.add_argument('--lr', type=float, default=LR)
    parser.add_argument('--weight', type=float, default=CONSISTENCY_WEIGHT)
    parser.add_argument('--subset', type=int, default=SUBSET_SIZE)
    parser.add_argument('--eval-interval', type=int, default=100)
    args = parser.parse_args()

    print("=" * 60)
    print("Cycle Consistency Fine-tuning on MultiFlow Real Data")
    print("=" * 60)
    print(f"  Steps: {args.steps}, LR: {args.lr}, λ: {args.weight}")
    print(f"  Training subset: {args.subset} samples")
    print(f"  Checkpoint: {CKPT_PATH}")

    # Load model
    print("\n[1] Loading pretrained model...")
    model = load_model(CKPT_PATH, DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"    Loaded: {total_params:,} parameters")

    # Data
    print("\n[2] Loading data (using val split for few-shot training)...")
    train_loader, val_loader = get_data_loaders(DATA_PATH, args.subset, BATCH_SIZE)
    print(f"    Train batches: {len(train_loader)}, Eval batches: {len(val_loader)}")

    # Baseline evaluation
    print("\n[3] Baseline evaluation (before fine-tuning)...")
    baseline_epe = evaluate(model, val_loader, DEVICE, "baseline")

    # Fine-tuning
    print(f"\n[4] Fine-tuning ({args.steps} steps)...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_history = []

    progress = tqdm(range(args.steps), desc="Fine-tuning")
    for step in progress:
        try:
            batch = next(iter(train_loader))
        except StopIteration:
            train_loader = get_train_loader(DATA_PATH, args.subset, BATCH_SIZE)
            batch = next(iter(train_loader))

        losses = finetune_step(model, batch, optimizer, args.weight, DEVICE, step)
        loss_history.append(losses)

        if (step + 1) % args.eval_interval == 0:
            epe = evaluate(model, val_loader, DEVICE, f"step {step+1}")

        if (step + 1) % 50 == 0:
            recent = loss_history[-50:]
            avg_l1 = np.mean([l['l1'] for l in recent])
            avg_cyc = np.mean([l['cycle'] for l in recent])
            progress.set_postfix({'L1': f'{avg_l1:.3f}', 'Cycle': f'{avg_cyc:.4f}'})

    # Final evaluation
    print("\n[5] Final evaluation...")
    final_epe = evaluate(model, val_loader, DEVICE, "final")

    # Summary
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    delta = baseline_epe - final_epe
    print(f"  Baseline EPE:  {baseline_epe:.4f}")
    print(f"  Final EPE:     {final_epe:.4f}")
    print(f"  Improvement:   {delta:+.4f} ({delta/baseline_epe*100:+.1f}%)")

    # Save
    save_path = Path("checkpoints") / f"finetuned_cycle_w{args.weight}_s{args.steps}.pt"
    save_path.parent.mkdir(exist_ok=True)
    torch.save({'model_state_dict': model.state_dict(),
                'config': MODEL_CFG,
                'baseline_epe': baseline_epe,
                'final_epe': final_epe,
                'loss_history': loss_history}, str(save_path))
    print(f"\n  Model saved to: {save_path}")

if __name__ == '__main__':
    main()
