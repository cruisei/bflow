"""
Cycle Consistency 微调脚本 / Few-shot Fine-tuning with Temporal Consistency
═══════════════════════════════════════════════════════════════════════════

验证自监督运动自洽约束能否在 few-shot 微调中防止贝塞尔曲线退化。
无需下载数据集 — 使用 synthetic_flow_generator.py 的合成数据。

用法 / Usage:
    python finetune_temporal.py              # 同时运行 baseline 和 temporal
    python finetune_temporal.py --mode baseline   # 仅 L1 基线
    python finetune_temporal.py --mode temporal   # L1 + cycle consistency
    python finetune_temporal.py --mode both       # 两者对比
    python finetune_temporal.py --steps 500 --lr 1e-5 --weight 0.1  # 自定义参数
"""

import os, sys
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import copy
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from collections import defaultdict

from models.raft_spline.raft import RAFTSpline
from models.raft_spline.bezier import BezierCurves
from models.raft_utils.utils import coords_grid
from utils.losses import cycle_consistency_loss

# ═══════════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════════

CKPT_PATH = Path("checkpoints/E_LU5_BD10.ckpt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# MultiFlow events-only config matching E_LU5_BD10 checkpoint
MODEL_CFG = {
    'name': 'raft-spline',
    'num_bins': {'context': 41, 'correlation': 25},
    'num_iter': {'train': 12, 'test': 12},
    'bezier_degree': 10,
    'use_boundary_images': False,
    'use_events': True,
    'hidden': {'dim': 128},
    'context': {'dim': 128, 'norm': 'batch'},
    'feature': {'dim': 256, 'norm': 'instance'},
    'motion': {'dim': 128},
    'correlation': {
        'use_cosine_sim': False,
        'ev': {
            'target_indices': [8, 16, 24, 32, 40],
            'levels': [1, 1, 1, 1, 4],
            'radius': [4, 4, 4, 4, 4],
        },
        'img': {'levels': None, 'radius': None},
    },
    'detach_bezier': False,
    'use_gma': False,
}

# Fine-tuning params
FINETUNE_STEPS = 500
LEARNING_RATE = 1e-5
CONSISTENCY_WEIGHT = 0.1      # λ for cycle consistency
H, W = 256, 320
NBINS_TOTAL = MODEL_CFG['num_bins']['context'] + MODEL_CFG['num_bins']['correlation'] - 1  # 65


# ═══════════════════════════════════════════════════════════════════════
# Synthetic Data Generation (from reproduce.py)
# ═══════════════════════════════════════════════════════════════════════

def generate_synthetic_events(num_bins_total, H, W, motion_type='linear'):
    """
    Generate synthetic event voxel grids simulating different motion patterns.

    Returns event representation of shape (1, num_bins_total, H, W).
    Motion types: 'linear', 'accelerating', 'decelerating'
    """
    nbins = num_bins_total
    voxel = torch.zeros(1, nbins, H, W)

    for b in range(nbins):
        t_norm = b / max(nbins - 1, 1)

        if motion_type == 'linear':
            cx = int(W * 0.3 + t_norm * W * 0.4)
            cy = int(H * 0.5)
        elif motion_type == 'accelerating':
            cx = int(W * 0.3 + (t_norm ** 2) * W * 0.4)
            cy = int(H * 0.5 + t_norm * H * 0.3)
        elif motion_type == 'decelerating':
            cx = int(W * 0.3 + (2 * t_norm - t_norm ** 2) * W * 0.4)
            cy = int(H * 0.5)
        else:
            raise ValueError(f"Unknown motion type: {motion_type}")

        cx = min(max(cx, 5), W - 5)
        cy = min(max(cy, 5), H - 5)

        # Create a small edge pattern (bright leading edge + dark trailing edge)
        voxel[0, b, cy - 2:cy + 2, cx - 2:cx + 2] = 1.0
        voxel[0, b, cy - 2:cy - 1, cx + 2:cx + 4] = -0.5

    return voxel


def generate_batch(num_bins_total, H, W, motion_types=None):
    """Generate a batch of synthetic event data with mixed motion types."""
    if motion_types is None:
        motion_types = ['linear', 'accelerating', 'decelerating']

    mt = motion_types[np.random.randint(0, len(motion_types))]
    voxel = generate_synthetic_events(num_bins_total, H, W, motion_type=mt)
    return voxel, mt


# ═══════════════════════════════════════════════════════════════════════
# Model Loading
# ═══════════════════════════════════════════════════════════════════════

def load_pretrained_model(ckpt_path, config, device):
    """Load pretrained RAFTSpline from Lightning checkpoint."""
    ckpt = torch.load(str(ckpt_path), map_location=device)
    if 'state_dict' in ckpt:
        state = {k[4:]: v for k, v in ckpt['state_dict'].items()
                 if k.startswith('net.')}
    else:
        state = ckpt
    model = RAFTSpline(config)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    return model


def freeze_encoder(model):
    """Freeze encoder weights, leaving only update_block trainable."""
    for name, param in model.named_parameters():
        if 'fnet_ev' in name or 'fnet_img' in name or 'cnet' in name:
            param.requires_grad = False
        else:
            param.requires_grad = True

    # Count trainable params
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"    Trainable: {trainable:,} / {total:,} params "
          f"({100 * trainable / total:.1f}%)")
    return model


# ═══════════════════════════════════════════════════════════════════════
# Evaluation Helpers
# ═══════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate_model(model, voxel, device, label=""):
    """Run inference and return metrics for a single sample."""
    voxel = voxel.to(device)
    bezier, bezier_up = model(voxel_grid=voxel, iters=12, test_mode=True)

    coords0 = coords_grid(1, H, W, device=device)

    # Flow at various timestamps
    flows = {}
    for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
        flows[t] = bezier_up.get_flow_from_reference(t)

    # Cycle consistency errors at different (t_mid, t_end) pairs
    cycle_errors = {}
    for t_mid, t_end in [(0.25, 0.5), (0.5, 0.75), (0.5, 1.0), (0.25, 1.0)]:
        err = cycle_consistency_loss(bezier_up, coords0, t_mid=t_mid, t_end=t_end)
        cycle_errors[f"({t_mid},{t_end})"] = err.item()

    # Flow magnitudes at each timestamp
    flow_mags = {t: flows[t].norm(dim=1).mean().item() for t in flows}

    # Check Bezier property: flow at t=0 should be ~0
    flow_t0 = flows[0.0].abs().mean().item()

    return {
        'flow_mags': flow_mags,
        'cycle_errors': cycle_errors,
        'flow_t0': flow_t0,
        'bezier_up': bezier_up,
    }


def print_metrics(metrics, prefix=""):
    """Pretty-print evaluation metrics."""
    fm = metrics['flow_mags']
    ce = metrics['cycle_errors']
    print(f"{prefix}  Flow magnitudes: "
          f"t=0:{fm[0.0]:.4f} t=0.25:{fm[0.25]:.3f} t=0.5:{fm[0.5]:.3f} "
          f"t=0.75:{fm[0.75]:.3f} t=1.0:{fm[1.0]:.3f}")
    print(f"{prefix}  Cycle errors:    0.25→0.5:{ce['(0.25,0.5)']:.4f} "
          f"0.5→0.75:{ce['(0.5,0.75)']:.4f} "
          f"0.5→1.0:{ce['(0.5,1.0)']:.4f} "
          f"0.25→1.0:{ce['(0.25,1.0)']:.4f}")
    print(f"{prefix}  Flow at t=0:     {metrics['flow_t0']:.6f} (should be ~0)")


# ═══════════════════════════════════════════════════════════════════════
# Fine-Tuning Loop
# ═══════════════════════════════════════════════════════════════════════

def finetune(model, voxel, device, use_consistency=False, steps=500,
             lr=1e-5, consistency_weight=0.1):
    """
    Fine-tune model on a single synthetic sample.

    Args:
        model: pretrained RAFTSpline
        voxel: (1, nbins_total, H, W) synthetic event data
        device: torch device
        use_consistency: if True, add cycle consistency loss
        steps: number of fine-tuning steps
        lr: learning rate
        consistency_weight: λ for cycle consistency loss

    Returns:
        history: dict of loss curves
        final_model: fine-tuned model
    """
    model = model.train()
    voxel = voxel.to(device)

    # Anchor: pretrained model's flow at t=1 (before fine-tuning)
    with torch.no_grad():
        _, bezier_up_ref = model(voxel_grid=voxel.clone(), iters=12, test_mode=True)
        anchor_flow = bezier_up_ref.get_flow_from_reference(1.0).detach().clone()

    coords0 = coords_grid(1, H, W, device=device)

    # Only optimize unfrozen params
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr)

    history = defaultdict(list)

    for step in range(steps):
        optimizer.zero_grad()

        # Forward pass
        bezier, bezier_up = model(voxel_grid=voxel, iters=12, test_mode=True)

        # L1 supervision at t=1 (anchor to pretrained prediction)
        flow_t1 = bezier_up.get_flow_from_reference(1.0)
        l1_loss = F.l1_loss(flow_t1, anchor_flow)

        # Cycle consistency loss
        if use_consistency:
            cyc_loss_1 = cycle_consistency_loss(bezier_up, coords0, t_mid=0.25, t_end=0.5)
            cyc_loss_2 = cycle_consistency_loss(bezier_up, coords0, t_mid=0.5, t_end=0.75)
            cyc_loss_3 = cycle_consistency_loss(bezier_up, coords0, t_mid=0.5, t_end=1.0)
            cyc_loss = (cyc_loss_1 + cyc_loss_2 + cyc_loss_3) / 3.0
            total_loss = l1_loss + consistency_weight * cyc_loss
        else:
            cyc_loss = torch.tensor(0.0)
            total_loss = l1_loss

        total_loss.backward()
        optimizer.step()

        # Record
        history['l1_loss'].append(l1_loss.item())
        history['cyc_loss'].append(cyc_loss.item() if use_consistency else 0.0)
        history['total_loss'].append(total_loss.item())

        if (step + 1) % 100 == 0:
            mode = "Temporal" if use_consistency else "Baseline"
            print(f"  [{mode}] Step {step+1:4d}/{steps} | "
                  f"L1={l1_loss.item():.6f} | "
                  f"Cyc={cyc_loss.item():.6f} | "
                  f"Total={total_loss.item():.6f}")

    model = model.eval()
    return dict(history), model


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Few-shot fine-tuning with Temporal Consistency")
    parser.add_argument('--mode', type=str, default='both',
                        choices=['baseline', 'temporal', 'both'],
                        help="Which experiment to run")
    parser.add_argument('--steps', type=int, default=FINETUNE_STEPS,
                        help="Number of fine-tuning steps")
    parser.add_argument('--lr', type=float, default=LEARNING_RATE,
                        help="Learning rate")
    parser.add_argument('--weight', type=float, default=CONSISTENCY_WEIGHT,
                        help="Cycle consistency weight (λ)")
    args = parser.parse_args()

    print("=" * 70)
    print("Few-Shot Fine-Tuning with Temporal Consistency")
    print("=" * 70)
    print(f"  Device:      {DEVICE}")
    print(f"  Checkpoint:  {CKPT_PATH}")
    print(f"  Steps:       {args.steps}")
    print(f"  LR:          {args.lr}")
    print(f"  λ (consist): {args.weight}")
    print(f"  Input size:  (1, {NBINS_TOTAL}, {H}, {W})")
    print()

    # ─── 1. Load model ─────────────────────────────────────────────────
    print("[1] Loading pretrained model...")
    assert CKPT_PATH.exists(), f"Checkpoint not found: {CKPT_PATH}"
    base_model = load_pretrained_model(CKPT_PATH, MODEL_CFG, DEVICE)
    total_params = sum(p.numel() for p in base_model.parameters())
    print(f"    ✓ Loaded: {total_params:,} params")

    # ─── 2. Generate synthetic data ────────────────────────────────────
    print("\n[2] Generating synthetic event data...")
    np.random.seed(42)
    torch.manual_seed(42)

    # Use a fixed motion type for reproducibility
    voxel, motion_type = generate_batch(NBINS_TOTAL, H, W,
                                        motion_types=['accelerating'])
    print(f"    Motion type: {motion_type}")
    print(f"    Voxel shape: {voxel.shape}")

    # ─── 3. Evaluate BEFORE fine-tuning ───────────────────────────────
    print("\n[3] Evaluating pretrained model (before fine-tuning)...")
    base_model.eval()
    metrics_before = evaluate_model(base_model, voxel, DEVICE)
    print_metrics(metrics_before)
    baseline_cycle_error = np.mean(list(metrics_before['cycle_errors'].values()))
    print(f"    Mean cycle error: {baseline_cycle_error:.4f}")

    # ─── 4. Run experiments ────────────────────────────────────────────
    results = {}

    # Helper: clone model and freeze encoder
    def prepare_model():
        m = copy.deepcopy(base_model)
        m = freeze_encoder(m)
        return m

    if args.mode in ('baseline', 'both'):
        print("\n[4a] Baseline: L1 only (no temporal consistency)")
        print("    " + "-" * 50)
        model_baseline = prepare_model()
        hist_baseline, model_baseline = finetune(
            model_baseline, voxel, DEVICE,
            use_consistency=False,
            steps=args.steps,
            lr=args.lr,
        )
        metrics_baseline = evaluate_model(model_baseline, voxel, DEVICE,
                                          label="Baseline after FT")
        print("\n    After fine-tuning (Baseline):")
        print_metrics(metrics_baseline)
        results['baseline'] = {
            'history': hist_baseline,
            'metrics': metrics_baseline,
        }

    if args.mode in ('temporal', 'both'):
        print("\n[4b] Temporal Consistency: L1 + λ·cycle_consistency")
        print("    " + "-" * 50)
        model_temporal = prepare_model()
        hist_temporal, model_temporal = finetune(
            model_temporal, voxel, DEVICE,
            use_consistency=True,
            steps=args.steps,
            lr=args.lr,
            consistency_weight=args.weight,
        )
        metrics_temporal = evaluate_model(model_temporal, voxel, DEVICE,
                                          label="Temporal after FT")
        print("\n    After fine-tuning (Temporal Consistency):")
        print_metrics(metrics_temporal)
        results['temporal'] = {
            'history': hist_temporal,
            'metrics': metrics_temporal,
        }

    # ─── 5. Summary ────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print(f"\n  Motion type: {motion_type}")
    print(f"\n  {'Metric':<30} {'Before FT':>12}", end="")
    if 'baseline' in results:
        print(f" {'Baseline':>12}", end="")
    if 'temporal' in results:
        print(f" {'Temporal':>12}", end="")
    print()

    print(f"  {'-'*30} {'-'*12}", end="")
    if 'baseline' in results:
        print(f" {'-'*12}", end="")
    if 'temporal' in results:
        print(f" {'-'*12}", end="")
    print()

    # Flow magnitude at t=0.5 (key indicator: should not collapse)
    print(f"  {'Flow mag at t=0.5':<30} {metrics_before['flow_mags'][0.5]:>12.4f}", end="")
    if 'baseline' in results:
        print(f" {results['baseline']['metrics']['flow_mags'][0.5]:>12.4f}", end="")
    if 'temporal' in results:
        print(f" {results['temporal']['metrics']['flow_mags'][0.5]:>12.4f}", end="")
    print()

    # Flow magnitude at t=1.0
    print(f"  {'Flow mag at t=1.0':<30} {metrics_before['flow_mags'][1.0]:>12.4f}", end="")
    if 'baseline' in results:
        print(f" {results['baseline']['metrics']['flow_mags'][1.0]:>12.4f}", end="")
    if 'temporal' in results:
        print(f" {results['temporal']['metrics']['flow_mags'][1.0]:>12.4f}", end="")
    print()

    # Mean cycle error
    print(f"  {'Mean cycle error':<30} {baseline_cycle_error:>12.4f}", end="")
    if 'baseline' in results:
        be = np.mean(list(results['baseline']['metrics']['cycle_errors'].values()))
        print(f" {be:>12.4f}", end="")
    if 'temporal' in results:
        te = np.mean(list(results['temporal']['metrics']['cycle_errors'].values()))
        print(f" {te:>12.4f}", end="")
    print()

    # Flow at t=0 (should be 0)
    print(f"  {'Flow t=0 (should be 0)':<30} {metrics_before['flow_t0']:>12.6f}", end="")
    if 'baseline' in results:
        print(f" {results['baseline']['metrics']['flow_t0']:>12.6f}", end="")
    if 'temporal' in results:
        print(f" {results['temporal']['metrics']['flow_t0']:>12.6f}", end="")
    print()

    # Final L1 loss
    print(f"  {'Final L1 loss':<30} {'N/A':>12}", end="")
    if 'baseline' in results:
        print(f" {results['baseline']['history']['l1_loss'][-1]:>12.6f}", end="")
    if 'temporal' in results:
        print(f" {results['temporal']['history']['l1_loss'][-1]:>12.6f}", end="")
    print()

    # Interpretation
    print("\n  --- Interpretation ---")
    if 'baseline' in results and 'temporal' in results:
        be_after = np.mean(list(results['baseline']['metrics']['cycle_errors'].values()))
        te_after = np.mean(list(results['temporal']['metrics']['cycle_errors'].values()))

        print(f"  Cycle error change (Baseline):  {baseline_cycle_error:.4f} → {be_after:.4f} "
              f"({'+' if be_after > baseline_cycle_error else ''}{be_after - baseline_cycle_error:.4f})")
        print(f"  Cycle error change (Temporal):  {baseline_cycle_error:.4f} → {te_after:.4f} "
              f"({'+' if te_after > baseline_cycle_error else ''}{te_after - baseline_cycle_error:.4f})")

        if te_after < be_after:
            print("  ✓ Temporal consistency reduced cycle error more than baseline")
        elif te_after < baseline_cycle_error:
            print("  ~ Both methods reduced cycle error")

        fm_base = results['baseline']['metrics']['flow_mags'][0.5]
        fm_temp = results['temporal']['metrics']['flow_mags'][0.5]
        fm_ref = metrics_before['flow_mags'][0.5]
        print(f"  Flow at t=0.5 preserved: Baseline={fm_base:.3f} Temporal={fm_temp:.3f} "
              f"(ref={fm_ref:.3f})")

    print("\n" + "=" * 70)
    print("Done.")
    return True


if __name__ == '__main__':
    ok = main()
    sys.exit(0 if ok else 1)
