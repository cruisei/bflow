"""
全时刻 GT 评估脚本 / GT Evaluation at ALL Timestamps
═══════════════════════════════════════════════════════════

用合成数据（已知所有时刻的精确 GT）评估 cycle consistency 是否
改善或损害中间时刻的光流精度。测量 t=0.25, 0.5, 0.75, 1.0 全部时刻的 EPE。

用法 / Usage:
    python eval_temporal_gt.py
"""

import os, sys
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import copy
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from collections import defaultdict

from models.raft_spline.raft import RAFTSpline
from models.raft_utils.utils import coords_grid
from utils.losses import cycle_consistency_loss
from synthetic_flow_generator import generate_events_from_motion

# ═══════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════

CKPT_PATH = Path("checkpoints/E_LU5_BD10.ckpt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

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

FINETUNE_STEPS = 500
LEARNING_RATE = 1e-5
H, W = 256, 320
NBINS_TOTAL = MODEL_CFG['num_bins']['context'] + MODEL_CFG['num_bins']['correlation'] - 1
EVAL_TIMESTAMPS = [0.0, 0.25, 0.5, 0.75, 1.0]


# ═══════════════════════════════════════════════════════════════════
# Model helpers
# ═══════════════════════════════════════════════════════════════════

def load_pretrained_model(ckpt_path, config, device):
    ckpt = torch.load(str(ckpt_path), map_location=device)
    if 'state_dict' in ckpt:
        state = {k[4:]: v for k, v in ckpt['state_dict'].items()
                 if k.startswith('net.')}
    else:
        state = ckpt
    model = RAFTSpline(config)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def freeze_encoder(model):
    for name, param in model.named_parameters():
        if 'fnet_ev' in name or 'fnet_img' in name or 'cnet' in name:
            param.requires_grad = False
        else:
            param.requires_grad = True
    return model


# ═══════════════════════════════════════════════════════════════════
# Evaluation with GT at all timestamps
# ═══════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate_with_gt(model, voxel, gt_flows, device):
    """
    Evaluate model against ground truth at multiple timestamps.

    Returns dict with EPE at each eval timestamp.
    """
    voxel = voxel.to(device)
    _, bezier_up = model(voxel_grid=voxel, iters=12, test_mode=True)
    coords0 = coords_grid(1, H, W, device=device)

    metrics = {}
    for t in EVAL_TIMESTAMPS:
        if t == 0.0:
            continue  # skip t=0, always zero
        pred_flow = bezier_up.get_flow_from_reference(t)
        gt_flow = gt_flows[t].to(device)

        # EPE (End-Point Error)
        epe = torch.sqrt(((pred_flow - gt_flow) ** 2).sum(dim=1)).mean().item()
        metrics[f'EPE_t{t:.2f}'] = epe

        # Flow magnitude ratio (pred/gt) — detects over/under estimation
        pred_mag = pred_flow.norm(dim=1).mean().item()
        gt_mag = gt_flow.norm(dim=1).mean().item()
        metrics[f'MagRatio_t{t:.2f}'] = pred_mag / gt_mag if gt_mag > 1e-6 else 1.0

    # Weighted average EPE (weighted by GT flow magnitude to emphasize moving regions)
    weighted_epe = 0
    total_weight = 0
    for t in EVAL_TIMESTAMPS:
        if t == 0.0:
            continue
        gt_mag = gt_flows[t].norm(dim=1).mean().item()
        weight = gt_mag
        weighted_epe += weight * metrics[f'EPE_t{t:.2f}']
        total_weight += weight
    metrics['EPE_weighted'] = weighted_epe / total_weight if total_weight > 0 else 0

    # Cycle consistency (for reference)
    cyc_errs = []
    for t_mid, t_end in [(0.25, 0.5), (0.5, 0.75), (0.5, 1.0)]:
        err = cycle_consistency_loss(bezier_up, coords0, t_mid=t_mid, t_end=t_end)
        cyc_errs.append(err.item())
    metrics['CycleError_mean'] = np.mean(cyc_errs)

    return metrics, bezier_up


# ═══════════════════════════════════════════════════════════════════
# Fine-tuning loop
# ═══════════════════════════════════════════════════════════════════

def finetune(model, voxel, gt_flows, device, use_consistency=False,
             steps=500, lr=1e-5, consistency_weight=0.1):
    """
    Fine-tune on synthetic data with known GT at t=1.0.

    Args:
        use_consistency: if True, add cycle consistency loss
    """
    model = model.train()
    voxel = voxel.to(device)

    # GT flow at t=1.0 for L1 supervision
    gt_flow_t1 = gt_flows[1.0].to(device)
    coords0 = coords_grid(1, H, W, device=device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr)

    history = defaultdict(list)

    for step in range(steps):
        optimizer.zero_grad()

        _, bezier_up = model(voxel_grid=voxel, iters=12, test_mode=True)

        # L1 at t=1.0 (supervised)
        flow_t1 = bezier_up.get_flow_from_reference(1.0)
        l1_loss = F.l1_loss(flow_t1, gt_flow_t1)

        # Cycle consistency
        if use_consistency:
            cyc_1 = cycle_consistency_loss(bezier_up, coords0, 0.25, 0.5)
            cyc_2 = cycle_consistency_loss(bezier_up, coords0, 0.5, 0.75)
            cyc_3 = cycle_consistency_loss(bezier_up, coords0, 0.5, 1.0)
            cyc_loss = (cyc_1 + cyc_2 + cyc_3) / 3.0
            total_loss = l1_loss + consistency_weight * cyc_loss
        else:
            cyc_loss = torch.tensor(0.0)
            total_loss = l1_loss

        total_loss.backward()
        optimizer.step()

        history['l1'].append(l1_loss.item())
        history['cyc'].append(cyc_loss.item() if use_consistency else 0.0)
        history['total'].append(total_loss.item())

    return model.eval(), dict(history)


# ═══════════════════════════════════════════════════════════════════
# Main experiment
# ═══════════════════════════════════════════════════════════════════

def run_experiment(lambda_val, motion_types, base_model, device):
    """Run fine-tuning for a specific λ across multiple motion types."""
    results_per_motion = {}

    for mt in motion_types:
        # Generate fresh data for this motion type
        voxel, gt_flows = generate_events_from_motion(
            H, W, NBINS_TOTAL, motion_type=mt, noise_std=0.02)

        # Clone model
        model = copy.deepcopy(base_model)
        model = freeze_encoder(model)

        # Evaluate BEFORE fine-tuning
        metrics_before, _ = evaluate_with_gt(model, voxel, gt_flows, device)

        # Fine-tune
        use_cyc = (lambda_val > 0)
        label = f"λ={lambda_val}" if use_cyc else "Baseline"
        print(f"    [{label}] Fine-tuning on '{mt}'...", end=" ", flush=True)

        model, history = finetune(
            model, voxel, gt_flows, device,
            use_consistency=use_cyc,
            steps=FINETUNE_STEPS,
            lr=LEARNING_RATE,
            consistency_weight=lambda_val,
        )

        # Evaluate AFTER fine-tuning
        metrics_after, _ = evaluate_with_gt(model, voxel, gt_flows, device)

        # Compute deltas
        deltas = {}
        for k in metrics_after:
            if k in metrics_before:
                deltas[k] = metrics_after[k] - metrics_before[k]

        print(f"EPE_weighted: {metrics_before['EPE_weighted']:.3f} → {metrics_after['EPE_weighted']:.3f} "
              f"({deltas['EPE_weighted']:+.3f})")

        results_per_motion[mt] = {
            'before': metrics_before,
            'after': metrics_after,
            'delta': deltas,
            'history': history,
        }

    return results_per_motion


def main():
    print("=" * 72)
    print("Temporal Consistency Evaluation — GT at ALL timestamps")
    print("=" * 72)
    print(f"Device: {DEVICE}")
    print(f"Resolution: {H}×{W}, Bins: {NBINS_TOTAL}")
    print(f"Fine-tune steps: {FINETUNE_STEPS}, LR: {LEARNING_RATE}")
    print()

    # ─── Load model ──────────────────────────────────────────────────
    print("[1] Loading pretrained model...")
    assert CKPT_PATH.exists(), f"Checkpoint not found: {CKPT_PATH}"
    base_model = load_pretrained_model(CKPT_PATH, MODEL_CFG, DEVICE)
    print(f"    ✓ {sum(p.numel() for p in base_model.parameters()):,} params")

    # ─── Run experiments ─────────────────────────────────────────────
    motion_types = ['translate', 'accelerate', 'sinusoidal']
    lambdas = [0.0, 0.05, 0.1]  # 0 = baseline, >0 = temporal

    all_results = {}
    for lam in lambdas:
        label = f"Baseline (λ=0)" if lam == 0 else f"Temporal (λ={lam})"
        print(f"\n[2] {label}")
        print("    " + "-" * 60)
        all_results[lam] = run_experiment(lam, motion_types, base_model, DEVICE)

    # ─── Aggregate results ──────────────────────────────────────────
    print("\n" + "=" * 72)
    print("AGGREGATE RESULTS")
    print("=" * 72)

    # Header
    header = f"\n{'Motion':<14} {'Metric':<16}"
    for lam in lambdas:
        label = f"λ={lam}" if lam > 0 else "Baseline"
        header += f" {label:>11}"
    print(header)
    print("-" * len(header))

    # Key metrics to show
    key_metrics = ['EPE_t0.25', 'EPE_t0.50', 'EPE_t0.75', 'EPE_t1.00',
                   'EPE_weighted', 'CycleError_mean']

    for mt in motion_types:
        for i, metric in enumerate(key_metrics):
            if i == 0:
                row = f"{mt:<14} "
            else:
                row = f"{'':<14} "
            row += f"{metric:<16}"
            for lam in lambdas:
                # Show delta EPE (negative = improvement)
                delta = all_results[lam][mt]['delta'].get(metric, 0)
                sign = "↓" if delta < 0 else "↑" if delta > 0 else "·"
                row += f" {delta:+.3f} {sign} "
            print(row)
        print()  # blank between motion types

    # ─── Summary table ───────────────────────────────────────────────
    print("─" * 72)
    print("SUMMARY: Average ΔEPE across all motion types (negative = better)")
    print("─" * 72)
    summary_header = f"{'Metric':<16}"
    for lam in lambdas:
        label = f"λ={lam}" if lam > 0 else "Baseline"
        summary_header += f" {label:>11}"
    print(summary_header)
    print("-" * len(summary_header))

    for metric in key_metrics:
        row = f"{metric:<16}"
        for lam in lambdas:
            avg_delta = np.mean([
                all_results[lam][mt]['delta'].get(metric, 0)
                for mt in motion_types
            ])
            sign = "↓" if avg_delta < 0 else "↑" if avg_delta > 0 else "·"
            row += f" {avg_delta:+.3f} {sign} "
        print(row)

    # ─── Interpretation ──────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("INTERPRETATION")
    print("=" * 72)

    # Compare λ=0.1 vs Baseline on weighted EPE
    baseline_avg = np.mean([
        all_results[0.0][mt]['delta']['EPE_weighted'] for mt in motion_types
    ])
    temporal_avg = np.mean([
        all_results[0.1][mt]['delta']['EPE_weighted'] for mt in motion_types
    ])

    print(f"""
  Average ΔEPE_weighted across all motions:
    Baseline (λ=0):   {baseline_avg:+.4f}
    Temporal (λ=0.1): {temporal_avg:+.4f}

  Negative Δ = accuracy improved. Positive Δ = accuracy degraded.
""")

    if temporal_avg < baseline_avg:
        print("  ✓ Temporal consistency IMPROVED accuracy at intermediate timestamps")
        print("    The self-supervised constraint helps, not hurts.")
    elif abs(temporal_avg - baseline_avg) < 0.005:
        print("  ≈ Temporal consistency had negligible effect on accuracy")
        print("    It provides regularization without cost.")
    else:
        print("  ✗ Temporal consistency DEGRADED accuracy at intermediate timestamps")
        print("    The 'straightening' effect hurts nonlinear motion prediction.")

    print(f"\n  Key detail — look at EPE_t0.50 and EPE_t0.75 specifically:")
    for mt in motion_types:
        epe50_base = all_results[0.0][mt]['delta']['EPE_t0.50']
        epe50_temp = all_results[0.1][mt]['delta']['EPE_t0.50']
        winner = "Temporal" if epe50_temp < epe50_base else "Baseline"
        print(f"    {mt:<14} t=0.5 EPE: Baseline {epe50_base:+.3f}  "
              f"Temporal {epe50_temp:+.3f}  → {winner} wins")

    print("\nDone.")


if __name__ == '__main__':
    main()
