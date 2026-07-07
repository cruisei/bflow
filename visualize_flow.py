"""光流可视化与错误分析工具 / Flow Visualization & Error Analysis Tool.

用法:
    python visualize_flow.py                          # 随机 DSEC 样本，预训练模型
    python visualize_flow.py --index 42               # 指定样本索引
    python visualize_flow.py --style paper            # 论文风格：颜色 + 运动轨迹箭头
    python visualize_flow.py --ckpt logs/.../epoch=061.ckpt  # 用自己的 checkpoint
    python visualize_flow.py --num_samples 5          # 批量生成多个样本

输出: flow_vis/ 目录下的 PNG 图像，包含:
  1. 事件表示 (Event Voxel)
  2. 预测光流 (Predicted Flow, 彩色编码)
  3. GT 光流 (Ground Truth Flow, 彩色编码)
  4. EPE 误差热力图 (Error Map)
  5. 每像素误差分布直方图
  6. 汇总统计 (Summary Stats)
"""

import os, sys
os.environ['CC'] = '/home/zzy/miniforge3/envs/bflow/bin/x86_64-conda-linux-gnu-gcc'
os.environ['CXX'] = '/home/zzy/miniforge3/envs/bflow/bin/x86_64-conda-linux-gnu-g++'
os.environ['WANDB_MODE'] = 'offline'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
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


# ═══════════════════════════════════════════════════════════════════════════
# Flow Color Coding (Middlebury / FlyingChairs standard)
# ═══════════════════════════════════════════════════════════════════════════

def make_colorwheel():
    """Generate color wheel for optical flow visualization."""
    RY, YG, GC, CB, BM, MR = 15, 6, 4, 11, 13, 6
    ncols = RY + YG + GC + CB + BM + MR
    colorwheel = np.zeros((ncols, 3))
    col = 0
    # RY
    colorwheel[0:RY, 0] = 255
    colorwheel[0:RY, 1] = np.floor(255 * np.arange(RY) / RY)
    col += RY
    # YG
    colorwheel[col:col+YG, 0] = 255 - np.floor(255 * np.arange(YG) / YG)
    colorwheel[col:col+YG, 1] = 255
    col += YG
    # GC
    colorwheel[col:col+GC, 1] = 255
    colorwheel[col:col+GC, 2] = np.floor(255 * np.arange(GC) / GC)
    col += GC
    # CB
    colorwheel[col:col+CB, 1] = 255 - np.floor(255 * np.arange(CB) / CB)
    colorwheel[col:col+CB, 2] = 255
    col += CB
    # BM
    colorwheel[col:col+BM, 2] = 255
    colorwheel[col:col+BM, 0] = np.floor(255 * np.arange(BM) / BM)
    col += BM
    # MR
    colorwheel[col:col+MR, 2] = 255 - np.floor(255 * np.arange(MR) / MR)
    colorwheel[col:col+MR, 0] = 255
    return colorwheel / 255.0


def flow_to_color(flow_uv, max_flow=None):
    """Convert flow (2, H, W) tensor to RGB (H, W, 3) numpy array."""
    flow_uv = flow_uv.cpu().numpy().transpose(1, 2, 0)
    u, v = flow_uv[:, :, 0], flow_uv[:, :, 1]
    mag = np.sqrt(u**2 + v**2)
    if max_flow is None:
        max_flow = np.percentile(mag, 98)
    ang = np.arctan2(v, u) / np.pi  # [-1, 1]
    colorwheel = make_colorwheel()
    ncols = colorwheel.shape[0]
    # Map angle to colorwheel index
    fk = (ang + 1) / 2 * (ncols - 1)
    k0 = np.floor(fk).astype(int)
    k1 = (k0 + 1) % ncols
    f = (fk - k0)[:, :, np.newaxis]
    col = (1 - f) * colorwheel[k0] + f * colorwheel[k1]
    # Modulate by magnitude
    col = 1 - mag[:, :, np.newaxis] / (max_flow + 1e-8)
    col = np.clip(col, 0, 1)
    return col


# ═══════════════════════════════════════════════════════════════════════════
# Model & Data Loading
# ═══════════════════════════════════════════════════════════════════════════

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

def load_model(ckpt_path, device='cuda'):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = RAFTSpline(CFG).to(device).eval()
    sd = {}
    for k, v in ckpt['state_dict'].items():
        if not k.startswith('net.'):
            continue
        key = k[4:]
        key = key.replace('._orig_mod.', '.')  # handle torch.compile wrapper
        sd[key] = v
    model.load_state_dict(sd, strict=False)
    return model


# ═══════════════════════════════════════════════════════════════════════════
# Visualization
# ═══════════════════════════════════════════════════════════════════════════

def draw_flow_streamlines(ax, flow_np, step=16, scale=1.0, color='white', lw=0.6, alpha=0.7):
    """Overlay flow direction lines (streamlines) on top of a flow image.

    Subsamples a regular grid and draws short line segments in the flow direction.
    Produces the paper-style "motion trajectory" look.
    """
    u = flow_np[0].numpy()  # x-displacement
    v = flow_np[1].numpy()  # y-displacement
    H, W = u.shape

    # Subsample grid
    yy, xx = np.mgrid[step//2:H:step, step//2:W:step]
    uu = u[yy, xx]
    vv = v[yy, xx]

    # Filter out tiny flows
    mag = np.sqrt(uu**2 + vv**2)
    threshold = np.percentile(mag, 10) if mag.max() > 0 else 0.1
    keep = mag > threshold
    xx, yy, uu, vv = xx[keep], yy[keep], uu[keep], vv[keep]

    # Normalize for direction, scale by magnitude (capped)
    mag_keep = np.sqrt(uu**2 + vv**2)
    max_len = step * 0.8 * scale
    mag_clipped = np.clip(mag_keep, 0, max_len * 2)
    u_norm = uu / mag_keep * mag_clipped
    v_norm = vv / mag_keep * mag_clipped

    # Draw line segments from each seed point in the flow direction
    for i in range(len(xx)):
        ax.plot([xx[i], xx[i] + u_norm[i]],
                [yy[i], yy[i] + v_norm[i]],
                color=color, linewidth=lw, alpha=alpha, solid_capstyle='round')


def visualize_sample(model, batch, device, save_path, index=0, style='default'):
    """Generate comprehensive flow visualization for one sample.

    Args:
        style: 'default' (color only) or 'paper' (color + motion trajectory arrows)
    """
    ev = batch[DL.EV_REPR].to(device)
    gt = batch[DL.FLOW].to(device)
    gt_valid = batch.get(DL.FLOW_VALID, None)

    with torch.no_grad():
        _, bezier_up = model(voxel_grid=ev, images=None, iters=12, test_mode=True)
        pred = bezier_up.get_flow_from_reference(1.0)
        if pred.shape[-2:] != gt.shape[-2:]:
            pred = F.interpolate(pred, size=gt.shape[-2:], mode='bilinear')

    # Move to CPU
    ev_np = ev[0].cpu().numpy()
    pred_np = pred[0].cpu()
    gt_np = gt[0].cpu()
    valid_np = gt_valid[0].cpu().numpy() if gt_valid is not None else np.ones_like(gt_np[0], dtype=bool)

    H, W = pred_np.shape[1], pred_np.shape[2]

    # EPE map
    diff = pred_np - gt_np
    epe_map = torch.sqrt(diff.pow(2).sum(0)).numpy()
    epe_masked = epe_map[valid_np > 0] if valid_np is not None else epe_map.flatten()

    # Angular error map
    gt_norm = gt_np.norm(dim=0).clamp(min=1e-8)
    pred_norm = pred_np.norm(dim=0).clamp(min=1e-8)
    cos_sim = (pred_np * gt_np).sum(0) / (gt_norm * pred_norm)
    ae_map = torch.acos(cos_sim.clamp(-1, 1)).numpy() * (180.0 / np.pi)

    # ── Figure ─────────────────────────────────────────────────────
    fig = plt.figure(figsize=(18, 11))
    gs = GridSpec(2, 3, figure=fig, hspace=0.25, wspace=0.25,
                  height_ratios=[1, 0.55])

    show_arrows = (style == 'paper')
    arrow_step = 20  # grid spacing for flow arrows

    # [0, 0] Event representation (sum over bins to show motion trail)
    ax0 = fig.add_subplot(gs[0, 0])
    ev_sum = ev_np.sum(0)  # sum over time bins → each pixel intensity shows event density
    ax0.imshow(ev_sum, cmap='RdBu_r', aspect='auto')
    ax0.set_title(f'Event Representation (∑ over {ev_np.shape[0]} bins)', fontsize=11)
    ax0.axis('off')

    # [0, 1] Predicted flow
    ax1 = fig.add_subplot(gs[0, 1])
    flow_rgb = flow_to_color(pred_np)
    ax1.imshow(flow_rgb)
    if show_arrows:
        draw_flow_streamlines(ax1, pred_np, step=arrow_step, color='white', lw=0.4, alpha=0.5)
    ax1.set_title('Predicted Flow' + (' + Trajectories' if show_arrows else ''), fontsize=11)
    ax1.axis('off')

    # [0, 2] GT flow
    ax2 = fig.add_subplot(gs[0, 2])
    mask_np = valid_np if valid_np.dtype == bool else valid_np > 0
    gt_rgb = flow_to_color(gt_np)
    # Dim invalid areas
    invalid_mask = ~mask_np if mask_np is not None else np.zeros((H, W), dtype=bool)
    gt_rgb[invalid_mask] = 0.3
    ax2.imshow(gt_rgb)
    if show_arrows:
        draw_flow_streamlines(ax2, gt_np, step=arrow_step, color='white', lw=0.4, alpha=0.5)
    ax2.set_title('Ground Truth Flow' + (' + Trajectories' if show_arrows else ''), fontsize=11)
    ax2.axis('off')

    # [1, 0] EPE heatmap
    ax3 = fig.add_subplot(gs[1, 0])
    epe_plot = epe_map.copy()
    if mask_np is not None:
        epe_plot[~mask_np] = np.nan
    im3 = ax3.imshow(epe_plot, cmap='hot', aspect='auto')
    ax3.set_title(f'EPE Map (mean={epe_masked.mean():.2f}px)', fontsize=11)
    ax3.axis('off')
    plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04, label='EPE [px]')

    # [1, 1] Error distribution histogram
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.hist(epe_masked.clip(0, 20), bins=80, color='orangered', edgecolor='white',
             alpha=0.85, density=True)
    ax4.axvline(epe_masked.mean(), color='black', linestyle='--', linewidth=2,
                label=f'Mean: {epe_masked.mean():.2f} px')
    ax4.axvline(np.median(epe_masked), color='blue', linestyle='-', linewidth=1.5,
                label=f'Median: {np.median(epe_masked):.2f} px')
    ax4.set_xlabel('EPE [px]')
    ax4.set_ylabel('Density')
    ax4.set_title('Error Distribution', fontsize=11)
    ax4.legend(fontsize=9)
    ax4.set_xlim(0, min(20, np.percentile(epe_masked, 99)))

    # [1, 2] Summary statistics
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis('off')

    # Compute stats
    epe_val = epe_masked.mean()
    ae_val = ae_map[mask_np].mean() if mask_np is not None else ae_map.mean()
    p1 = (epe_masked > 1).mean() * 100
    p3 = (epe_masked > 3).mean() * 100
    p5 = (epe_masked > 5).mean() * 100
    p90 = np.percentile(epe_masked, 90)
    p99 = np.percentile(epe_masked, 99)

    stats_text = f"""
    Summary Statistics
    ═══════════════════

    Mean EPE:         {epe_val:.3f} px
    Mean AE:          {ae_val:.2f}°

    Outlier Fractions:
      1PE (>1px):     {p1:.1f}%
      3PE (>3px):     {p3:.1f}%
      5PE (>5px):     {p5:.1f}%

    Percentiles:
      P50 (median):   {np.median(epe_masked):.3f} px
      P90:            {p90:.3f} px
      P99:            {p99:.3f} px

    Valid pixels:     {int(mask_np.sum()) if mask_np is not None else H*W:,}
    Flow range pred:  [{pred_np.norm(dim=0).min():.1f}, {pred_np.norm(dim=0).max():.1f}]
    Flow range GT:    [{gt_np.norm(dim=0).min():.1f}, {gt_np.norm(dim=0).max():.1f}]
    """
    ax5.text(0.05, 0.95, stats_text, transform=ax5.transAxes,
             fontsize=9, fontfamily='monospace', verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Save
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return {'epe': epe_val, 'ae': ae_val, '1pe': p1, '3pe': p3}


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='Flow Visualization & Error Analysis')
    parser.add_argument('--ckpt', type=str, default='/mnt/d/DSEC/E_LU4_BD2.ckpt')
    parser.add_argument('--data', type=str, default='/mnt/d/DSEC')
    parser.add_argument('--index', type=int, nargs='+', default=None,
                        help='Specific sample indices (0-based)')
    parser.add_argument('--num_samples', type=int, default=1, help='Number of random samples')
    parser.add_argument('--output_dir', type=str, default='flow_vis')
    parser.add_argument('--style', type=str, default='default',
                        choices=['default', 'paper'],
                        help='Visualization style: default (color only) or paper (color + motion arrows)')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Loading model: {args.ckpt}')
    model = load_model(args.ckpt, device)

    print(f'Loading data: {args.data}')
    provider = DatasetProvider(
        {'path': args.data, 'load_voxel_grid': True, 'extended_voxel_grid': True,
         'normalize_voxel_grid': True},
        nbins_context=5, nbins_correlation=5)
    dataset = provider.get_train_dataset()

    if args.index is not None:
        indices = args.index
    else:
        rng = np.random.RandomState()
        indices = rng.choice(len(dataset), args.num_samples, replace=False).tolist()

    # Use DataLoader for reliable batch extraction
    loader = DataLoader(Subset(dataset, indices), batch_size=1, shuffle=False, num_workers=0)

    out_dir = Path(args.output_dir)
    results = []
    for i, batch in enumerate(loader):
        idx = indices[i]
        fname = out_dir / f'sample_{idx:04d}.png'
        print(f'  Sample {idx} → {fname}')
        try:
            stats = visualize_sample(model, batch, device, fname, idx, style=args.style)
            results.append({'idx': idx, **stats})
        except Exception as e:
            print(f'    ERROR: {e}')

    # Overall summary
    if len(results) > 1:
        print(f'\n  Overall ({len(results)} samples):')
        print(f'    Mean EPE: {np.mean([r["epe"] for r in results]):.3f}')
        print(f'    Mean AE:  {np.mean([r["ae"] for r in results]):.2f}°')
        print(f'    Mean 1PE: {np.mean([r["1pe"] for r in results]):.1f}%')
        print(f'    Mean 3PE: {np.mean([r["3pe"] for r in results]):.1f}%')

    print(f'\nDone. Output: {out_dir}/')


if __name__ == '__main__':
    main()
