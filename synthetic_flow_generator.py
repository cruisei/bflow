"""
自包含合成事件数据生成器（带精确 GT 光流）/ Self-contained synthetic generator
═════════════════════════════════════════════════════════════════════════════

从已知参数化运动场生成事件体素网格，同时提供任意 t∈[0,1] 时刻的精确 GT 光流。
免下载数据集即可验证光流改进效果。

运动类型 / Motion types:
  - translate:    恒定速度平移 / constant velocity
  - accelerate:   二次加速 / quadratic acceleration
  - sinusoidal:   正弦振荡（真正非线性，贝塞尔曲线应表现最好）/ oscillating
  - rotate:       绕中心旋转 / rotation around center

输出 / Output: (event_voxel, gt_flows dict[t → flow_tensor])
"""

import numpy as np
import torch
import torch.nn.functional as F


def generate_motion_field(H, W, t, motion_type='accelerate', params=None):
    """
    Generate dense ground-truth optical flow from t=0 to time t.

    Returns (1, 2, H, W) tensor: displacement for each pixel from t=0 to t.
    """
    if params is None:
        params = {}

    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32),
                             torch.arange(W, dtype=torch.float32),
                             indexing='ij')

    if motion_type == 'translate':
        # Constant velocity: v(t) = v0
        vx = params.get('vx', W * 0.3)   # pixels per unit time
        vy = params.get('vy', H * 0.05)
        flow_x = t * vx * torch.ones_like(xx)
        flow_y = t * vy * torch.ones_like(yy)

    elif motion_type == 'accelerate':
        # Constant acceleration: v(t) = a*t, position = 0.5*a*t^2
        ax = params.get('ax', W * 0.6)
        ay = params.get('ay', H * 0.1)
        flow_x = 0.5 * ax * (t ** 2) * torch.ones_like(xx)
        flow_y = 0.5 * ay * (t ** 2) * torch.ones_like(yy)

    elif motion_type == 'sinusoidal':
        # Sinusoidal velocity: v(t) = A*sin(2π*f*t), position integral
        amp_x = params.get('amp_x', W * 0.2)
        amp_y = params.get('amp_y', H * 0.1)
        freq = params.get('freq', 1.0)
        # position(t) = ∫ A*sin(2π*f*t) dt = A/(2π*f) * (1 - cos(2π*f*t))
        scale = 1.0 / (2 * np.pi * freq)
        flow_x = amp_x * scale * (1 - np.cos(2 * np.pi * freq * t)) * torch.ones_like(xx)
        flow_y = amp_y * scale * (1 - np.cos(2 * np.pi * freq * t)) * torch.ones_like(yy)

    elif motion_type == 'rotate':
        # Rotation around center with angular acceleration
        cx, cy = params.get('cx', W / 2), params.get('cy', H / 2)
        omega = params.get('omega', np.pi / 4)  # max angular velocity (rad/unit time)
        # θ(t) = 0.5 * omega * t^2
        theta = 0.5 * omega * (t ** 2)

        dx = xx - cx
        dy = yy - cy
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        new_x = cx + dx * cos_t - dy * sin_t
        new_y = cy + dx * sin_t + dy * cos_t
        flow_x = new_x - xx
        flow_y = new_y - yy

    elif motion_type == 'shear_accelerate':
        # Shear + acceleration: more complex, spatially varying motion
        ax = params.get('ax', W * 0.5)
        flow_x = 0.5 * ax * (t ** 2) * torch.ones_like(xx)
        # y displacement depends on x position (shear)
        flow_y = 0.3 * (xx / W) * 0.5 * ax * (t ** 2)

    else:
        raise ValueError(f"Unknown motion type: {motion_type}")

    flow = torch.stack([flow_x, flow_y], dim=0).unsqueeze(0)  # (1, 2, H, W)
    return flow


def generate_events_from_motion(H, W, nbins_total, motion_type='accelerate',
                                 params=None, noise_std=0.0):
    """
    Generate event voxel grid from continuous motion field.

    The key insight: an edge at position p(0) generates events at
    intermediate positions p(t) as it moves. We discretize the trajectory
    into nbins_total time bins and place edge patterns at each position.

    Args:
        H, W: spatial dimensions
        nbins_total: number of time bins in the event representation
        motion_type: type of motion
        params: motion parameters dict
        noise_std: std of Gaussian noise added to event voxel

    Returns:
        voxel: (1, nbins_total, H, W) event representation
        gt_flows: dict mapping timestamp -> (1, 2, H, W) flow tensor
    """
    if params is None:
        params = {}

    voxel = torch.zeros(1, nbins_total, H, W)
    gt_flows = {}

    # Generate edge patterns along the trajectory
    for b in range(nbins_total):
        t = b / max(nbins_total - 1, 1)  # normalized time [0, 1]

        # Compute position of the moving pattern at time t
        flow_t = generate_motion_field(H, W, t, motion_type, params)
        gt_flows[t] = flow_t  # (1, 2, H, W)

        # Place an edge pattern at representative points
        # We sample a grid of points and warp them by the flow
        step = 16
        for cy in range(step, H - step, step):
            for cx in range(step, W - step, step):
                # Warp this grid point
                fx = flow_t[0, 0, cy, cx].item()
                fy = flow_t[0, 1, cy, cx].item()
                wx = int(cx + fx)
                wy = int(cy + fy)
                if 3 <= wx < W - 3 and 3 <= wy < H - 3:
                    # Bright edge at the warped position
                    voxel[0, b, wy - 1:wy + 1, wx - 1:wx + 1] += 0.5
                    # Dark edge slightly behind (along motion direction)
                    bx = int(wx - np.sign(fx) * 3) if abs(fx) > 1 else wx - 3
                    by = int(wy - np.sign(fy) * 3) if abs(fy) > 1 else wy - 3
                    bx = max(0, min(W - 1, bx))
                    by = max(0, min(H - 1, by))
                    voxel[0, b, by - 1:by + 1, bx - 1:bx + 1] -= 0.3

    # Clip to reasonable range
    voxel = voxel.clamp(-1, 1)

    # Add noise if requested
    if noise_std > 0:
        voxel = voxel + torch.randn_like(voxel) * noise_std

    return voxel, gt_flows


def generate_evaluation_batch(H=256, W=320, nbins_total=65,
                               motion_types=None, noise_std=0.02):
    """
    Generate a batch of synthetic samples for evaluation.

    Returns list of (voxel, gt_flows, motion_type) tuples.
    """
    if motion_types is None:
        motion_types = ['translate', 'accelerate', 'sinusoidal']

    samples = []
    for mt in motion_types:
        voxel, gt_flows = generate_events_from_motion(
            H, W, nbins_total, motion_type=mt, noise_std=noise_std)
        samples.append((voxel, gt_flows, mt))

    return samples


# ═══════════════════════════════════════════════════════════════════════
# Test
# ═══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("Testing synthetic event generator...")
    H, W, nbins = 128, 160, 35  # Small for quick test

    for mt in ['translate', 'accelerate', 'sinusoidal', 'rotate']:
        voxel, gt_flows = generate_events_from_motion(
            H, W, nbins, motion_type=mt, noise_std=0.01)

        # Verify properties
        flow_t0 = gt_flows[0.0]
        flow_t1 = gt_flows[1.0]
        flow_t05 = gt_flows[0.5]

        print(f"\n  {mt}:")
        print(f"    Voxel shape: {voxel.shape}, range: [{voxel.min():.3f}, {voxel.max():.3f}]")
        print(f"    Flow at t=0:   max={flow_t0.abs().max():.4f} (should be ~0)")
        print(f"    Flow at t=0.5:  mean={flow_t05.abs().mean():.4f}")
        print(f"    Flow at t=1.0:  mean={flow_t1.abs().mean():.4f}")

        # Verify flow at t=0 is zero
        assert flow_t0.abs().max() < 1e-4, f"Flow at t=0 should be 0, got {flow_t0.abs().max()}"

        # Verify flow is continuous: check t=0.5 is roughly between 0 and t=1
        if mt in ['translate', 'accelerate']:
            half_mean = flow_t05.abs().mean()
            full_mean = flow_t1.abs().mean()
            print(f"    Continuity check: t=0.5/t=1.0 ratio = {half_mean/full_mean:.3f}")

    print("\n✓ All motion types verified")
    print("✓ GT flows available at any t ∈ [0, 1]")
