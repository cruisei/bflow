"""
损失函数 / Loss Functions
═══════════════════════════

原文函数 (BFlow TPAMI 2024):
  l1_loss_channel_masked      — 带掩码的 L1 损失（逐像素 × 通道）
  l1_seq_loss_channel_masked  — 指数加权序列损失（RAFT 风格）
  l1_multi_seq_loss_channel_masked — 多时刻序列损失（MultiFlow 专用）

新增函数 (Our additions):
  cycle_consistency_loss       — 自监督运动自洽约束 ★ 推荐
  charbonnier_loss             — 鲁棒平滑 L1（抗事件相机噪声）★ 推荐
  trajectory_smoothness_loss   — 轨迹平滑度约束 ⚠ 慎用
  spatial_smoothness_loss      — 空间平滑度约束 ⚠ 需边缘感知权重
"""

from typing import List, Optional

import torch as th
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════════════
# 原文损失函数 / Original Loss Functions (BFlow TPAMI 2024)
# ═══════════════════════════════════════════════════════════════════════

def l1_loss_channel_masked(source: th.Tensor, target: th.Tensor,
                            valid_mask: Optional[th.Tensor]=None):
    """带有效像素掩码的 L1 损失 / L1 loss with valid-pixel masking.

    原文出处: BFlow TPAMI 2024, Section 9.1
    对每个像素在通道维求和后取 L1，只计算有效像素的平均值。

    Args:
        source:     (N, C, *) 预测光流
        target:     (N, C, *) 真实光流，形状与 source 相同
        valid_mask: (N, *)    布尔掩码，标记哪些像素有效（无通道维）
    """
    # source: (N, C, *) / target: (N, C, *), source.shape == target.shape
    # valid_mask: (N, *), where the channel dimension is missing. I.e. valid_mask.ndim == target.ndim - 1
    assert source.ndim > 2
    assert source.shape == target.shape

    loss = th.abs(source - target).sum(1)          # 在通道维求和 / sum over channel dim
    if valid_mask is not None:
        assert valid_mask.shape[0] == target.shape[0]
        assert valid_mask.ndim == target.ndim - 1
        assert valid_mask.dtype == th.bool
        assert loss.shape == valid_mask.shape
        loss_masked = loss[valid_mask].sum() / valid_mask.sum()  # 仅有效像素平均
        return loss_masked
    return th.mean(loss)                            # 全局平均 / global average


def l1_seq_loss_channel_masked(source_list: List[th.Tensor],
                                 target: th.Tensor,
                                 valid_mask: Optional[th.Tensor]=None,
                                 gamma: float=0.8):
    """指数加权序列 L1 损失 / Exponentially-weighted sequence loss.

    原文出处: BFlow TPAMI 2024, Section 9.2
    类似 RAFT: 对每次迭代的预测赋不同权重，后期迭代权重更高。
    gamma=0.8 → 最后一次迭代权重=1.0，越早迭代权重越低。

    Args:
        source_list: [(N, C, *), ...] 每次迭代的预测列表
        target:      (N, C, *)        真实光流
        valid_mask:  (N, *)           有效像素掩码
        gamma:       指数衰减因子（默认 0.8）
    """
    # source: [(N, C, *), ...], I predictions from I iterations
    # / I 次迭代的预测结果列表
    # target: (N, C, *), source.shape == target.shape
    # valid_mask: (N, *), where the channel dimension is missing. I.e. valid_mask.ndim == target.ndim - 1

    # Adopted from https://github.com/princeton-vl/RAFT/
    # 源自 RAFT 项目的训练策略

    n_predictions = len(source_list)
    loss = 0

    for i in range(n_predictions):
        i_weight = gamma**(n_predictions - i - 1)    # 越后期权重越大 / later iterations get higher weight
        i_loss = l1_loss_channel_masked(source_list[i], target, valid_mask)
        loss += i_weight * i_loss

    return loss


def l1_multi_seq_loss_channel_masked(src_list_list: List[List[th.Tensor]],
                                       target_list: List[th.Tensor],
                                       valid_mask_list: Optional[List[th.Tensor]]=None,
                                       gamma: float=0.8):
    """多时刻序列 L1 损失 / Multi-timestamp sequence loss.

    原文出处: BFlow TPAMI 2024, Section 9.3
    仅在 MultiFlow 数据集可用（提供多个中间时刻的 GT）。
    对每个时刻分别计算 L1 → 按时刻数平均 → 再对迭代次数指数加权。

    Args:
        src_list_list: [[(N, C, *), ...], ...] 外层=迭代, 内层=时刻
        target_list:   [(N, C, *), ...]        M 个时刻的 GT
        valid_mask_list: [(N, *), ...]         M 个时刻的有效掩码
        gamma:         指数衰减因子
    """
    # src_list_list: [[(N, C, *), ...], ...]
    # I*M predictions -> I iterations (outer) and M supervision targets (inner)
    # / 外层为迭代次数, 内层为 M 个监督时刻
    # target_list: [(N, C, *), ...], M supervision targets
    # valid_mask_list: [(N, *), ...], M supervision targets

    loss = 0
    num_iters = len(src_list_list)

    for iter_idx, sources_per_iter in enumerate(src_list_list):
        # iteration over RAFT iterations / 遍历每次 RAFT 迭代
        num_targets = len(sources_per_iter)
        assert num_targets > 0
        assert num_targets == len(target_list)
        i_loss = 0
        for tindex, source in enumerate(sources_per_iter):
            # iteration over prediction times / 遍历每个预测时刻
            i_loss += l1_loss_channel_masked(
                source, target_list[tindex],
                valid_mask_list[tindex] if valid_mask_list is not None else None)

        i_loss /= num_targets                           # 按时刻数平均 / average over timestamps
        i_weight = gamma**(num_iters - iter_idx - 1)    # 指数加权 / exponential weighting
        loss += i_weight * i_loss

    return loss


# ═══════════════════════════════════════════════════════════════════════
# 鲁棒损失与物理约束 / Robust & Physics-informed Regularization
# ═══════════════════════════════════════════════════════════════════════

def cycle_consistency_loss(
    bezier,             # BezierCurves instance (upsampled) / 上采样后的贝塞尔曲线实例
    coords0: th.Tensor, # (N, 2, H, W) reference coordinate grid / 参考坐标网格
    t_mid: float = 0.5,
    t_end: float = 1.0,
    detach_mid: bool = False,
):
    """自监督运动自洽损失 / Self-supervised cycle consistency loss.

    核心思想 / Core idea:
    粒子从 t=0 到 t_end 的位移，应该等于"先到 t_mid，再从 t_mid 到 t_end"的组合。
    C(t_end; x) ≈ C(t_mid; x) + [C(t_end)-C(t_mid)](x + C(t_mid; x))

    完全自监督，不需要任何 GT 标注。利用贝塞尔曲线可查询任意时刻流的能力，
    约束不同时刻之间的运动关系必须物理自洽。

    Args:
        bezier:     BezierCurves 实例，提供 get_flow_from_reference() 方法
        coords0:    (N, 2, H, W) 参考坐标网格（非归一化）
        t_mid:      中间时刻，默认 0.5
        t_end:      终点时刻，默认 1.0
        detach_mid: 是否断开 C(t_mid) 的梯度。True 时梯度只流向 C(t_end)，
                    适用于包含近线性运动的场景，防止 cycle 与 L1 锚点冲突。
                    非线性为主的场景保持 False。
    Returns:
        标量 L1 损失（仅有效/边界内像素）
    """
    # 1. 从贝塞尔曲线获取两个时刻的光流 / Get flows from the Bezier parameterization
    f_mid = bezier.get_flow_from_reference(t_mid)   # C(t_mid): (N, 2, H, W)
    f_end = bezier.get_flow_from_reference(t_end)   # C(t_end): (N, 2, H, W)

    # 可选: 断开中间流梯度，防止 cycle 阻碍 L1 重塑曲线（线性运动有帮助）
    # Optional: detach intermediate flow to prevent cycle from
    # resisting L1-driven curve reshaping (helps linear motion)
    if detach_mid:
        f_mid = f_mid.detach()

    # 2. 剩余位移 / Residual displacement from t_mid to t_end
    f_residual = f_end - f_mid                      # (N, 2, H, W)

    # 3. 粒子在 t_mid 时刻的位置 / Particle position at time t_mid
    N, _, H, W = f_mid.shape
    coords_mid = coords0 + f_mid                     # x + C(t_mid): (N, 2, H, W)

    # 归一化到 [-1, 1] 供 grid_sample 使用 / Normalize to [-1, 1] for F.grid_sample
    coords_norm = th.stack([
        2.0 * coords_mid[:, 0] / (W - 1) - 1.0,
        2.0 * coords_mid[:, 1] / (H - 1) - 1.0,
    ], dim=-1)                                         # (N, H, W, 2)

    # 4. 在粒子位置处采样剩余位移 / Sample residual displacement at particle positions
    f_residual_warped = F.grid_sample(
        f_residual,
        coords_norm,
        mode='bilinear',
        padding_mode='zeros',
        align_corners=True,
    )                                                 # (N, 2, H, W)

    # 5. 组合流估计 / Composed flow estimate
    f_composed = f_mid + f_residual_warped            # (N, 2, H, W)

    # 6. 边界掩码: 排除 warp 到图像外的像素 / Border mask: exclude pixels that warp out of bounds
    border_mask = (
        (coords_mid[:, 0] >= 0) & (coords_mid[:, 0] < W) &
        (coords_mid[:, 1] >= 0) & (coords_mid[:, 1] < H)
    )                                                 # (N, H, W)

    # 7. 逐像素 L1 + 掩码 / Per-pixel L1, masked
    loss = (f_end - f_composed).abs().sum(dim=1)      # (N, H, W)
    valid_count = border_mask.sum()
    if valid_count > 0:
        loss = (loss * border_mask).sum() / valid_count
    else:
        loss = loss.mean()

    return loss


def charbonnier_loss(source: th.Tensor, target: th.Tensor,
                     eps: float = 1e-3) -> th.Tensor:
    """Charbonnier 鲁棒损失（平滑 L1）/ Robust smooth-L1 loss for event-camera noise.

    公式 / Formula: sqrt((x - y)² + ε²)
    - 误差大时 ≈ |x-y|（L1，不过度惩罚噪声）
    - 误差小时 ≈ (x-y)²/(2ε)（L2，平滑优化）
    自动过滤事件相机常见的热噪声尖峰。

    Args:
        source, target: (N, C, *) 同形状张量 / tensors of same shape
        eps:            平滑常数（默认 1e-3）/ smoothing constant

    Returns:
        标量平均损失 / Scalar mean loss
    """
    diff = source - target
    return th.sqrt((diff ** 2).sum(dim=1) + eps ** 2).mean()


def trajectory_smoothness_loss(bezier, order: int = 2) -> th.Tensor:
    """轨迹平滑度约束 / Trajectory smoothness via control point differences.

    ⚠ 警告: 与高阶贝塞尔曲线 (degree ≥ 4) 有根本性冲突。
    加速运动需要大的控制点差值，惩罚 ΔP 会强制曲线退化为恒定速度。
    仅在 degree ≤ 3 时安全使用。

    惩罚相邻贝塞尔控制点之间的差分:
      order=1: 速度平滑 — 惩罚 |P_{i+1} - P_i|
      order=2: 加速度平滑 — 惩罚 |P_{i+1} - 2P_i + P_{i-1}|

    Args:
        bezier: BezierCurves 实例（._param_view → N, 2, K, H, W）
        order:  1=速度, 2=加速度

    Returns:
        标量平均惩罚值
    """
    params = bezier._param_view()  # (N, 2, K, H, W): 控制点参数 / control point parameters

    if order == 1:
        # 一阶差分: |P_{i+1} - P_i| / First-order difference (velocity)
        diff = (params[:, :, 1:] - params[:, :, :-1]) ** 2
    elif order == 2:
        # 二阶差分: |P_{i+1} - 2*P_i + P_{i-1}| / Second-order difference (acceleration)
        diff = (params[:, :, 2:] - 2 * params[:, :, 1:-1] + params[:, :, :-2]) ** 2
    else:
        raise ValueError(f"order must be 1 or 2, got {order}")

    return diff.mean()


def spatial_smoothness_loss(bezier, edge_weight: Optional[th.Tensor] = None,
                            order: int = 2) -> th.Tensor:
    """空间平滑度约束 / Spatial smoothness via control point gradients.

    同一物体上的相邻像素应有相似的贝塞尔控制点（相似的运动轨迹）。
    惩罚控制点参数的空间梯度。可选边缘感知加权。

    Args:
        bezier:      BezierCurves 实例
        edge_weight: (N, H, W) 可选边缘感知权重。均匀区域=1（惩罚），物体边界=0（允许不连续）
        order:       2=L2 梯度惩罚（默认）, 1=L1

    Returns:
        标量平均惩罚值
    """
    params = bezier._param_view()  # (N, 2, K, H, W)
    N, _, K, H, W = params.shape

    # 每个控制点的空间梯度 / Spatial gradients of each control point
    grad_x = params[:, :, :, :, 1:] - params[:, :, :, :, :-1]  # (N, 2, K, H, W-1)
    grad_y = params[:, :, :, 1:, :] - params[:, :, :, :-1, :]  # (N, 2, K, H-1, W)

    if order == 2:
        loss = (grad_x ** 2).mean() + (grad_y ** 2).mean()
    else:
        loss = grad_x.abs().mean() + grad_y.abs().mean()

    if edge_weight is not None:
        # 边缘感知加权: 均匀区域权重高（惩罚），边缘处权重低（允许不连续）
        # Apply edge-aware weighting: punish more where weight is high (uniform regions)

        # 下采样权重以匹配贝塞尔分辨率 / Downsample weight to match bezier resolution
        if edge_weight.shape[-2:] != (H, W):
            edge_weight = F.interpolate(
                edge_weight.unsqueeze(1).float(),
                size=(H, W), mode='bilinear', align_corners=True
            ).squeeze(1)

        # 水平梯度加权 / Weight horizontal gradients
        wx = (edge_weight[:, :, 1:] + edge_weight[:, :, :-1]) / 2
        loss_x = ((grad_x ** 2).mean(dim=(1, 2)) *
                  wx.unsqueeze(1).expand(-1, K, -1, -1).mean(dim=(2, 3))).mean()

        # 垂直梯度加权 / Weight vertical gradients
        wy = (edge_weight[:, 1:, :] + edge_weight[:, :-1, :]) / 2
        loss_y = ((grad_y ** 2).mean(dim=(1, 2)) *
                  wy.unsqueeze(1).expand(-1, K, -1, -1).mean(dim=(2, 3))).mean()

        loss = loss_x + loss_y

    return loss
