"""
贝塞尔曲线连续时间光流参数化 / Bezier Curve Continuous-Time Flow Parameterization
═══════════════════════════════════════════════════════════════════════════════════

原文核心创新 (BFlow TPAMI 2024, Section 1.2-1.3):
用 n 次贝塞尔曲线将光流参数化为时间的连续函数，可以从任意 t∈[0,1] 查询光流。

  B(t) = Σ binom(n,i) · (1-t)^(n-i) · t^i · P_i

  P_0 固定为原点 (0,0) — 参考帧的像素位置
  P_1..P_n 是网络学习的控制点，存储在 self._params 中
  对于 degree=n 的曲线: self._params.shape = (N, 2*n, H, W)
  因为只存 P_1..P_n（n 个控制点 × 2 通道），P_0 隐式为 0

关键性质:
  - C(0) = 0 (参考帧无运动)
  - C(1) = P_n (终点光流 = 最后一个控制点)
  - 曲线 C∞ 光滑，可在任意 t 处查询
  - 8x 凸组合上采样 (与 RAFT 一致)
"""

from __future__ import annotations

import math
from typing import Union, List

import numpy as np
import torch as th
from numba import jit

has_scipy_special = True
try:
    from scipy import special
except ImportError:
    has_scipy_special = False

from models.raft_utils.utils import cvx_upsample


class BezierCurves:
    """贝塞尔曲线类 — 连续时间光流的核心数据结构 / Continuous-time flow core.

    每个控制点位于 R^2 空间（x 和 y 位移分量）。
    参数存储: (batch, 2*degree, height, width) — 只存 P_1..P_n，P_0 隐式为 0。
    """
    # Each ctrl point lives in R^2 / 每个控制点位于二维空间
    CTRL_DIM: int = 2

    def __init__(self, bezier_params: th.Tensor):
        """从已存储的参数初始化 / Initialize from stored parameters.

        Args:
            bezier_params: (batch, 2*degree, height, width) 从 P_1 到 P_n 的控制点
        """
        # bezier_params: batch, ctrl_dim*(n_ctrl_pts - 1), height, width
        assert bezier_params.ndim == 4
        self._params = bezier_params

        # 元信息 / metadata
        self.batch, channels, self.ht, self.wd = self._params.shape
        assert channels % 2 == 0
        # P0 始终为零（参考像素位置），因此只计算 P1, P2, ...
        # P0 is always zeros as it corresponds to the pixel locations.
        # Consequently, we only compute P1, P2, ...
        self.n_ctrl_pts = channels // self.CTRL_DIM + 1
        assert self.n_ctrl_pts > 0

        # 组合数函数兼容性 / comb function compatibility
        self.use_math_comb = hasattr(math, 'comb')
        if not self.use_math_comb:
            assert has_scipy_special
            assert hasattr(special, 'comb')

    def comb(self, n: int, k:int):
        """计算组合数 C(n,k) / Compute binomial coefficient."""
        if self.use_math_comb:
            return math.comb(n, k)
        return special.comb(n, k)

    @classmethod
    def create_from_specification(cls, batch_size: int, n_ctrl_pts: int,
                                   height: int, width: int,
                                   device: th.device) -> BezierCurves:
        """从规格创建零初始化的贝塞尔曲线 / Create zero-initialized Bezier curves.

        所有控制点初始化为 0 — 即初始预测"没有运动"。
        """
        assert batch_size > 0 and n_ctrl_pts > 1 and height > 0 and width > 0
        params = th.zeros(batch_size, cls.CTRL_DIM * (n_ctrl_pts - 1),
                          height, width, device=device)
        return cls(params)

    @classmethod
    def from_2view(cls, flow_tensor: th.Tensor) -> BezierCurves:
        """从两视图光流创建（用于可视化对比）/ Create from 2-view flow for visualization."""
        # This function has been written to visualize 2-view predictions for our paper.
        batch_size, channel_size, height, width = flow_tensor.shape
        assert channel_size == 2 == cls.CTRL_DIM
        return cls(flow_tensor)

    @classmethod
    def create_from_voxel_grid(cls, voxel_grid: th.Tensor,
                                downsample_factor: int=8,
                                bezier_degree: int=2) -> BezierCurves:
        """从体素网格创建贝塞尔曲线（训练/推理入口）/ Create from voxel grid (entry point).

        默认 8x 下采样（与 RAFT 一致），控制点数量 = degree + 1。
        """
        assert isinstance(downsample_factor, int) and downsample_factor >= 1
        batch, _, ht, wd = voxel_grid.shape
        assert ht % 8 == 0 and wd % 8 == 0
        ht, wd = ht//downsample_factor, wd//downsample_factor  # 1/8 分辨率
        n_ctrl_pts = bezier_degree + 1                         # degree=2 → 3 个控制点
        return cls.create_from_specification(batch_size=batch, n_ctrl_pts=n_ctrl_pts,
                                             height=ht, width=wd,
                                             device=voxel_grid.device)

    # ── 属性 / Properties ─────────────────────────────────────────────

    @property
    def device(self):       return self._params.device
    @property
    def dtype(self):        return self._params.dtype
    @property
    def requires_grad(self): return self._params.requires_grad
    @property
    def batch_size(self):   return self._params.shape[0]
    @property
    def degree(self):       return self.n_ctrl_pts - 1      # 曲线次数 / curve degree
    @property
    def dim(self):          return self._params.shape[1]     # 参数通道数 / param channels
    @property
    def height(self):       return self._params.shape[-2]
    @property
    def width(self):        return self._params.shape[-1]

    # ── 参数操作 / Parameter Operations ───────────────────────────────

    def get_params(self) -> th.Tensor:
        """获取原始参数张量 / Get raw parameter tensor."""
        return self._params

    def _param_view(self) -> th.Tensor:
        """重塑为 (batch, 2, degree, H, W) 便于控制点维度操作 / Reshape for control-point dim ops."""
        return self._params.view(self.batch, self.CTRL_DIM, self.degree, self.ht, self.wd)

    def delta_update_params(self, delta_bezier: th.Tensor) -> None:
        """迭代更新: B(k+1) = B(k) + ΔB / In-place parameter update.

        GRU 输出 delta_bezier，直接加到当前控制点上。
        """
        assert delta_bezier.shape == self._params.shape
        self._params = self._params + delta_bezier

    # ── 上采样 / Upsampling ──────────────────────────────────────────

    def create_upsampled(self, mask: th.Tensor) -> BezierCurves:
        """8x 凸组合上采样 / 8x convex combination upsampling.

        类似 RAFT: 用 3×3 邻域 softmax 权重将 1/8 分辨率的控制点
        上采样到全分辨率。
        """
        up_params = cvx_upsample(self._params, mask)
        return BezierCurves(up_params)

    # ── 梯度操作 / Gradient Operations ───────────────────────────────

    def detach(self, clone: bool=False, cpu: bool=False) -> BezierCurves:
        """分离计算图 / Detach from computation graph."""
        params = self._params.detach()
        if cpu:    return BezierCurves(params.cpu())
        if clone:  params = params.clone()
        return BezierCurves(params)

    def detach_(self, cpu: bool=False) -> None:
        """原地分离 / Detach in-place."""
        self._params = self._params.detach()
        if cpu: self._params = self._params.cpu()

    def cpu(self) -> BezierCurves:
        return BezierCurves(self._params.cpu())

    def cpu_(self) -> None:
        self._params = self._params.cpu()

    # ═══════════════════════════════════════════════════════════════════
    # 核心: 从贝塞尔曲线计算光流 / Core: Flow from Bezier Curve
    # ═══════════════════════════════════════════════════════════════════

    @staticmethod
    def _get_binom_coeffs(degree: int):
        """二项式系数 C(n, k) / Binomial coefficients for Bernstein polynomials.

        用于: B(t) = Σ C(n,i) · (1-t)^(n-i) · t^i · P_i
        """
        n = degree
        k = np.arange(degree) + 1
        return special.binom(n, k)

    @staticmethod
    @jit(nopython=True)
    def _get_time_coeffs(timestamps: np.ndarray, degree: int):
        """时间系数: (1-t)^(n-i) · t^i / Time coefficients for Bernstein basis.

        用 numba JIT 加速 — 这是计算瓶颈之一。
        对每个时间戳 t 和每个控制点 i，计算 (1-t)^(degree-i) * t^i。
        """
        assert timestamps.min() >= 0 and timestamps.max() <= 1
        assert timestamps.ndim == 1

        num_ts = timestamps.size
        out = np.zeros((num_ts, degree))
        for t_idx in range(num_ts):
            for d_idx in range(degree):
                time = timestamps[t_idx]
                i = d_idx + 1
                out[t_idx, d_idx] = (1 - time)**(degree - i)*time**i
        return out

    def _compute_flow_from_timestamps(self,
                                       timestamps: Union[List[float], np.ndarray]):
        """从时间戳计算光流 / Compute flow for multiple timestamps.

        公式: flow[t] = Σ C(n,i) · (1-t)^(n-i) · t^i · P_i

        步骤:
          1. 计算二项式系数 C(n,i)
          2. 用 numba 计算时间系数 (1-t)^(n-i) · t^i
          3. einsum 融合: params @ coefficients → flow
        """
        if isinstance(timestamps, list):
            timestamps = np.asarray(timestamps)
        else:
            assert isinstance(timestamps, np.ndarray)
        assert timestamps.dtype == 'float64' and timestamps.size > 0
        assert np.min(timestamps) >= 0 and np.max(timestamps) <= 1

        degree = self.degree
        binom_coeffs = self._get_binom_coeffs(degree)          # 二项式系数 / binomial coeffs
        time_coeffs = self._get_time_coeffs(timestamps, degree) # 时间系数 / time coeffs
        # 多项系数: (T, degree) — 合并二项式和时间权重
        polynomial_coeffs = np.einsum('j,ij->ij', binom_coeffs, time_coeffs)
        polynomial_coeffs = th.from_numpy(polynomial_coeffs).float().to(device=self.device)

        # params: (batch, 2, degree, H, W)  控制点
        # polynomial_coeffs: (T, degree)     多项系数
        # flow: (T, batch, 2, H, W)         每个时刻的光流
        params = self._param_view()
        flow = th.einsum('bdphw,tp->tbdhw', params, polynomial_coeffs)
        return flow

    def get_flow_from_reference(self,
                                 time: Union[float, int, List[float], np.ndarray]
                                 ) -> th.Tensor:
        """从参考时刻查询光流 / Query flow from reference time.

        这是对外的主 API。支持:
          - 标量: t=0 → 零光流 (快速路径), t=1 → 直接返回 P_end
          - 列表/数组: 多个时刻 → (T, N, 2, H, W)
          中间值 → 走完整的 Bernstein 求和
        """
        params = self._param_view()
        batch, dim, degree, height, width = params.shape
        time_is_scalar = isinstance(time, int) or isinstance(time, float)
        if time_is_scalar:
            assert 0.0 <= time <= 1.0
            if time == 1:
                # 快速路径: t=1 → 最后一个控制点 / fast path: t=1 returns last control point
                P_end = params[:, :, -1, ...]
                return P_end
            if time == 0:
                # 快速路径: t=0 → 零光流 (参考位置无运动) / fast path: t=0 returns zero flow
                return th.zeros((batch, dim, height, width),
                               dtype=self.dtype, device=self.device)
            time = np.array([time], dtype='float64')
        elif isinstance(time, list):
            time = np.asarray(time, dtype='float64')
        else:
            assert isinstance(time, np.ndarray)
        assert time.dtype == 'float64' and time.size > 0
        assert np.min(time) >= 0 and np.max(time) <= 1

        # 从参考位置到目标位置的光流 / flow from reference to queried times
        flows = self._compute_flow_from_timestamps(timestamps=time)
        if time_is_scalar:
            assert flows.shape[0] == 1
            return flows[0]  # (N, 2, H, W)
        return flows         # (T, N, 2, H, W)
