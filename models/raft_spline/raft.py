"""
RAFT-Spline 主模型 / Main Model (BFlow TPAMI 2024, Section 7)
═════════════════════════════════════════════════════════════════

整体流程 / Forward Pipeline:
  1. 特征提取 / Feature Extraction: fnet_ev (事件) + fnet_img (可选图像)
  2. 上下文编码 / Context Encoding: cnet → net(tanh) + inp(relu)
  3. 初始化 / Initialization: 贝塞尔曲线从零开始 (所有控制点=0)
  4. 多目标相关体 / Multi-Target Correlation: 参考帧 × 多个中间时刻
  5. 迭代更新 × 12 / Iterative Update:
     a. 从贝塞尔曲线获取多时刻光流
     b. 在光流引导位置查找相关特征
     c. GRU 更新隐藏状态 → 预测 Δ贝塞尔参数
     d. B(k+1) = B(k) + ΔB
     e. 8x 凸组合上采样
"""

from typing import Dict, Any, Optional, List

import torch
import torch.nn as nn

from models.raft_spline.bezier import BezierCurves
from models.raft_spline.update import BasicUpdateBlock
from models.raft_utils.extractor import BasicEncoder
from models.raft_utils.corr import CorrComputation, CorrBlockParallelMultiTarget
from models.raft_utils.utils import coords_grid
from utils.timers import CudaTimerDummy as CudaTimer


class RAFTSpline(nn.Module):
    """RAFT-Spline: RAFT 架构 + 贝塞尔曲线连续时间光流参数化."""

    def __init__(self, model_params: Dict[str, Any]):
        super().__init__()
        # ── 基础配置 / Basic config ──
        nbins_context = model_params['num_bins']['context']          # 上下文窗口大小 / context bins
        nbins_correlation = model_params['num_bins']['correlation']  # 相关窗口大小 / correlation bins
        self.bezier_degree = model_params['bezier_degree']           # 贝塞尔次数 / Bezier degree
        self.detach_bezier = model_params['detach_bezier']           # 是否断开贝塞尔梯度
        self.use_compile = model_params.get('use_compile', False)    # torch.compile 加速
        print(f'Detach Bezier curves: {self.detach_bezier}')
        if self.use_compile:
            print('torch.compile: enabled (mode=reduce-overhead)')

        assert nbins_correlation > 0 and nbins_context > 0
        assert self.bezier_degree >= 1
        self.nbins_context = nbins_context
        self.nbins_corr = nbins_correlation

        print('RAFT-Spline config:')
        print(f'Num bins context: {nbins_context}')
        print(f'Num bins correlation: {nbins_correlation}')

        corr_params = model_params['correlation']
        self.corr_use_cosine_sim = corr_params['use_cosine_sim']

        ev_corr_params = corr_params['ev']
        self.ev_corr_target_indices = ev_corr_params['target_indices']
        self.ev_corr_levels = ev_corr_params['levels']
        # TODO: fix this in the config
        #self.ev_corr_radius = ev_corr_params['radius']
        self.ev_corr_radius = 4

        self.img_corr_params = None
        if model_params['use_boundary_images']:
            print('Using images')
            self.img_corr_params = corr_params['img']
            assert 'levels' in self.img_corr_params
            assert 'radius' in self.img_corr_params

        self.hidden_dim = hdim = model_params['hidden']['dim']
        self.context_dim = cdim = model_params['context']['dim']
        cnorm = model_params['context']['norm']
        feature_dim = model_params['feature']['dim']
        fnorm = model_params['feature']['norm']

        # ── 特征网络、上下文网络、更新模块 / feature, context, update ──
        context_dim = 0
        self.fnet_img = None
        if self.img_corr_params is not None:
            self.fnet_img = BasicEncoder(input_dim=3, output_dim=feature_dim, norm_fn=fnorm)
            context_dim += 3
        self.fnet_ev = None
        if model_params['use_events']:
            print('Using events')
            assert 0 not in self.ev_corr_target_indices
            assert len(self.ev_corr_target_indices) > 0
            assert max(self.ev_corr_target_indices) < self.nbins_context
            assert len(self.ev_corr_target_indices)  == len(self.ev_corr_levels)
            self.fnet_ev = BasicEncoder(input_dim=nbins_correlation, output_dim=feature_dim, norm_fn=fnorm)
            context_dim += nbins_context
        assert self.fnet_ev is not None or self.fnet_img is not None
        self.cnet = BasicEncoder(input_dim=context_dim, output_dim=hdim + cdim, norm_fn=cnorm)

        self.update_block = BasicUpdateBlock(model_params, hidden_dim=hdim)

        if self.use_compile:
            if hasattr(torch, 'compile'):
                try:
                    # mode='default': inductor kernel fusion (no CUDA Graphs, avoids GRU in-place conflict)
                    self.update_block = torch.compile(self.update_block, mode='default')
                    print('torch.compile: update_block compiled (mode=default)')
                except Exception as e:
                    print(f'torch.compile failed (requires C compiler for Triton): {e}')
                    print('Falling back to eager mode — install build-essential for torch.compile')
            else:
                print('torch.compile not available, using eager mode')

    def freeze_bn(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    def initialize_flow(self, input_):
        N, _, H, W = input_.shape
        # batch, 2, ht, wd
        downsample_factor = 8
        coords0 = coords_grid(N, H//downsample_factor, W//downsample_factor, device=input_.device)
        bezier = BezierCurves.create_from_voxel_grid(input_, downsample_factor=downsample_factor, bezier_degree=self.bezier_degree)
        return coords0, bezier

    def gen_voxel_grids(self, input_: torch.Tensor):
        # input_: N, nbins_context + nbins_corr - 1 , H, W
        assert self.nbins_context + self.nbins_corr - 1 == input_.shape[-3]
        corr_grids = list()
        # We need to add the reference index (which is 0).
        indices_with_reference = [0]
        indices_with_reference.extend(self.ev_corr_target_indices)
        for idx in indices_with_reference:
            slice_ = input_[:, idx:idx+self.nbins_corr, ...]
            corr_grids.append(slice_)
        context_grid = input_[:, -self.nbins_context:, ...]
        return corr_grids, context_grid

    def forward(self,
                voxel_grid: Optional[torch.Tensor]=None,
                images: Optional[List[torch.Tensor]]=None,
                iters: int=12,
                flow_init: Optional[BezierCurves]=None,
                test_mode: bool=False):
        assert voxel_grid is not None or images is not None
        assert iters > 0

        hdim = self.hidden_dim
        cdim = self.context_dim
        current_device = voxel_grid.device if voxel_grid is not None else images[0].device

        corr_computation_events = None
        context_input = None
        with CudaTimer(current_device, 'fnet_ev'):
            if self.fnet_ev is not None:
                assert voxel_grid is not None
                voxel_grid = voxel_grid.contiguous()
                corr_grids, context_input = self.gen_voxel_grids(voxel_grid)
                fmaps_ev = self.fnet_ev(corr_grids)
                fmaps_ev = [x.float() for x in fmaps_ev]
                fmap1_ev = fmaps_ev[0]
                fmap2_ev = torch.stack(fmaps_ev[1:], dim=0)
                corr_computation_events = CorrComputation(fmap1_ev, fmap2_ev, num_levels_per_target=self.ev_corr_levels)

        corr_computation_frames = None
        with CudaTimer(current_device, 'fnet_img'):
            if self.fnet_img is not None:
                assert self.img_corr_params is not None
                assert len(images) == 2
                # images[0]: at reference time
                # images[1]: at target time
                images = [2 * (x.float().contiguous() / 255) - 1 for x in images]
                fmaps_img = self.fnet_img(images)
                corr_computation_frames = CorrComputation(fmaps_img[0], fmaps_img[1], num_levels_per_target=self.img_corr_params['levels'])
                if context_input is not None:
                    context_input = torch.cat((context_input, images[0]), dim=-3)
                else:
                    context_input = images[0]
        assert context_input is not None

        with CudaTimer(current_device, 'cnet'):
            cnet = self.cnet(context_input)
            net, inp = torch.split(cnet, [hdim, cdim], dim=1)
            net = torch.tanh(net)   # GRU 初始隐藏状态 / GRU initial hidden state
            inp = torch.relu(inp)   # 上下文特征（迭代中保持不变）/ context features (static across iterations)

        # (batch, 2, ht, wd), ...
        coords0, bezier = self.initialize_flow(context_input)

        if flow_init is not None:
            bezier.delta_update_params(flow_init.get_params())

        # ── 迭代更新循环 / Iterative Update Loop ──
        bezier_up_predictions = []
        dt = 1/(self.nbins_context - 1)  # 每步时间增量 / time step
        # 例: nbins_context=41 → dt=0.025, target_indices=[8,16,24,32,40]
        # → lookup_times = [0.2, 0.4, 0.6, 0.8, 1.0]

        with CudaTimer(current_device, 'corr computation'):
            corr_block = CorrBlockParallelMultiTarget(
                corr_computation_events=corr_computation_events,
                corr_computation_frames=corr_computation_frames)
        with CudaTimer(current_device, 'all iters'):
            for itr in range(iters):
                # 原文发现: 断开贝塞尔梯度反而降低 5% DSEC 验证 EPE (与原始 RAFT 相反)
                # NOTE: original RAFT detaches the flow (bezier) here from the graph.
                # Our experiments with bezier curves indicate that detaching is
                # lowering the validation EPE by up to 5% on DSEC.
                with CudaTimer(current_device, '1 iter'):
                    if self.detach_bezier:
                        bezier.detach_()

                    # ── 步 1: 计算多时刻查找时间戳 / Step 1: multi-timestamp lookup times ──
                    lookup_timestamps = list()
                    if corr_computation_events is not None:
                        for tindex in self.ev_corr_target_indices:
                            # 0 < time <= 1
                            time = dt*tindex
                            lookup_timestamps.append(time)
                    if corr_computation_frames is not None:
                        lookup_timestamps.append(1)

                    # ── 步 2: 贝塞尔曲线 → 多时刻光流 / Step 2: Bezier → multi-t flows ──
                    with CudaTimer(current_device, 'get_flow (per iter)'):
                        flows = bezier.get_flow_from_reference(time=lookup_timestamps)
                        coords1 = coords0 + flows  # 目标坐标 = 参考坐标 + 光流

                    # ── 步 3: 多目标相关体查找 / Step 3: multi-target correlation lookup ──
                    with CudaTimer(current_device, 'corr lookup (per iter)'):
                        corr_total = corr_block(coords1)

                    # ── 步 4: GRU 更新 / Step 4: update block (motion encoder + GRU + Bezier head) ──
                    with CudaTimer(current_device, 'update (per iter)'):
                        bezier_params = bezier.get_params()
                        net, up_mask, delta_bezier = self.update_block(net, inp, corr_total, bezier_params)

                    # ── 步 5: 参数更新 / Step 5: bezier parameter update ──
                    bezier.delta_update_params(delta_bezier=delta_bezier)

                    # ── 步 6: 8x 上采样保存 / Step 6: upsample + save ──
                    if not test_mode or itr == iters - 1:
                        bezier_up = bezier.create_upsampled(up_mask)
                        bezier_up_predictions.append(bezier_up)

        if test_mode:
            return bezier, bezier_up

        return bezier_up_predictions
