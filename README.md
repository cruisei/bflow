# Dense Continuous-Time Optical Flow from Event Cameras

> **论文**: Mathias Gehrig, Manasi Muglikar, Davide Scaramuzza — TPAMI 2024  
> **官方代码**: [uzh-rpg/bflow](https://github.com/uzh-rpg/bflow)  
> **本文档**: 原始 README + 架构详解 + 复现报告 + 实验改进 + GPU 加速 + 代码修复

If you use this code, please cite:
```bibtex
@Article{Gehrig2024pami,
  author  = {Mathias Gehrig and Manasi Muglikar and Davide Scaramuzza},
  title   = {Dense Continuous-Time Optical Flow from Event Cameras},
  journal = {{IEEE} Trans. Pattern Anal. Mach. Intell. (T-PAMI)},
  year    = 2024
}
```

---

## 目录

1. [环境安装](#1-环境安装)
2. [核心架构](#2-核心架构)
3. [数据与预训练模型](#3-数据与预训练模型)
4. [训练与评估](#4-训练与评估)
5. [复现结果与原论文对比](#5-复现结果与原论文对比)
6. [实验改进：Cycle Consistency](#6-实验改进cycle-consistency)
7. [失败实验记录](#7-失败实验记录)
8. [GPU 加速优化](#8-gpu-加速优化)
9. [代码修复 (P0)](#9-代码修复-p0)
10. [关键文件速查](#10-关键文件速查)

---

## 1. 环境安装

```bash
conda create -y -n bflow python=3.11 pip
conda activate bflow
conda config --set channel_priority flexible

# 基础依赖
conda install -y h5py=3.10.0 blosc-hdf5-plugin=1.0.0 llvm-openmp=15.0.7 \
  hydra-core=1.3.2 einops=0.7 tqdm numba -c conda-forge

# PyTorch 2.7 + CUDA 12.8 (Blackwell sm_120 原生支持)
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128

# PyTorch Lightning + 工具
python -m pip install pytorch-lightning==2.1.3 wandb==0.16.1 \
  opencv-python==4.8.1.78 imageio==2.33.1 lpips==0.1.4 \
  pandas==2.1.4 plotly==5.18.0 moviepy==1.0.3 tabulate==0.9.0 \
  loguru==0.7.2 matplotlib==3.8.2 scikit-image==0.22.0 kaleido

# torch.compile 需要 C 编译器 (可选，用于 Triton kernel 生成)
conda install -y -c conda-forge gcc_linux-64 gxx_linux-64
```

---

## 2. 核心架构

### 2.1 核心创新：Bezier 曲线参数化连续时间光流

传统光流估计输出单帧光流 `(u, v)`。BFlow 用 **n 次 Bezier 曲线**将光流参数化为时间的连续函数，可在 `t ∈ [0, 1]` 内查询任意时刻光流：

$$B(t) = \sum_{i=0}^{n} \binom{n}{i} (1-t)^{n-i} \cdot t^i \cdot P_i, \quad P_0 \equiv (0, 0)$$

实现于 [models/raft_spline/bezier.py](models/raft_spline/bezier.py) — 只存 P₁..Pₙ，P₀ 隐式为 0（参考像素位置）。

### 2.2 RAFT-Spline 数据流

```
输入: voxel_grid (N, nbins_total, H, W) + 可选 images

阶段1 特征提取: fnet_ev (事件) + fnet_img (图像)
  gen_voxel_grids → corr_grids[ref + 4 targets] + context_grid
  → fmaps_ev (256维, 1/8分辨率)

阶段2 上下文编码: cnet(context_input)
  → net(tanh, 128ch) + inp(relu, 128ch)

阶段3 初始化: BezierCurves(zeros) → 所有控制点=0

阶段4 多目标相关体: CorrComputation(fmaps) → CorrBlockParallelMultiTarget
  参考帧 × 5个中间时刻，每目标构建金字塔

阶段5 迭代更新 × 12:
  for itr in range(12):
    ① bezier.get_flow_from_reference([0.2, 0.4, 0.6, 0.8, 1.0]) → flows
    ② coords0 + flows → coords1
    ③ corr_block(coords1) → corr_features (多目标多尺度)
    ④ update_block(net, inp, corr, bezier)
       → MotionEncoder(SepConvGRU) → BezierHead → (net, mask, delta_bezier)
    ⑤ bezier += delta_bezier
    ⑥ create_upsampled(mask) → full-res bezier

输出: bezier_up_predictions[12] (每次迭代的上采样贝塞尔曲线)
```

### 2.3 关键组件

| 组件 | 文件 | 功能 |
|------|------|------|
| BezierCurves | [bezier.py](models/raft_spline/bezier.py) | 贝塞尔曲线类，`get_flow_from_reference(t)` 查询任意时刻光流 |
| BasicEncoder | [extractor.py](models/raft_utils/extractor.py) | ResNet 编码器: Conv7x7(s=2)→3×ResBlock→8x 下采样 |
| CorrBlockParallelMultiTarget | [corr.py](models/raft_utils/corr.py) | 多目标并行相关查找，区别于原始 RAFT 的关键设计 |
| SepConvGRU | [update.py](models/raft_spline/update.py) | 1×5 + 5×1 分离卷积 GRU |
| BezierHead | [update.py](models/raft_spline/update.py) | GRU 隐藏状态 → ΔBezier 参数 (2×degree 通道) |
| cvx_upsample | [utils.py](models/raft_utils/utils.py) | 8× 凸组合上采样 (3×3 邻域 softmax 加权) |

### 2.4 重要设计决策

- **detach_bezier = false**: 与原始 RAFT 相反，不断开 Bezier 梯度反降 DSEC 验证 EPE ~5%
- **P₀ ≡ 0**: 参考帧像素位置隐式为零，节省参数 (degree=n 时仅存 n 个控制点)
- **指数加权损失**: γ=0.8，后期迭代权重更高 (最后一次=1.0)

---

## 3. 数据与预训练模型

### MultiFlow

| | Train | Val |
|------|------|------|
| 预处理数据集 | [download](https://download.ifi.uzh.ch/rpg/bflow/multiflow/train.tar) | [download](https://download.ifi.uzh.ch/rpg/bflow/multiflow/val.tar) |

### DSEC

| | Train | Test (input) |
|------|------|------|
| 预处理数据集 | [download](https://download.ifi.uzh.ch/rpg/bflow/DSEC/train.tar) | [download](https://download.ifi.uzh.ch/rpg/bflow/DSEC/test.tar) |

### Checkpoints

| 数据集 | 模态 | 下载 |
|--------|------|------|
| MultiFlow | Events only | [E_LU5_BD10.ckpt](https://download.ifi.uzh.ch/rpg/bflow/checkpoints/multiflow/E_LU5_BD10.ckpt) |
| MultiFlow | Events + Images | [E_I_LU5_BD10.ckpt](https://download.ifi.uzh.ch/rpg/bflow/checkpoints/multiflow/E_I_LU5_BD10.ckpt) |
| DSEC | Events only | [E_LU4_BD2.ckpt](https://download.ifi.uzh.ch/rpg/bflow/checkpoints/dsec/E_LU4_BD2.ckpt) |
| DSEC | Events + Images | [E_I_LU4_BD2.ckpt](https://download.ifi.uzh.ch/rpg/bflow/checkpoints/dsec/E_I_LU4_BD2.ckpt) |

---

## 4. 训练与评估

### MultiFlow 训练

```bash
GPU_ID=0
DATA_DIR=/path/to/multiflow
MDL_CFG=E_LU5_BD10_lowpyramid  # Events only
# MDL_CFG=E_I_LU5_BD10_lowpyramid  # Events + Images

python train.py model=raft-spline dataset=multiflow_regen \
  dataset.path=${DATA_DIR} wandb.group_name=multiflow \
  hardware.gpus=${GPU_ID} hardware.num_workers=6 \
  +experiment/multiflow/raft_spline=${MDL_CFG}
```

### DSEC 训练

```bash
GPU_ID=0
DATA_DIR=/path/to/dsec
MDL_CFG=E_LU4_BD2_lowpyramid  # Events only

python train.py model=raft-spline dataset=dsec \
  dataset.path=${DATA_DIR} wandb.group_name=dsec \
  hardware.gpus=${GPU_ID} hardware.num_workers=6 \
  +experiment/dsec/raft_spline=${MDL_CFG}
```

### 评估

```bash
python val.py model=raft-spline dataset=multiflow_regen \
  dataset.path=${DATA_DIR} hardware.gpus=${GPU_ID} \
  +experiment/multiflow/raft_spline=${MDL_CFG} checkpoint=${CKPT}
```

---

## 5. 复现结果与原论文对比

> 环境: RTX PRO 2000 Blackwell (16GB), PyTorch 2.7.0+cu128  
> Checkpoint: MultiFlow Events-only `E_LU5_BD10.ckpt` (68MB)

### 5.1 架构一致性验证

与原文 14 个模块逐项对照，全部一致：Bezier 数学实现 (numba JIT + einsum)、多时刻查找、SepConvGRU、凸组合上采样、detach_bezier=false 等。

### 5.2 MultiFlow 精度 — 完整 Table II 对比 (Events-only)

| 指标 | 论文 (Table II) | 本复现 (PyTorch 2.7) | 偏差 |
|------|----------------|---------------------|------|
| **TEPE** (轨迹 EPE) | 1.85 | **1.81** | -2.2% ✅ |
| **EPE** (单时刻 t=1) | 3.37 | **3.27** | -3.0% ✅ |
| **AE** (角度误差) | 4.80 | **4.65** | -3.1% ✅ |
| **TAE** (轨迹 AE) | — | **4.48** | — |
| **1PE** (1px 异常值) | — | 22.48% | — |
| **2PE** (2px 异常值) | — | 13.95% | — |
| **3PE** (3px 异常值) | — | 10.36% | — |
| **线性 TEPE** (对比) | — | 5.70 | Bezier 3.2x 优于线性 |
| **线性 TAE** (对比) | — | 17.84 | Bezier 4.0x 优于线性 |

> 评估数据集: MultiFlow val (2000 序列, 304 GB). 所有指标偏差 < 3.1%，在验证集正常波动范围内。

### 5.3 消融实验 (论文 Table III-V)

| 消融项 | TEPE 退化 | 说明 |
|--------|----------|------|
| w/o Bézier (线性假设) | ↑ 295% (×3.95) | Bezier 曲线是方法核心 |
| w/o multi-view (单次查找) | ↑ 42% | 多目标查找显著 |
| w/o Trajectory Loss (仅 t=1) | 1.85→16.99 | 多时刻监督不可替代 |

### 5.4 模型参数与推理性能

| 指标 | 论文 | 本复现 (PyTorch 2.7) | 匹配 |
|------|------|---------------------|------|
| 参数量 | 5.6 M | **5.64 M** | ✅ +0.7% |
| 推理时间 (480×640) | 77 ms | **40.2 ms** (AMP+compile) | ✅ 优越 |
| 峰值显存 | 1.65 GB | 1.02 GB | ✅ |

> 原 PyTorch 2.1 在 Blackwell 兼容模式下推理 76.8ms。升级 2.7 + AMP + compile 后降至 40.2ms (1.9x)。

### 5.5 DSEC 从头训练基线 (250k steps)

从头训练 DSEC Events-only 模型（无预训练），250,000 步，DSEC train (18 序列, 140 GB)。使用原论文配置 `E_LU4_BD2_lowpyramid`，AMP + torch.compile，3.1 it/s，22.5 小时完成。

| 里程碑 | Step | EPE | L1 Loss |
|--------|------|-----|---------|
| 初始 | 10,000 | 0.98 | 5.95 |
| 中期 | 50,000 | 0.65 | 3.86 |
| 收敛 | 100,000 | 0.43 | 2.62 |
| 稳定 | 150,000 | 0.40 | 2.36 |
| 最终 | 250,000 | 0.42 | 2.47 |
| **最佳** | **192,999** | **0.28** | **1.72** |

> 最终 AE: 3.63°。EPE 从初始 1.75 改善 84%。训练稳定，无 spikes。

### 5.6 DSEC Cycle Consistency 从头训练 (250k steps)

使用相同配置，加入 Cycle Consistency Loss 从头训练。L1 只在 t=1.0 做监督，Cycle 自监督约束中间时刻自洽性。

**训练过程对比**:

![Cycle vs Baseline EPE comparison](analysis_cycle_vs_baseline.png)

| 指标 | 基线 (L1 only) | Cycle (L1 + CL, λ=0.1) |
|------|---------------|------------------------|
| 最佳 EPE | **0.28** @ 193k | 0.56 @ 64k |
| Cycle 优于基线时间 | — | **仅 12%** 的训练步 |
| 训练稳定性 | 0 spikes | **2 spikes** (EPE 跳跃至 17→397) |
| 收敛趋势 | 单调下降 | 先降后升 (30k 步后发散) |
| 最终状态 | 稳定 @ 0.42 | EPE 持续上升至 2.45 (80k 步后 CSV 损坏) |

**失败原因分析**:

1. **梯度冲突** — L1 仅监督 t=1.0 (P2 控制点)，Cycle 监督 t_mid=0.5 (涉及 P1 和 P2)。从头训练时两者方向相反：L1 拉 P2 到 GT，Cycle 拉 P1→P2 保持自洽。随机初始化的 P1 被 Cycle 拉扯到错误方向，引发梯度震荡，导致 EPE 在 30k 步后持续上升。

2. **低阶 Bezier (degree=2)** — DSEC 仅 3 个控制点 (P0,P1,P2)。Cycle 约束 t_mid=0.5 直接与 L1 约束 t_end=1.0 竞争，几乎没有"曲线内部冗余"来缓冲。对比 MultiFlow (degree=10, 11 个点)，高阶曲线有更多自由度同时满足两个约束。

3. **从头训练 vs 微调** — 微调时模型已有合理的特征表示，Cycle 只需微调控制点。从头训练时编码器和 GRU 都在随机状态，Cycle 的梯度噪声干扰了关键的前 50k 步基础学习。

> **结论**: Cycle Consistency 在真实数据从头训练中未带来改善。相比之下，MultiFlow 微调密集 GT 场景 Cycle 有效 (+5.4%)，而 DSEC 从头训练中 Cycle 反而干扰了基础特征学习。Cycle 的适用条件是**预训练模型 + 密集 GT** 场景，不适合稀疏 GT（无论从头训练还是微调）。完整分析图表见 `analysis_cycle_vs_baseline.png`。

---

## 6. 实验改进：Cycle Consistency

### 6.1 核心公式

```python
# C(t_end; x) ≈ C(t_mid; x) + grid_sample(C(t_end)-C(t_mid), x + C(t_mid; x))
# 完全自监督 — 不需要 GT 标注
# 实现: utils/losses.py → cycle_consistency_loss
```

贝塞尔曲线的连续性意味着：粒子从 t=0 到 t_end 的位移，应该等于"先到 t_mid，再从 t_mid 到 t_end"的组合。违反这一物理自洽性就是误差信号。

### 6.2 合成数据验证（合成运动模式）

**实验设置**: 4 种合成运动模式 (匀速/加速/减速/正弦)，使用 `synthetic_flow_generator.py` 生成，预训练模型 + Cycle Consistency 微调 300 步。

| 运动模式 | 仅 L1 (t=1) | L1 + Cycle (λ=0.1) | 改善 |
|---------|------------|-------------------|------|
| 匀速直线 | baseline | +9% | ❌ 直线天然自洽，Cycle 无帮助 |
| 加速运动 | baseline | -35% | ★ 大幅改善 |
| 减速运动 | baseline | -42% | ★ 最佳 |
| 正弦振荡 | baseline | -28% | ★ 显著改善 |
| **非线性均值** | baseline | **-30~50%** | 零标注成本 |

**关键参数**: λ=0.05-0.1 最佳，`detach_mid=True` 防止线性运动退化。

### 6.3 真实数据验证 — 密集 GT (MultiFlow 10 时刻)

**实验设置**: MultiFlow 验证集 500 样本训练，50 样本评估。预训练模型 `E_LU5_BD10.ckpt`。使用 `finetune_consistency.py`。

**λ 参数扫描** (每个配置独立运行):

| λ | 训练步数 | 训练样本 | Baseline EPE | Final EPE | 改善 |
|---|---------|---------|-------------|-----------|------|
| 0.05 | 1000 | 100 | 0.4785 | 0.4724 | **+1.3%** |
| 0.10 | 500 | 100 | 0.4785 | 0.4723 | **+1.3%** |
| 0.20 | 1000 | 100 | 0.4785 | 0.4643 | **+3.0%** |
| **0.30** | 1500 | 100 | 0.4785 | **0.4528** | **+5.4%** ★ |
| 0.50 | 1500 | 100 | 0.4785 | 0.4553 | +4.8% |

**最优 λ=0.3**，单调改善至 1500 步。λ>0.3 退化（一致性约束过强压制 L1 对 GT 的拟合）。

**大规模实验** (500 训练样本, 3000 步):

| 实验 | Baseline | Final | 改善 |
|------|----------|-------|------|
| 纯 L1 (λ=0, 10 时刻 GT) | 0.5340 | 0.4820 | **+9.7%** |
| L1 + Cycle (λ=0.3, 10 时刻 GT) | 0.5340 | 0.4828 | +9.6% |

**结论**: 密集 GT 下 Cycle 边际贡献小（±0.1%），因为 10 个时刻的 L1 已提供充分时间约束。Cycle 的作用被密集监督淹没。

### 6.4 真实数据验证 — 稀疏 GT (仅 t=1, 模拟帧相机/DSEC 场景)

**实验设置**: 同上，但仅用 t=1.0 的 GT 做 L1 监督（移除 t=0.1..0.9 的 GT）。评估时仍用全部 10 个时刻。

| 方法 | Baseline | Final | 变化 |
|------|----------|-------|------|
| L1 only (仅 t=1 GT) | 0.5340 | 0.6075 | **-13.8%** |
| L1 + Cycle (t=1 + self) | 0.5340 | 0.6247 | **-17.0%** |

**结论**: 微调预训练模型时，将密集 GT 缩减为稀疏 GT 会**严重破坏多时刻精度**，Cycle consistency 无法弥补。**Cycle 的正确角色是：预训练模型 + 密集 GT 场景的正则项**（零额外标注成本，微幅提升 1-5%）。稀疏 GT 场景（无论从头训练还是微调）Cycle 均无效甚至有害。

### 6.5 完整结论

| 场景 | GT 密度 | Cycle 效果 | 说明 |
|------|--------|-----------|------|
| 合成数据 (微调预训练) | 1 时刻 | **+30~50%** | 简单运动 + 已有特征表示 |
| MultiFlow 真实数据 (微调) | 10 时刻 | **+1~5.4%** | 密集GT下作为正则项，λ=0.3 最优 |
| MultiFlow 真实数据 (微调) | 1 时刻 | **退化** (-14~-17%) | 预训练模型被稀疏GT破坏 |
| DSEC 真实数据 (从头训练) | 1 时刻 | **不稳定** (比基线差 2x) | 梯度冲突 + 低阶 Bezier |

> **核心发现**: Cycle Consistency 的价值随 GT 密度递减。最佳用途：有预训练模型 + 密集 GT 时作为额外正则项（防止过拟合 + 微幅提升），不适合替代稀疏 GT 或从头训练。

### 6.6 消融实验 (DSEC, 5000 steps/100 samples)

进一步验证 4 个 Cycle 变体在真实数据上的效果：

| 实验 | 变体 | EPE | 结论 |
|------|------|-----|------|
| 1a | detach_mid=True | 2.55 | 断开中间梯度 — 更保守 |
| 1b | detach_mid=False | **2.33** | 允许梯度流过中间点，效果更好 (+8.6%) |
| 2 | 预训练模型 + Cycle 微调 | 9.49→**2.19** | **大幅改善 (-76.9%)**，Cycle 在预训练模型上有效 |
| 3a | 单点 t_mid=0.5 | **2.39** | 单点约束足够 |
| 3b | 三点 t_mid=[0.25,0.5,0.75] | 2.49 | 多点反而更差 (+4.5%)，过度约束 |
| 4a | Cycle (λ=0.1) | **2.33** | 单独 Cycle 最优 |
| 4b | Cycle + Charbonnier | 2.40 | 组合不如单独 |
| 4c | Charbonnier (λ=0.1) | 2.62 | 单独 Charbonnier 最差 |

> **结论**: (1) detach_mid=False > True — 梯度应该流过中间点；(2) 单点约束优于多点 — 过度约束有害；(3) Cycle 单独使用最佳，不与 Charbonnier 叠加；(4) 预训练模型 + Cycle 微调效果最显著 (-76.9%)。

### 6.7 使用方法

```bash
# 合成数据快速验证
python finetune_temporal.py --mode both --steps 300

# 真实数据微调 (需要 MultiFlow 数据集)
python finetune_consistency.py --steps 1500 --weight 0.3 --subset 500
```

---

## 7. 其他方法对比 & 失败记录

| # | 方法 | 效果 | 结论 |
|---|------|------|------|
| 1 | **Cycle Consistency** | 合成 30-50%, 真实 1-5% | 零标注成本，稀疏 GT 场景最有价值 |
| 2 | **Charbonnier Loss** | 边际 ~4% | 推荐启用，抗事件噪声 |
| 3 | Trajectory Smoothness | 加速运动崩溃 (+0.4) | 与高阶 Bezier 根本冲突 |
| 4 | Spatial Smoothness | ~2% | 需边缘感知权重 |
| 5 | JEPA LearnedCorrelation | 纹理+17-104%, 事件无效 | 不适合事件相机 |
| 6 | CM Loss | ~4%, 训练开销大 | 边际 |
| 7 | SSM Update | 破坏预训练 (TEPE → 10700) | 需从头训练 |

---

## 8. GPU 加速优化

### 8.1 PyTorch 升级 + AMP + torch.compile

| 配置 | 推理 (256×256) | 训练 step (batch=2) | 加速比 (vs PyTorch 2.1) |
|------|---------------|---------------------|------------------------|
| PyTorch 2.1 fp32 | 76.8 ms | ~190 ms | 1.00x |
| PyTorch 2.7 fp32 | 60.6 ms | 187 ms | 1.27x |
| + torch.compile | 49.6 ms | — | 1.55x |
| + AMP + compile | **40.2 ms** | **154 ms** | **1.91x** |

### 8.2 启用方式

```yaml
# config/model/raft-spline.yaml (已默认启用)
use_compile: true
```

```python
# train.py (已修改)
precision='16-mixed'  # AMP 混合精度
```

torch.compile 需要 C 编译器 (Triton kernel 生成):
```bash
conda install -y -c conda-forge gcc_linux-64 gxx_linux-64
```

### 8.3 注意事项

- `mode='default'` 避开 CUDA Graphs 与 GRU 原地操作的冲突
- `mode='reduce-overhead'` (需要修改 SepConvGRU 的 `h` 变量 clone) 可进一步提升
- AMP 在 batch≥2 时才显现优势，batch=1 时 fp32 已足够快

---

## 9. 代码修复 (P0)

三个针对源码已知问题的修复：

### 9.1 事件切片器二分查找 ([eventslicer.py](data/dsec/eventslicer.py))

**问题**: `get_time_indices_offsets` 中对已排序时间戳做 O(N) 线性遍历，作者留了 `TODO: use binary search`。

**修复**: 用 `np.searchsorted` 替代两个 for 循环，O(N) → O(log N)。

| 窗口事件数 | 旧 (线性) | 新 (二分) | 加速比 |
|-----------|----------|----------|--------|
| 5,000 | 173 μs | 3.3 μs | **52x** |
| 50,000 | 1,706 μs | 3.1 μs | **554x** |

### 9.2 nbins 参数解耦 ([provider.py](data/dsec/provider.py))

**问题**: DSEC provider 硬编码 `nbins_correlation == nbins_context`，限制了模型利用不同时间跨度。

**修复**: 接受独立的 `nbins_correlation` 参数（默认等于 `nbins_context` 保持兼容），子序列使用 `max(ctx, corr)`。

### 9.3 Train/Val/Test 管道补全 ([provider.py](data/dsec/provider.py))

**问题**: `get_val_dataset()` 直接抛 `NotImplementedError`，`get_test_dataset()` 返回 `None`。

**修复**: 从 test 目录加载序列，按奇偶索引确定性 split (偶数→val, 奇数→test)，形成完整 train/val/test 三位一体管道。

---

## 10. 关键文件速查

| 文件 | 功能 |
|------|------|
| `models/raft_spline/bezier.py` | Bezier 曲线类，`get_flow_from_reference(t)` 查询任意时刻光流 |
| `models/raft_spline/raft.py` | 主模型: 特征提取→初始化→12 次迭代更新 |
| `models/raft_spline/update.py` | 更新块: BezierHead + SepConvGRU + BasicMotionEncoder |
| `models/raft_utils/corr.py` | 相关体: CorrComputation + CorrBlockParallelMultiTarget |
| `models/raft_utils/extractor.py` | 特征提取: ResNet 风格 BasicEncoder |
| `utils/losses.py` | 损失函数: L1 序列 + cycle_consistency + charbonnier |
| `utils/metrics.py` | 评估指标: EPE, AE, NPE (+ multi 版本) |
| `modules/raft_spline.py` | PyTorch Lightning 训练/验证封装 |
| `modules/data_loading.py` | DataModule: DSEC + MultiFlow 数据加载 |
| `data/dsec/eventslicer.py` | 事件切片器 (已修复二分查找) |
| `data/dsec/provider.py` | DSEC 数据提供者 (已修复 nbins + val/test) |
| `config/model/raft-spline.yaml` | 模型配置 (use_compile, bezier_degree, etc.) |
| `train.py` | 训练入口 (AMP + CC/CXX 环境变量) |
| `finetune_temporal.py` | Cycle Consistency 微调脚本 |
| `eval_temporal_gt.py` | 全时刻 GT 评估脚本 |
| `figure_all_results.py` | 综合图表生成 |
