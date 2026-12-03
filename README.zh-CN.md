# 强风与气动不确定性下的复合翼 VTOL 权限门控残差控制分配

**Authority-Gated Residual Control Allocation for Mode-Switch-Free Quadplane VTOL Flight Under Wind and Aerodynamic Uncertainty**

<p align="center">
  <a href="https://github.com/PaoShou-China/aerospace-rl-benchmark"><img src="https://img.shields.io/badge/上游基准-AerospaceRL-00549d?style=flat-square" alt="AerospaceRL"></a>
  <img src="https://img.shields.io/badge/任务-Quadplane--VTOL-0ea5e9?style=flat-square" alt="Quadplane-VTOL">
  <img src="https://img.shields.io/badge/目标期刊-IEEE%20TAES-163A5F?style=flat-square" alt="IEEE TAES">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-CUDA-ee4c2c?style=flat-square" alt="PyTorch CUDA">
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#仓库结构">仓库结构</a> ·
  <a href="experiments/PERFORMANCE_AND_BUGFIX_NOTES.md">加速与避坑指南</a> ·
  <a href="#aerospacerl-系列论文仓库">系列论文</a>
</p>

---

## 项目简介

本仓库包含基于 [AerospaceRL](https://github.com/PaoShou-China/aerospace-rl-benchmark) 开展的 **无显式模式切换复合翼 VTOL 全包线控制分配** 实验代码、训练/评测脚本与实验结果，解决悬停-过渡-巡航区间内多旋翼与气动面权威度连续迁移及强风/气动不确定性下的鲁棒飞行问题。

- **作者单位：** 陈东和、龚钰轩、程林（通信作者）、龚胜平、吴迪 — 北京航空航天大学宇航学院。
- **上游基准平台：** [PaoShou-China/aerospace-rl-benchmark](https://github.com/PaoShou-China/aerospace-rl-benchmark)（任务 ID：`quadplane`）。所有实验严格遵守原始基准动力学、观测/动作接口与成功判据，不做私自修改。

## 快速开始

```bash
# 1. Install upstream AerospaceRL benchmark
git clone https://github.com/PaoShou-China/aerospace-rl-benchmark.git
cd aerospace-rl-benchmark && pip install -r requirements.txt && cd ..

# 2. Clone this paper repository
git clone https://github.com/PaoShou-China/aerospacerl-quadplane-vtol.git
cd aerospacerl-quadplane-vtol

# 3. Verify allocator / run training & E1-E6 evaluation
python experiments/scripts/verify_allocator.py
python experiments/scripts/run_train_all.py
python experiments/scripts/run_eval_e1_e6.py

```

> **单卡提速与关键避坑指南：** 详见 [experiments/PERFORMANCE_AND_BUGFIX_NOTES.md](experiments/PERFORMANCE_AND_BUGFIX_NOTES.md)（包含 Genesis 刚体任务 `performance=True` CUDA Graph ~6× 提速、`env.step()` 原地覆写观测 `.clone()` 防坑、`true_done` 超时截断掩码及 `BC-Stable` 稳定微调要点）。

## 仓库结构

```text
aerospacerl-quadplane-vtol/
└── experiments/       # 本文方法实现、训练/评测脚本、配置、实测产物与工程加速避坑笔记
```

## AerospaceRL 系列论文仓库

| 仓库 | 研究内容 | 目标刊物 / 定位 |
|---|---|---|
| [PaoShou-China/aerospace-rl-benchmark](https://github.com/PaoShou-China/aerospace-rl-benchmark) | 10 任务 GPU 并行航空航天控制统一基准平台 | 基准总平台（ICML） |
| [PaoShou-China/aerospacerl-rocket-landing](https://github.com/PaoShou-China/aerospacerl-rocket-landing) | 不可观测风切变与三维湍流下的可回收火箭垂直着陆 | IEEE TAES |
| [PaoShou-China/aerospacerl-missile-intercept](https://github.com/PaoShou-China/aerospacerl-missile-intercept) | 雷达罩误差、寻的头滞后与角速率饱和下的 6-DoF 制导控制一体化 | IEEE TAES |
| [PaoShou-China/aerospacerl-quadplane-vtol](https://github.com/PaoShou-China/aerospacerl-quadplane-vtol) | 强风与气动不确定性下的无模式切换复合翼 VTOL 控制分配 | IEEE TAES |
| [PaoShou-China/aerospacerl-quadx-track](https://github.com/PaoShou-China/aerospacerl-quadx-track) | 实体遮挡与部分可观测下的无人机信念感知主动目标跟踪 | IEEE TAES |

