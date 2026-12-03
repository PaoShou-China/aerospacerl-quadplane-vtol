# Authority-Gated Residual Control Allocation for Mode-Switch-Free Quadplane VTOL Flight Under Wind and Aerodynamic Uncertainty

<p align="center">
  <a href="https://github.com/PaoShou-China/aerospace-rl-benchmark"><img src="https://img.shields.io/badge/Upstream-AerospaceRL-00549d?style=flat-square" alt="AerospaceRL"></a>
  <img src="https://img.shields.io/badge/Task-Quadplane--VTOL-0ea5e9?style=flat-square" alt="Quadplane-VTOL">
  <img src="https://img.shields.io/badge/Target-IEEE%20TAES-163A5F?style=flat-square" alt="IEEE TAES">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-CUDA-ee4c2c?style=flat-square" alt="PyTorch CUDA">
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#repository-structure">Structure</a> ·
  <a href="experiments/PERFORMANCE_AND_BUGFIX_NOTES.md">Acceleration &amp; Engineering Notes</a> ·
  <a href="#aerospacerl-paper-series">Paper Series</a>
</p>

---

## Overview

This repository contains the experiment code, training/evaluation scripts, and benchmark results for **mode-switch-free quadplane VTOL control allocation** across hover, transition, and cruise under wind gusts and aerodynamic uncertainty, built on top of [AerospaceRL](https://github.com/PaoShou-China/aerospace-rl-benchmark).

- **Authors:** Donghe Chen, Yuxuan Gong, Lin Cheng (Corresponding Author), Shengping Gong, Di Wu — School of Astronautics, Beihang University.
- **Upstream Benchmark:** [PaoShou-China/aerospace-rl-benchmark](https://github.com/PaoShou-China/aerospace-rl-benchmark) (task id: `quadplane`). Original task dynamics, observation/action contracts, and success criteria are preserved untouched.

## Quick Start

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

> **Single-GPU Acceleration & Correctness:** See [experiments/PERFORMANCE_AND_BUGFIX_NOTES.md](experiments/PERFORMANCE_AND_BUGFIX_NOTES.md) for CUDA Graph `performance=True` acceleration (~6x speedup on Genesis rigid-body tasks), in-place `obs.clone()` safety, `true_done` timeout-bootstrapping masks, and `BC-Stable` guidelines.

## Repository Structure

```text
aerospacerl-quadplane-vtol/
└── experiments/       # Task-specific methods, training/evaluation scripts, configs, results, engineering notes
```

## AerospaceRL Paper Series

| Repository | Scope | Venue / Status |
|---|---|---|
| [PaoShou-China/aerospace-rl-benchmark](https://github.com/PaoShou-China/aerospace-rl-benchmark) | 10-task GPU-parallel aerospace control benchmark suite | Benchmark Suite (ICML) |
| [PaoShou-China/aerospacerl-rocket-landing](https://github.com/PaoShou-China/aerospacerl-rocket-landing) | Reusable rocket vertical landing under unmeasured wind shear & turbulence | IEEE TAES |
| [PaoShou-China/aerospacerl-missile-intercept](https://github.com/PaoShou-China/aerospacerl-missile-intercept) | 6-DoF integrated guidance and control with seeker lag & saturation | IEEE TAES |
| [PaoShou-China/aerospacerl-quadplane-vtol](https://github.com/PaoShou-China/aerospacerl-quadplane-vtol) | Mode-switch-free quadplane VTOL residual control allocation | IEEE TAES |
| [PaoShou-China/aerospacerl-quadx-track](https://github.com/PaoShou-China/aerospacerl-quadx-track) | Belief-aware active target tracking under occlusions | IEEE TAES |

