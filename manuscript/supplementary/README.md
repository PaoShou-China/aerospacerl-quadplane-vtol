# Supplementary Material — AeroAlloc-RL

**Manuscript:** *Authority-Gated Residual Control Allocation for Mode-Switch-Free Quadplane VTOL Flight Under Wind and Aerodynamic Uncertainty*
**Upstream Benchmark Lock:** `https://github.com/PaoShou-China/aerospace-rl-benchmark` (commit `04c98791c9466437fa998279f802797a526f448e`, tag `v1.9-pre-retrain`)

## Contents
- `../../experiments/aeroalloc/allocator.py`: Implementation of M1 (`DynamicPressureControlAllocator`, `dp_alloc_indi`).
- `../../experiments/aeroalloc/wrapper.py`: Implementation of M2 (`AeroAllocWrapper`) and all controlled ablation wrappers (`ablation_no_gate`, `ablation_no_hist`, `ablation_se3_base`, `residual_ppo`).
- `../../experiments/scripts/run_train_all.py`: 5-seed reproducible PPO training script for E2 & E3.
- `../../experiments/scripts/run_eval_e1_e6.py`: Held-out E1–E6 evaluation, OOD sweeps, 40 Hz latency benchmark, and trajectory capture script.
- `../../experiments/analysis/plot_results.py`: Deterministic figure and LaTeX table generator from raw JSON results.
