"""Unified 5-seed remote GPU trainer for E2 (Main Comparison) & E3 (Ablations).

Trains all learning methods under identical environment, reward, observation
contract, and interaction budget (500 updates x 1024 envs x 64 steps = 32.77M).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

_EXP = Path(__file__).resolve().parents[1]
_REPO_CANDIDATES = [
    Path(os.environ["AEROSPACE_BENCH_REPO"]) if "AEROSPACE_BENCH_REPO" in os.environ else None,
    Path("/root/autodl-tmp/aerospace-rl-benchmark"),
    Path("/home/ubuntu/AerospaceRLBenchmark/aerospace-rl-benchmark"),
    _EXP.parents[2] / "aerospace-rl-benchmark",
]
_REPO = next((p for p in _REPO_CANDIDATES if p is not None and p.exists()), _REPO_CANDIDATES[1])
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_EXP))

from algorithms.train_utils import run_training
from environments.vtol.env import QuadplaneWaypointsEnv
from algorithms.baselines.variants_quadplane import QuadplaneSE3PusherBaseline
from aeroalloc.wrapper import make_env_wrapper

# Unify BC teacher with the strong evaluated classical baseline (matches train_quadplane.py)
QuadplaneWaypointsEnv.conventional_controller = QuadplaneSE3PusherBaseline

E2_ENV_KWARGS = dict(
    steady_wind=None,
    dryden=0.3,
    severity="moderate",
    aero="realistic",
    domain_randomize=True,
)

BC_CFG = dict(steps=None, epochs=100, batch_size=8192, lr=1e-3, fit_critic=True)

METHOD_REGISTRY = {
    "ppo_scratch": dict(exp_id="EXP-002", wrapper=None, bc=None),
    "bc_ppo": dict(exp_id="EXP-002", wrapper=None, bc=BC_CFG),
    "residual_ppo": dict(exp_id="EXP-002", wrapper="residual_ppo", bc=None),
    "aeroalloc_rl": dict(exp_id="EXP-002", wrapper="aeroalloc_rl", bc=None),
    "ablation_no_gate": dict(exp_id="EXP-003", wrapper="ablation_no_gate", bc=None),
    "ablation_no_hist": dict(exp_id="EXP-003", wrapper="ablation_no_hist", bc=None),
    "ablation_se3_base": dict(exp_id="EXP-003", wrapper="ablation_se3_base", bc=None),
}


def train_one(method, seed, num_envs=1024, updates=500):
    spec = METHOD_REGISTRY[method]
    out_dir = _EXP / "results" / spec["exp_id"] / f"{method}_seed{seed}"
    ckpt = out_dir / "checkpoint.pt"
    run_json = out_dir / "run.json"
    if ckpt.exists() and run_json.exists():
        print(f"[SKIP] {method} seed={seed} already complete at {out_dir}", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    wrapper_fn = make_env_wrapper(spec["wrapper"]) if spec["wrapper"] is not None else None
    t0 = time.time()
    print(f"[START] {method} seed={seed} updates={updates} num_envs={num_envs}", flush=True)
    run_training(
        task="quadplane",
        env_cls=QuadplaneWaypointsEnv,
        num_envs=num_envs,
        updates=updates,
        seed=seed,
        backend="gpu",
        resume=False,
        clean=True,
        out_dir=str(out_dir),
        algo="ppo",
        lr_schedule="fixed",
        learning_rate=3e-4,
        num_steps_per_env=64,
        num_learning_epochs=10,
        entropy_coef=0.0,
        value_loss_coef=0.5,
        env_kwargs=dict(E2_ENV_KWARGS),
        bc_warmstart=dict(spec["bc"]) if spec["bc"] is not None else None,
        env_wrapper=wrapper_fn,
        experiment_meta=dict(
            project="QUADPLANE-VTOL-TAES-2026",
            exp_id=spec["exp_id"],
            method=method,
            seed=seed,
        ),
    )
    dt = time.time() - t0
    print(f"[DONE] {method} seed={seed} in {dt:.1f}s -> {out_dir}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--methods",
        default="aeroalloc_rl,residual_ppo,ppo_scratch,bc_ppo,ablation_no_gate,ablation_no_hist,ablation_se3_base",
    )
    p.add_argument("--seeds", default="7,13,21,42,101")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--updates", type=int, default=500)
    args = p.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    for method in methods:
        if method not in METHOD_REGISTRY:
            raise ValueError(f"Unknown method: {method}")
        for seed in seeds:
            train_one(method, seed, num_envs=args.num_envs, updates=args.updates)
    print("ALL_TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
