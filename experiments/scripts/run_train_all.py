"""Unified 5-seed trainer (v2) for E2 (Main Comparison) & E3 (Ablations).

Trains all learning methods under identical environment dynamics, observation
contract, and interaction budget (default: 500 updates x 1024 envs x 64 steps =
32.77M transitions) over 5 seeds ``{7, 13, 21, 42, 77}``, saving every run under
``experiments/results_v2/<EXP-ID>/<method>_seed<seed>/`` with:
  - ``config.json`` (including wrapper/allocator ``version="v2"`` constants)
  - ``manifest.json`` (conforming to ``experiments/manifest.schema.json``)
  - ``checkpoint.pt``
  - ``run.json``
  - ``learning_curve.csv`` (exported directly from TensorBoard event logs)

Never writes to or deletes the archival ``experiments/results/`` directory.
"""

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

_EXP = Path(__file__).resolve().parents[1]
_PAPER_ROOT = _EXP.parent
_REPO_CANDIDATES = [
    Path(os.environ["AEROSPACE_BENCH_REPO"]) if "AEROSPACE_BENCH_REPO" in os.environ else None,
    _EXP.parents[2] / "aerospace-rl-benchmark",
    Path("/root/autodl-tmp/aerospace-rl-benchmark"),
    Path("/home/ubuntu/AerospaceRLBenchmark/aerospace-rl-benchmark"),
]
_REPO = next((p for p in _REPO_CANDIDATES if p is not None and p.exists()), _REPO_CANDIDATES[1])
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
if str(_EXP) not in sys.path:
    sys.path.insert(0, str(_EXP))

import torch
from algorithms.train_utils import run_training
from algorithms.residual.residual_env import zero_init_policy_output
import algorithms.baselines.baselines  # ensure baselines initializes before variants_quadplane
from algorithms.baselines.variants_quadplane import QuadplaneSE3PusherBaseline
from environments.vtol.env import QuadplaneWaypointsEnv
from aeroalloc.allocator import DynamicPressureControlAllocator
from aeroalloc.wrapper import (
    DEFAULT_OCP_REWARD_CFG,
    AeroAllocWrapper,
    make_env_wrapper,
)

# Unify BC teacher with the strong evaluated classical baseline
QuadplaneWaypointsEnv.conventional_controller = QuadplaneSE3PusherBaseline

PROTOCOL_VERSION = "v2.0"
PROJECT_ID = "QUADPLANE-VTOL-TAES-2026"
DEFAULT_SEEDS = (7, 13, 21, 42, 77)
TEST_SEEDS = (2000, 2001, 2002, 2003)

E2_ENV_KWARGS = dict(
    steady_wind=None,
    dryden=0.3,
    severity="moderate",
    aero="realistic",
    domain_randomize=True,
)

BC_CFG = dict(steps=None, epochs=100, batch_size=8192, lr=1e-3, fit_critic=True)

# BC-Stable hyperparameters (critic warmup + decaying KL anchor to frozen BC actor)
BC_STABLE_CFG = dict(
    actor_freeze_updates=15,
    segment_updates=5,
    kl_anchor_coef=0.1,
    kl_anchor_decay_updates=200,
)

SHARED_PPO_CFG = dict(
    lr_schedule="fixed",
    learning_rate=3e-4,
    num_steps_per_env=64,
    num_learning_epochs=10,
    num_mini_batches=4,
    gamma=0.99,
    lam=0.95,
    clip_param=0.2,
    entropy_coef=0.0,
    value_loss_coef=0.5,
    max_grad_norm=1.0,
    distribution="beta",
)

METHOD_REGISTRY = {
    # Unmodified benchmark-reward baselines
    "ppo_scratch": dict(
        exp_id="EXP-002", wrapper=None, use_ocp_reward=False, bc=None, bc_stable=False, zero_init=False
    ),
    "bc_ppo": dict(
        exp_id="EXP-002", wrapper=None, use_ocp_reward=False, bc=BC_CFG, bc_stable=True, zero_init=False
    ),
    "residual_ppo": dict(
        exp_id="EXP-002", wrapper="residual_ppo", use_ocp_reward=False, bc=None, bc_stable=False, zero_init=True
    ),
    # Fair OCP-aligned reward / matched-amplitude / history baselines
    "energy_ppo": dict(
        exp_id="EXP-002", wrapper=None, use_ocp_reward=True, bc=None, bc_stable=False, zero_init=False
    ),
    "matched_residual_ppo": dict(
        exp_id="EXP-002", wrapper="matched_residual_ppo", use_ocp_reward=True, bc=None, bc_stable=False, zero_init=True
    ),
    "hist_residual_ppo": dict(
        exp_id="EXP-002", wrapper="hist_residual_ppo", use_ocp_reward=True, bc=None, bc_stable=False, zero_init=True
    ),
    # Proposed AeroAlloc-RL (v2)
    "aeroalloc_rl": dict(
        exp_id="EXP-002", wrapper="aeroalloc_rl", use_ocp_reward=True, bc=None, bc_stable=False, zero_init=True
    ),
    # Controlled single-factor ablations (E3)
    "ablation_no_gate": dict(
        exp_id="EXP-003", wrapper="ablation_no_gate", use_ocp_reward=True, bc=None, bc_stable=False, zero_init=True
    ),
    "ablation_no_hist": dict(
        exp_id="EXP-003", wrapper="ablation_no_hist", use_ocp_reward=True, bc=None, bc_stable=False, zero_init=True
    ),
    "ablation_se3_base": dict(
        exp_id="EXP-003", wrapper="ablation_se3_base", use_ocp_reward=True, bc=None, bc_stable=False, zero_init=True
    ),
    "ablation_no_ocp_rew": dict(
        exp_id="EXP-003", wrapper="aeroalloc_rl", use_ocp_reward=False, bc=None, bc_stable=False, zero_init=True
    ),
}

ALL_METHODS_ORDER = list(METHOD_REGISTRY.keys())


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_dir), stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown0"


def _hardware_info() -> dict:
    cpu = platform.processor() or platform.machine() or "unknown"
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (cpu)"
    ram_gb = 0.0
    try:
        import psutil
        ram_gb = round(psutil.virtual_memory().total / (1024.0 ** 3), 2)
    except Exception:
        pass
    return dict(
        cpu=cpu,
        cpu_count=int(os.cpu_count() or 1),
        torch_num_threads=int(torch.get_num_threads()),
        gpu=gpu,
        ram_gb=ram_gb,
    )


def _static_wrapper_config(spec: dict, history_len: int = 4) -> dict:
    """Serialize wrapper/allocator hyperparameters for config.json."""
    wmode = spec["wrapper"]
    cfg = dict(
        version=AeroAllocWrapper.VERSION,
        wrapper_mode=wmode,
        history_len=history_len if wmode is not None else 0,
        use_ocp_reward=bool(spec["use_ocp_reward"]),
        ocp_reward_cfg=dict(DEFAULT_OCP_REWARD_CFG) if spec["use_ocp_reward"] else None,
        zero_init_actor_output=bool(spec["zero_init"]),
        bc_stable=dict(BC_STABLE_CFG) if spec["bc_stable"] else None,
    )
    if wmode is not None:
        cfg["gating"] = dict(
            ALPHA_OMEGA=AeroAllocWrapper.ALPHA_OMEGA,
            ETA_OMEGA=AeroAllocWrapper.ETA_OMEGA,
            ALPHA_QUAD=AeroAllocWrapper.ALPHA_QUAD,
            ETA_QUAD=AeroAllocWrapper.ETA_QUAD,
            ALPHA_AERO=AeroAllocWrapper.ALPHA_AERO,
            ALPHA_PUSH=AeroAllocWrapper.ALPHA_PUSH,
        )
        cfg["allocator_version"] = DynamicPressureControlAllocator.version
    return cfg


def export_learning_curve_csv(run_dir: Path, num_envs: int, num_steps_per_env: int) -> Path:
    """Extract per-iteration scalar learning curve from TensorBoard events."""
    csv_path = run_dir / "learning_curve.csv"
    fieldnames = [
        "iteration",
        "transitions",
        "success_rate",
        "mean_reward",
        "mean_episode_length",
        "waypoints_reached",
        "crash_rate",
        "out_of_bounds_rate",
        "timeout_rate",
        "surrogate_loss",
        "value_loss",
    ]
    rows_by_step = {}
    tag_map = {
        "Episode/success_rate": "success_rate",
        "Train/mean_reward": "mean_reward",
        "Train/mean_episode_length": "mean_episode_length",
        "Episode/waypoints_reached": "waypoints_reached",
        "Episode/crash_rate": "crash_rate",
        "Episode/out_of_bounds_rate": "out_of_bounds_rate",
        "Episode/timeout_rate": "timeout_rate",
        "Loss/surrogate": "surrogate_loss",
        "Loss/value": "value_loss",
        "Loss/value_function": "value_loss",
    }
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        event_files = sorted(run_dir.glob("events.out.tfevents.*"))
        if event_files:
            ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
            ea.Reload()
            avail = set(ea.Tags().get("scalars", []))
            for tag, col in tag_map.items():
                if tag not in avail:
                    continue
                for ev in ea.Scalars(tag):
                    rec = rows_by_step.setdefault(int(ev.step), {})
                    rec[col] = float(ev.value)
    except Exception as exc:
        print(f"[WARN] Could not export TensorBoard scalars from {run_dir}: {exc}", flush=True)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for step in sorted(rows_by_step.keys()):
            rec = rows_by_step[step]
            out = {
                "iteration": step,
                "transitions": (step + 1) * num_envs * num_steps_per_env,
            }
            for col in fieldnames[2:]:
                val = rec.get(col)
                out[col] = f"{val:.6g}" if val is not None else ""
            writer.writerow(out)
    return csv_path


def write_manifest(
    out_dir: Path,
    results_dir: Path,
    method: str,
    seed: int,
    spec: dict,
    run_index: int,
    start_iso: str,
    end_iso: str,
    wall_s: float,
    updates: int,
    num_envs: int,
    num_steps_per_env: int,
    evidence_type: str = "Test",
    status: str = "Completed",
    failure_reason: str | None = None,
) -> Path:
    """Write ``manifest.json`` conforming to ``experiments/manifest.schema.json``."""
    cfg_path = out_dir / "config.json"
    ckpt_path = out_dir / "checkpoint.pt"
    run_json_path = out_dir / "run.json"
    lc_path = out_dir / "learning_curve.csv"

    peak_mb = 0.0
    if run_json_path.exists():
        try:
            rj = json.loads(run_json_path.read_text(encoding="utf-8"))
            if rj.get("peak_vram_gib") is not None:
                peak_mb = round(float(rj["peak_vram_gib"]) * 1024.0, 2)
        except Exception:
            pass

    manifest = {
        "project_id": PROJECT_ID,
        "experiment_id": spec["exp_id"],
        "run_id": f"RUN-{run_index:03d}",
        "evidence_type": evidence_type,
        "status": status,
        "failure_reason": failure_reason,
        "start_time": start_iso,
        "end_time": end_iso,
        "protocol_version": PROTOCOL_VERSION,
        "benchmark_repo": "https://github.com/PaoShou-China/aerospace-rl-benchmark",
        "benchmark_commit": _git_sha(_REPO),
        "research_commit": _git_sha(_PAPER_ROOT),
        "config_path": str(cfg_path.relative_to(results_dir)) if cfg_path.exists() else "config.json",
        "config_sha256": _sha256_file(cfg_path) if cfg_path.exists() else "00000000",
        "algorithm": "KLAnchorPPO (BC-Stable)" if spec["bc_stable"] else "PPO (Beta)",
        "method_variant": f"{method}_v2",
        "hyperparameters": {
            "num_envs": num_envs,
            "updates": updates,
            "num_steps_per_env": num_steps_per_env,
            "wrapper": _static_wrapper_config(spec),
        },
        "training_seeds": [int(seed)],
        "evaluation_seeds": list(TEST_SEEDS),
        "hardware": _hardware_info(),
        "software": {
            "os": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(),
            "framework": f"torch {torch.__version__}",
        },
        "cost": {
            "training_transitions": int(updates * num_envs * num_steps_per_env),
            "wall_clock_seconds": round(float(wall_s), 2),
            "peak_memory_mb": peak_mb,
        },
        "artifacts": {
            "checkpoint_path": str(ckpt_path.relative_to(results_dir)) if ckpt_path.exists() else None,
            "checkpoint_sha256": _sha256_file(ckpt_path) if ckpt_path.exists() else None,
            "raw_data_path": str(lc_path.relative_to(results_dir)) if lc_path.exists() else None,
            "metrics_path": str(run_json_path.relative_to(results_dir)) if run_json_path.exists() else None,
            "log_path": None,
        },
    }
    mpath = out_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return mpath


def train_one(
    method: str,
    seed: int,
    *,
    results_dir: Path,
    run_index: int = 1,
    num_envs: int = 1024,
    updates: int = 500,
    backend: str = "gpu",
    num_steps_per_env: int = 64,
    num_learning_epochs: int = 10,
    num_mini_batches: int = 4,
    bc_epochs: int | None = None,
    bc_steps: int | None = None,
    bc_batch_size: int | None = None,
    bc_drop_failed: bool | None = None,
    performance: bool = False,
    overwrite: bool = False,
    evidence_type: str = "Test",
):
    spec = METHOD_REGISTRY[method]
    out_dir = results_dir / spec["exp_id"] / f"{method}_seed{seed}"
    ckpt = out_dir / "checkpoint.pt"
    run_json = out_dir / "run.json"
    manifest_p = out_dir / "manifest.json"
    if not overwrite and ckpt.exists() and run_json.exists() and manifest_p.exists():
        print(f"[SKIP] {method} seed={seed} already complete at {out_dir}", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    wrapper_fn = make_env_wrapper(spec["wrapper"], use_ocp_reward=spec["use_ocp_reward"])

    bc_arg = None
    if spec["bc"] is not None:
        bc_arg = dict(spec["bc"])
        if bc_epochs is not None:
            bc_arg["epochs"] = int(bc_epochs)
        if bc_steps is not None:
            bc_arg["steps"] = int(bc_steps)
        if bc_batch_size is not None:
            bc_arg["batch_size"] = int(bc_batch_size)
        if bc_drop_failed is not None:
            bc_arg["select"] = {"drop_failed": bool(bc_drop_failed)}

    extra_train_kwargs = {}
    if spec["bc_stable"]:
        freeze_u = min(BC_STABLE_CFG["actor_freeze_updates"], max(0, updates // 4)) if updates < 30 else BC_STABLE_CFG["actor_freeze_updates"]
        seg_u = min(BC_STABLE_CFG["segment_updates"], max(1, updates))
        extra_train_kwargs.update(
            actor_freeze_updates=freeze_u,
            segment_updates=seg_u,
            kl_anchor_coef=BC_STABLE_CFG["kl_anchor_coef"],
            kl_anchor_decay_updates=BC_STABLE_CFG["kl_anchor_decay_updates"],
            bc_anchor=dict(
                coef=BC_STABLE_CFG["kl_anchor_coef"],
                decay_updates=BC_STABLE_CFG["kl_anchor_decay_updates"],
            ),
        )

    ppo_overrides = dict(SHARED_PPO_CFG)
    ppo_overrides.update(
        num_steps_per_env=int(num_steps_per_env),
        num_learning_epochs=int(num_learning_epochs),
        num_mini_batches=int(min(num_mini_batches, max(1, num_envs * num_steps_per_env))),
    )

    wrapper_cfg = _static_wrapper_config(spec)
    start_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    t0 = time.time()
    print(
        f"[START] {method} seed={seed} backend={backend} updates={updates} "
        f"num_envs={num_envs} steps/env={num_steps_per_env} -> {out_dir}",
        flush=True,
    )
    status = "Completed"
    failure_reason = None
    try:
        run_training(
            task="quadplane",
            env_cls=QuadplaneWaypointsEnv,
            num_envs=num_envs,
            updates=updates,
            seed=seed,
            backend=backend,
            resume=False,
            clean=True,
            out_dir=str(out_dir),
            algo="ppo",
            env_kwargs=dict(E2_ENV_KWARGS),
            bc_warmstart=bc_arg,
            env_wrapper=wrapper_fn,
            runner_init_hook=zero_init_policy_output if spec["zero_init"] else None,
            performance=bool(performance and backend == "gpu"),
            extra_config=dict(
                version=AeroAllocWrapper.VERSION,
                protocol_version=PROTOCOL_VERSION,
                method=method,
                seed=int(seed),
                wrapper_config=wrapper_cfg,
                bc_stable_config=dict(BC_STABLE_CFG) if spec["bc_stable"] else None,
            ),
            experiment_meta=dict(
                project=PROJECT_ID,
                protocol_version=PROTOCOL_VERSION,
                exp_id=spec["exp_id"],
                method=method,
                seed=int(seed),
                version=AeroAllocWrapper.VERSION,
            ),
            **ppo_overrides,
            **extra_train_kwargs,
        )
    except Exception as exc:
        status = "Failed"
        failure_reason = repr(exc)
        end_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        write_manifest(
            out_dir, results_dir, method, seed, spec, run_index,
            start_iso, end_iso, time.time() - t0, updates, num_envs, num_steps_per_env,
            evidence_type=evidence_type, status=status, failure_reason=failure_reason,
        )
        raise

    export_learning_curve_csv(out_dir, num_envs, num_steps_per_env)
    end_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    wall_s = time.time() - t0
    write_manifest(
        out_dir, results_dir, method, seed, spec, run_index,
        start_iso, end_iso, wall_s, updates, num_envs, num_steps_per_env,
        evidence_type=evidence_type, status=status,
    )
    print(f"[DONE] {method} seed={seed} in {wall_s:.1f}s -> {out_dir}", flush=True)


def main():
    p = argparse.ArgumentParser(description="AeroAlloc-RL v2 unified multi-seed trainer.")
    p.add_argument("--methods", default=",".join(ALL_METHODS_ORDER))
    p.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    p.add_argument("--results-dir", type=Path, default=_EXP / "results_v2")
    p.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--updates", type=int, default=500)
    p.add_argument("--num-steps-per-env", type=int, default=64)
    p.add_argument("--num-learning-epochs", type=int, default=10)
    p.add_argument("--num-mini-batches", type=int, default=4)
    p.add_argument("--bc-epochs", type=int, default=None)
    p.add_argument("--bc-steps", type=int, default=None)
    p.add_argument("--bc-batch-size", type=int, default=None)
    p.add_argument("--bc-allow-failed", action="store_true", help="Keep failed expert episodes during BC (for tiny smoke runs).")
    p.add_argument("--performance", action="store_true", help="Enable upstream CUDA graph performance layer on GPU.")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--evidence-type", choices=("Pilot", "Development", "Validation", "Test"), default="Test")
    args = p.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    args.results_dir.mkdir(parents=True, exist_ok=True)

    run_idx = 0
    for method in methods:
        if method not in METHOD_REGISTRY:
            raise ValueError(f"Unknown method: {method!r}; valid={ALL_METHODS_ORDER}")
        for seed in seeds:
            run_idx += 1
            train_one(
                method,
                seed,
                results_dir=args.results_dir,
                run_index=run_idx,
                num_envs=args.num_envs,
                updates=args.updates,
                backend=args.backend,
                num_steps_per_env=args.num_steps_per_env,
                num_learning_epochs=args.num_learning_epochs,
                num_mini_batches=args.num_mini_batches,
                bc_epochs=args.bc_epochs,
                bc_steps=args.bc_steps,
                bc_batch_size=args.bc_batch_size,
                bc_drop_failed=False if args.bc_allow_failed else None,
                performance=args.performance,
                overwrite=args.overwrite,
                evidence_type=args.evidence_type,
            )
    print("ALL_TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
