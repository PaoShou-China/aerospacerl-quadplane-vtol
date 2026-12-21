"""Unified E1-E6 held-out evaluation (v2), robustness sweeps, latency benchmark
& paired trajectory capture.

Key fixes over v1:
  1. Every ``param_mismatch`` entry uses explicit ``{"scale": ...}`` dicts
     (eliminating the silent [0.5, 1.0] polarity inversion where 0.80 -> 1.80).
  2. E1, E4 single-parameter mismatches, and E5 fixed-plant OOD regimes pass
     explicit ``domain_randomize=False`` (upstream treats ``None`` as ON).
     ``E5_ood_storm_dr`` is provided separately with ``domain_randomize=True``.
  3. True paired evaluation: calls ``env.reseed(eval_seed)`` before every
     ``(method, train_seed, eval_seed)`` rollout and records exact first-episode
     per-replica outcomes via ``scripts.first_episode.FirstEpisodes`` (splitting
     ``crashes``, ``out_of_bounds``, and ``timeouts``, plus ``battery_energy_j``
     and ``episode_steps``).
  4. Uniform ``TEST_SEEDS = (2000, 2001, 2002, 2003)`` across E1, E2/E3, E4,
     and E5 (never dropping 2003 or mixing 2000 and 2001 inside E4 sweeps).
  5. Includes ``ood_degraded``, ``ood_storm_dr``, and ``hover_transition``
     (``init_speed_x=0.0`` true zero-speed hover takeoff transition).
  6. Full-loop latency benchmark ``bench_latency`` timing
     ``_refresh_from_obs (M1 allocator + history) + policy(obs) + _apply_residual``,
     reporting ``mean_ms, p50_ms, p95_ms, p99_ms`` plus dynamic CPU/GPU/thread
     metadata in a unified JSON schema.
  7. Logs full energy/efficiency/attitude metrics: ``battery_energy_j``,
     ``battery_energy_wh``, integrated proxy energy ``energy_idx``, ``time_s_suc``,
     ``time_s_all``, ``du_norm``, ``peak_roll_deg``, ``peak_pitch_deg``,
     ``inv_roll_frac`` (fraction of steps with ``|phi| > 90 deg``), and
     ``inv_ep_rate`` (fraction of episodes ever exceeding ``|phi| > 90 deg``).
  8. Writes strictly to ``experiments/results_v2/eval_summary/``.
"""

import argparse
import copy
import datetime as dt
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

_EXP = Path(__file__).resolve().parents[1]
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

import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

from algorithms.train_utils import RslVecEnv, build_cfg
import algorithms.baselines.baselines  # ensure baselines initializes before variants_quadplane
from algorithms.baselines.baselines import _quat_to_R, _rot_to_rpy
from algorithms.baselines.variants_quadplane import QuadplaneSE3PusherBaseline
from environments.vtol.env import CAPTURE_RADIUS, QuadplaneWaypointsEnv
from scripts.first_episode import FirstEpisodes
from aeroalloc.allocator import ActiveSetWLSAllocator, DynamicPressureControlAllocator
from aeroalloc.wrapper import AeroAllocWrapper

DEFAULT_TRAIN_SEEDS = (7, 13, 21, 42, 77)
TEST_SEEDS = (2000, 2001, 2002, 2003)

METHOD_SPECS = {
    # Classical baselines
    "se3_pusher": dict(kind="classical", cls=QuadplaneSE3PusherBaseline, wrapper=None),
    "active_set_wls": dict(kind="classical", cls=ActiveSetWLSAllocator, wrapper=None),
    "dp_alloc": dict(kind="classical", cls=DynamicPressureControlAllocator, wrapper=None),
    # Learned main baselines (unmodified reward)
    "ppo_scratch": dict(kind="learned", exp_id="EXP-002", wrapper=None),
    "bc_ppo": dict(kind="learned", exp_id="EXP-002", wrapper=None),
    "residual_ppo": dict(kind="learned", exp_id="EXP-002", wrapper="residual_ppo"),
    # Learned fair OCP-aligned / matched-amplitude / history baselines
    "energy_ppo": dict(kind="learned", exp_id="EXP-002", wrapper=None),
    "matched_residual_ppo": dict(kind="learned", exp_id="EXP-002", wrapper="matched_residual_ppo"),
    "hist_residual_ppo": dict(kind="learned", exp_id="EXP-002", wrapper="hist_residual_ppo"),
    # Proposed
    "aeroalloc_rl": dict(kind="learned", exp_id="EXP-002", wrapper="aeroalloc_rl"),
    # Controlled single-factor ablations
    "ablation_no_gate": dict(kind="learned", exp_id="EXP-003", wrapper="ablation_no_gate"),
    "ablation_no_hist": dict(kind="learned", exp_id="EXP-003", wrapper="ablation_no_hist"),
    "ablation_se3_base": dict(kind="learned", exp_id="EXP-003", wrapper="ablation_se3_base"),
    "ablation_no_ocp_rew": dict(kind="learned", exp_id="EXP-003", wrapper="aeroalloc_rl"),
}

MAIN_METHODS = [
    "se3_pusher",
    "active_set_wls",
    "dp_alloc",
    "ppo_scratch",
    "bc_ppo",
    "residual_ppo",
    "energy_ppo",
    "matched_residual_ppo",
    "hist_residual_ppo",
    "aeroalloc_rl",
]
ABLATION_METHODS = [
    "ablation_no_gate",
    "ablation_no_hist",
    "ablation_se3_base",
    "ablation_no_ocp_rew",
]
ALL_METHODS = MAIN_METHODS + ABLATION_METHODS


def build_e1_kwargs():
    return dict(aero="legacy", dryden=0.0, domain_randomize=False)


def build_e2_kwargs():
    return dict(aero="realistic", dryden=0.3, severity="moderate", domain_randomize=True)


def build_e4_cases():
    """Return E4 sweep regimes with explicit ``{"scale": ...}`` and explicit ``domain_randomize``."""
    return {
        "dryden_0.0": dict(aero="realistic", dryden=0.0, severity="moderate", domain_randomize=True),
        "dryden_0.3": dict(aero="realistic", dryden=0.3, severity="moderate", domain_randomize=True),
        "dryden_0.6": dict(aero="realistic", dryden=0.6, severity="moderate", domain_randomize=True),
        "dryden_1.0": dict(aero="realistic", dryden=1.0, severity="moderate", domain_randomize=True),
        "wind_0mps": dict(aero="realistic", steady_wind=None, dryden=0.3, severity="moderate", domain_randomize=True),
        "wind_3mps": dict(aero="realistic", steady_wind=(3.0, 0.0, 0.0), dryden=0.3, severity="moderate", domain_randomize=True),
        "wind_5mps": dict(aero="realistic", steady_wind=(5.0, 0.0, 0.0), dryden=0.3, severity="moderate", domain_randomize=True),
        "wind_8mps": dict(aero="realistic", steady_wind=(8.0, 0.0, 0.0), dryden=0.3, severity="moderate", domain_randomize=True),
        "pm_mass_1.20": dict(
            aero="realistic", dryden=0.3, severity="moderate", domain_randomize=False,
            param_mismatch={"mass": {"scale": 1.20}},
        ),
        "pm_thrust_0.80": dict(
            aero="realistic", dryden=0.3, severity="moderate", domain_randomize=False,
            param_mismatch={"thrust": {"scale": 0.80}},
        ),
        "pm_cg_1.20": dict(
            aero="realistic", dryden=0.3, severity="moderate", domain_randomize=False,
            param_mismatch={"cg": {"scale": 1.20}},
        ),
        "pm_delay_2": dict(
            aero="realistic", dryden=0.3, severity="moderate", domain_randomize=False,
            param_mismatch={"actuator_delay": {"scale": 2.0}},
        ),
    }


def build_e5_cases():
    """Return E5 OOD stress regimes, including ``ood_degraded``, ``ood_storm_dr``, and ``hover_transition``."""
    return {
        "ood_storm": dict(
            aero="realistic",
            steady_wind=(6.0, 2.0, 0.0),
            dryden=0.6,
            severity="moderate",
            domain_randomize=False,
            param_mismatch={"mass": {"scale": 1.15}, "thrust": {"scale": 0.85}},
        ),
        "ood_storm_dr": dict(
            aero="realistic",
            steady_wind=(6.0, 2.0, 0.0),
            dryden=0.6,
            severity="moderate",
            domain_randomize=True,
            param_mismatch={"mass": {"scale": 1.15}, "thrust": {"scale": 0.85}},
        ),
        "ood_fault": dict(
            aero="realistic",
            dryden=0.4,
            severity="moderate",
            domain_randomize=False,
            param_mismatch={
                "actuator_asymmetry": {"scale": 1.4},
                "actuator_deadband": {"scale": 2.5},
                "cd0": {"scale": 1.25},
            },
        ),
        "ood_degraded": dict(
            aero="realistic",
            steady_wind=(7.0, 2.0, 0.0),
            dryden=0.5,
            severity="moderate",
            domain_randomize=False,
            param_mismatch={"mass": {"scale": 1.20}, "thrust": {"scale": 0.70}},
        ),
        "hover_transition": dict(
            aero="realistic",
            dryden=0.3,
            severity="moderate",
            domain_randomize=False,
            init_speed_x=0.0,
        ),
    }


def _load_policy(ckpt_path: Path, env_obj):
    """Instantiate OnPolicyRunner from the run's saved config.json (handles KLAnchorPPO too)."""
    cfg_file = ckpt_path.parent / "config.json"
    if cfg_file.exists():
        saved = json.loads(cfg_file.read_text(encoding="utf-8"))
        keep_keys = ("num_steps_per_env", "save_interval", "obs_groups", "actor", "critic", "algorithm", "logger")
        if all(k in saved for k in ("num_steps_per_env", "obs_groups", "actor", "critic", "algorithm")):
            cfg = {k: copy.deepcopy(saved[k]) for k in keep_keys if k in saved}
        else:
            cfg = None
    else:
        cfg = None

    if cfg is None:
        cfg = build_cfg(
            lr_schedule="fixed",
            learning_rate=3e-4,
            num_steps_per_env=64,
            num_learning_epochs=10,
            entropy_coef=0.0,
            value_loss_coef=0.5,
        )
    runner = OnPolicyRunner(RslVecEnv(env_obj), copy.deepcopy(cfg), log_dir=None, device=str(env_obj.device))
    runner.load(
        str(ckpt_path),
        load_cfg={"actor": True, "critic": False, "optimizer": False, "iteration": False, "rnd": False},
        map_location=str(env_obj.device),
    )
    policy = runner.get_inference_policy(device=str(env_obj.device))
    return policy, runner


def _safe_mean(vals):
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return (sum(clean) / len(clean)) if clean else None


def _aggregate_dicts(records, ignore_keys=("train_seed", "eval_seed", "eval_seeds")):
    """Compute sample mean and sample SD (ddof=1) across a list of metric dicts."""
    keys = [k for k in records[0].keys() if k not in ignore_keys]
    mean_d = {}
    std_d = {}
    for k in keys:
        vals = [r[k] for r in records if r.get(k) is not None and isinstance(r.get(k), (int, float)) and math.isfinite(r[k])]
        if not vals:
            mean_d[k] = None
            std_d[k] = None
            continue
        arr = np.asarray(vals, dtype=np.float64)
        mean_d[k] = round(float(arr.mean()), 6)
        std_d[k] = round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, 6)
    return mean_d, std_d


@torch.no_grad()
def rollout_single_eval_seed(
    base_env,
    method: str,
    eval_seed: int,
    *,
    env_obj=None,
    ctl=None,
    policy=None,
    max_steps: int | None = None,
    record_traj: bool = False,
):
    """Run one deterministic paired rollout on ``eval_seed`` using ``FirstEpisodes``."""
    spec = METHOD_SPECS[method]
    n = base_env.num_envs
    d = base_env.device
    dt_step = 1.0 / float(getattr(base_env, "agent_hz", 40))
    step_limit = int(max_steps) if max_steps is not None else int(getattr(base_env, "max_steps", 1200)) + 5

    torch.manual_seed(int(eval_seed))
    if isinstance(env_obj, AeroAllocWrapper):
        obs = env_obj.reseed(int(eval_seed))
    else:
        obs = base_env.reseed(int(eval_seed))
    if ctl is not None:
        ctl.reset_idx(torch.ones(n, dtype=torch.bool, device=d))

    tracker = FirstEpisodes(base_env)

    waypoints0 = base_env.targets[0].detach().cpu().tolist() if record_traj else None
    traj_rows = [] if record_traj else None

    ep_max_r = torch.zeros(n, device=d, dtype=torch.float32)
    ep_max_p = torch.zeros(n, device=d, dtype=torch.float32)
    ep_inv_steps = torch.zeros(n, device=d, dtype=torch.float32)
    ep_qp2 = torch.zeros(n, device=d, dtype=torch.float32)
    ep_qp3 = torch.zeros(n, device=d, dtype=torch.float32)
    ep_pp2 = torch.zeros(n, device=d, dtype=torch.float32)
    ep_pp3 = torch.zeros(n, device=d, dtype=torch.float32)
    ep_surf = torch.zeros(n, device=d, dtype=torch.float32)
    ep_du = torch.zeros(n, device=d, dtype=torch.float32)
    ep_v = torch.zeros(n, device=d, dtype=torch.float32)
    ep_steps = torch.zeros(n, device=d, dtype=torch.float32)
    prev_applied = torch.zeros((n, 8), device=d, dtype=torch.float32)

    half_pi = 0.5 * math.pi
    rad2deg = 180.0 / math.pi

    for t in range(step_limit):
        if tracker.finished():
            break
        if spec["kind"] == "classical":
            act = ctl.actions(obs)
            applied = act.clamp(-1.0, 1.0)
        else:
            act = policy(obs)
            applied = (
                env_obj._apply_residual(act)
                if isinstance(env_obj, AeroAllocWrapper)
                else act.clamp(-1.0, 1.0)
            )
            applied[:, 6] = 0.0

        active = ~tracker.seen
        active_f = active.to(torch.float32)
        col = (applied[:, 3] + 1.0) * 0.5
        psh = (applied[:, 7] + 1.0) * 0.5
        ep_qp2 += active_f * (col * col)
        ep_qp3 += active_f * (col * col * col)
        ep_pp2 += active_f * (psh * psh)
        ep_pp3 += active_f * (psh * psh * psh)
        ep_surf += active_f * 0.5 * (applied[:, 4].abs() + applied[:, 5].abs())
        if t > 0:
            ep_du += active_f * (applied - prev_applied).norm(dim=-1)
        prev_applied.copy_(applied)

        # Evaluate true physical attitude/position from internal uncorrupted _observation if present,
        # falling back to obs_buf (never alters the causal action computed above).
        raw_obs = getattr(base_env, "_observation", None)
        if raw_obs is None:
            raw_obs = base_env.get_observations()["policy"]
        o = raw_obs.to(torch.float64)
        R = _quat_to_R(o[:, 3:7])
        roll, pitch, yaw = _rot_to_rpy(R)
        abs_r = roll.abs().to(torch.float32)
        abs_p = pitch.abs().to(torch.float32)
        v_norm = o[:, 7:10].norm(dim=-1).to(torch.float32)
        ep_max_r = torch.where(active, torch.maximum(ep_max_r, abs_r), ep_max_r)
        ep_max_p = torch.where(active, torch.maximum(ep_max_p, abs_p), ep_max_p)
        ep_inv_steps += active_f * (abs_r > half_pi).to(torch.float32)
        ep_v += active_f * v_norm
        ep_steps += active_f

        if record_traj and not bool(tracker.seen[0]):
            _, sig0 = DynamicPressureControlAllocator.compute_sigma_and_qbar(o[:1, 7:10])
            batt0 = float(base_env.plant.battery_energy[0].item()) if getattr(base_env.plant, "battery_energy", None) is not None else 0.0
            traj_rows.append([
                round(t * dt_step, 4),
                round(float(o[0, 10]), 3),
                round(float(o[0, 11]), 3),
                round(float(o[0, 12]), 3),
                round(float(v_norm[0]), 3),
                round(float(o[0, 7]), 3),
                round(float(roll[0]) * rad2deg, 2),
                round(float(pitch[0]) * rad2deg, 2),
                round(float(yaw[0]) * rad2deg, 2),
                round(float(col[0]), 4),
                round(float(psh[0]), 4),
                round(float(applied[0, 4]), 4),
                round(float(applied[0, 5]), 4),
                round(float(sig0[0]), 4),
                round(batt0, 2),
                int(base_env.target_index[0].item()),
            ])

        obs, _, term, trunc, _ = env_obj.step(act) if env_obj is not None else base_env.step(act)
        tracker.update(base_env)
        if ctl is not None:
            ctl.reset_idx(term | trunc)

    rep = tracker.report()
    seen_mask = tracker.seen.detach().cpu().numpy().astype(bool)
    n_fin = int(seen_mask.sum())
    # If a short smoke run ends before completion, report accumulated stats over all replicas
    use_mask = seen_mask if n_fin > 0 else np.ones(n, dtype=bool)
    suc_mask = (tracker.success.detach().cpu().numpy() > 0.5) & use_mask
    n_use = int(use_mask.sum())
    n_suc = int(suc_mask.sum())

    s_len = np.maximum(ep_steps.detach().cpu().numpy(), 1.0)
    du_den = np.maximum(s_len - 1.0, 1.0)
    qp2_ep = ep_qp2.detach().cpu().numpy() / s_len
    qp3_ep = ep_qp3.detach().cpu().numpy() / s_len
    pp2_ep = ep_pp2.detach().cpu().numpy() / s_len
    pp3_ep = ep_pp3.detach().cpu().numpy() / s_len
    pidx_ep = qp3_ep + pp3_ep
    eq_idx_ep = ep_qp3.detach().cpu().numpy() * dt_step
    ep_idx_ep = ep_pp3.detach().cpu().numpy() * dt_step
    etot_idx_ep = eq_idx_ep + ep_idx_ep
    surf_ep = ep_surf.detach().cpu().numpy() / s_len
    du_ep = ep_du.detach().cpu().numpy() / du_den
    v_ep = ep_v.detach().cpu().numpy() / s_len
    max_r_ep = ep_max_r.detach().cpu().numpy() * rad2deg
    max_p_ep = ep_max_p.detach().cpu().numpy() * rad2deg
    inv_frac_ep = ep_inv_steps.detach().cpu().numpy() / s_len
    inv_ever_ep = (ep_inv_steps.detach().cpu().numpy() > 0.5).astype(np.float64)
    time_ep = s_len * dt_step

    mc = rep["metric_counts"]
    denom_fin = max(n_fin, 1)
    batt_arr = tracker.metrics["battery_energy_j"].detach().cpu().numpy() if "battery_energy_j" in tracker.metrics else None
    has_batt = bool(batt_arr is not None and getattr(base_env.plant, "battery_energy", None) is not None and n_fin > 0)
    batt_mean_j = float(batt_arr[seen_mask].mean()) if has_batt else None
    batt_suc_j = float(batt_arr[suc_mask].mean()) if (has_batt and n_suc > 0) else None

    summary = dict(
        eval_seed=int(eval_seed),
        episodes=n_fin,
        episodes_expected=int(n),
        complete=bool(rep["complete"]),
        success_rate=round(float(rep["success_rate"]), 6) if rep["success_rate"] is not None else 0.0,
        crash_rate=round(float(mc.get("crashes", 0.0)) / denom_fin, 6) if n_fin else 0.0,
        oob_rate=round(float(mc.get("out_of_bounds", 0.0)) / denom_fin, 6) if n_fin else 0.0,
        timeout_rate=round(float(mc.get("timeouts", 0.0)) / denom_fin, 6) if n_fin else 0.0,
        mean_wp=round(float(mc.get("waypoints_reached", 0.0)) / denom_fin, 4) if n_fin else 0.0,
        mean_return=round(float(rep["mean_episode_return"]), 4) if rep["mean_episode_return"] is not None else None,
        time_s_all=round(float(time_ep[use_mask].mean()), 4),
        time_s_suc=round(float(time_ep[suc_mask].mean()), 4) if n_suc > 0 else None,
        mean_v_mps=round(float(v_ep[use_mask].mean()), 4),
        peak_roll_deg=round(float(max_r_ep[use_mask].mean()), 2),
        peak_pitch_deg=round(float(max_p_ep[use_mask].mean()), 2),
        inv_roll_frac=round(float(inv_frac_ep[use_mask].mean()), 6),
        inv_ep_rate=round(float(inv_ever_ep[use_mask].mean()), 6),
        quad_u2=round(float(qp2_ep[use_mask].mean()), 6),
        quad_u3=round(float(qp3_ep[use_mask].mean()), 6),
        push_u2=round(float(pp2_ep[use_mask].mean()), 6),
        push_u3=round(float(pp3_ep[use_mask].mean()), 6),
        power_idx=round(float(pidx_ep[use_mask].mean()), 6),
        energy_quad_idx=round(float(eq_idx_ep[use_mask].mean()), 4),
        energy_push_idx=round(float(ep_idx_ep[use_mask].mean()), 4),
        energy_idx=round(float(etot_idx_ep[use_mask].mean()), 4),
        energy_idx_suc=round(float(etot_idx_ep[suc_mask].mean()), 4) if n_suc > 0 else None,
        battery_energy_j=round(batt_mean_j, 2) if batt_mean_j is not None else None,
        battery_energy_wh=round(batt_mean_j / 3600.0, 5) if batt_mean_j is not None else None,
        battery_energy_j_suc=round(batt_suc_j, 2) if batt_suc_j is not None else None,
        surf_abs=round(float(surf_ep[use_mask].mean()), 6),
        du_norm=round(float(du_ep[use_mask].mean()), 6),
    )

    traj_pkg = None
    if record_traj:
        traj_pkg = dict(
            eval_seed=int(eval_seed),
            capture_radius=float(CAPTURE_RADIUS),
            waypoints=waypoints0,
            columns=[
                "t", "x", "y", "z", "v", "vx", "roll_deg", "pitch_deg", "yaw_deg",
                "col", "psh", "a4", "a5", "sig", "batt_j", "wp_idx",
            ],
            rows=traj_rows,
        )
    return summary, traj_pkg


def evaluate_regime(
    regime_name: str,
    env_kwargs: dict,
    methods: list[str],
    train_seeds: list[int],
    test_seeds: tuple[int, ...],
    *,
    results_dir: Path,
    num_envs: int = 64,
    backend: str = "gpu",
    max_steps: int | None = None,
    capture_traj: bool = False,
):
    """Evaluate all methods across all disjoint ``test_seeds`` on one env instance."""
    torch.manual_seed(int(test_seeds[0]))
    env = QuadplaneWaypointsEnv(num_envs=num_envs, backend=backend, seed=int(test_seeds[0]), **env_kwargs)
    out = {}
    trajs = {}

    for method in methods:
        spec = METHOD_SPECS[method]
        if spec["kind"] == "classical":
            ctl = spec["cls"](env)
            per_eval = []
            for es in test_seeds:
                cap = bool(capture_traj and es == test_seeds[0])
                rec, tpkg = rollout_single_eval_seed(
                    env, method, es, env_obj=env, ctl=ctl, max_steps=max_steps, record_traj=cap
                )
                per_eval.append(rec)
                if cap and tpkg is not None:
                    trajs[method] = tpkg
            mean_d, std_d = _aggregate_dicts(per_eval)
            mean_d["episodes"] = int(sum(r["episodes"] for r in per_eval))
            std_d["episodes"] = 0.0
            out[method] = dict(
                kind="classical",
                test_seeds=list(test_seeds),
                per_eval_seed=per_eval,
                per_seed=[{**mean_d, "train_seed": None}],
                mean=mean_d,
                std=std_d,
            )
            batt_s = f"{mean_d['battery_energy_j']:.0f}J" if mean_d["battery_energy_j"] is not None else "n/a"
            print(
                f"[{regime_name}] {method:20s} (classical, {len(test_seeds)} eval seeds): "
                f"SR={mean_d['success_rate']*100:5.1f}±{std_d['success_rate']*100:4.1f}% "
                f"CR={mean_d['crash_rate']*100:4.1f}% OOB={mean_d['oob_rate']*100:4.1f}% "
                f"TO={mean_d['timeout_rate']*100:4.1f}% P={mean_d['power_idx']:.3f} E={batt_s} "
                f"roll={mean_d['peak_roll_deg']:.1f}",
                flush=True,
            )
        else:
            per_seed = []
            for s in train_seeds:
                ckpt = results_dir / spec["exp_id"] / f"{method}_seed{s}" / "checkpoint.pt"
                if not ckpt.exists():
                    print(f"[WARN] missing {ckpt}", flush=True)
                    continue
                env_obj = AeroAllocWrapper(env, mode=spec["wrapper"], use_ocp_reward=False) if spec["wrapper"] else env
                policy, _ = _load_policy(ckpt, env_obj)
                per_eval = []
                for es in test_seeds:
                    cap = bool(capture_traj and s == train_seeds[0] and es == test_seeds[0])
                    rec, tpkg = rollout_single_eval_seed(
                        env, method, es, env_obj=env_obj, policy=policy, max_steps=max_steps, record_traj=cap
                    )
                    per_eval.append(rec)
                    if cap and tpkg is not None:
                        trajs[method] = tpkg
                seed_mean, _ = _aggregate_dicts(per_eval)
                seed_mean["episodes"] = int(sum(r["episodes"] for r in per_eval))
                seed_mean["train_seed"] = int(s)
                seed_mean["per_eval_seed"] = per_eval
                per_seed.append(seed_mean)
            if per_seed:
                # Aggregate across training seeds (ddof=1); exclude nested list key
                flat_rows = [{k: v for k, v in r.items() if k != "per_eval_seed"} for r in per_seed]
                mean_d, std_d = _aggregate_dicts(flat_rows)
                mean_d["episodes"] = int(sum(r["episodes"] for r in per_seed))
                std_d["episodes"] = 0.0
                out[method] = dict(
                    kind="learned",
                    test_seeds=list(test_seeds),
                    per_seed=flat_rows,
                    per_seed_eval={str(r["train_seed"]): r["per_eval_seed"] for r in per_seed},
                    mean=mean_d,
                    std=std_d,
                )
                batt_s = f"{mean_d['battery_energy_j']:.0f}J" if mean_d["battery_energy_j"] is not None else "n/a"
                print(
                    f"[{regime_name}] {method:20s} ({len(per_seed)} seeds x {len(test_seeds)} eval): "
                    f"SR={mean_d['success_rate']*100:5.1f}±{std_d['success_rate']*100:4.1f}% "
                    f"CR={mean_d['crash_rate']*100:4.1f}% OOB={mean_d['oob_rate']*100:4.1f}% "
                    f"TO={mean_d['timeout_rate']*100:4.1f}% P={mean_d['power_idx']:.3f} E={batt_s} "
                    f"roll={mean_d['peak_roll_deg']:.1f}",
                    flush=True,
                )
    env.close()
    return out, trajs


@torch.no_grad()
def bench_latency(
    methods: list[str],
    results_dir: Path,
    train_seed: int = 7,
    devices: tuple[str, ...] = ("cpu", "cuda"),
    warmup: int = 50,
    iters: int = 500,
):
    """E6: Full single-step (batch=1) closed-loop latency on CPU and GPU.

    Includes M1/base allocator + 21-D history update + policy forward pass +
    authority-gated residual clipping (``act_full_step``).
    """
    meta = dict(
        timestamp_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        os=f"{platform.system()} {platform.release()}",
        python=platform.python_version(),
        torch_version=torch.__version__,
        cpu=platform.processor() or platform.machine() or "unknown",
        cpu_count=int(os.cpu_count() or 1),
        torch_num_threads=int(torch.get_num_threads()),
        torch_num_interop_threads=int(torch.get_num_interop_threads()),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        warmup=int(warmup),
        iters=int(iters),
        batch_size=1,
        protocol="full_step_allocator_history_policy_gate_clip",
    )
    benchmarks = {}

    for dev_name in devices:
        if dev_name == "cuda" and not torch.cuda.is_available():
            continue
        backend = "cpu" if dev_name == "cpu" else "gpu"
        env = QuadplaneWaypointsEnv(num_envs=1, backend=backend, seed=TEST_SEEDS[0], aero="realistic", domain_randomize=False)
        base_obs = env.get_observations().clone()
        for method in methods:
            spec = METHOD_SPECS[method]
            if spec["kind"] == "classical":
                ctl = spec["cls"](env)
                def _fn(c=ctl, bo=base_obs):
                    return c.actions(bo)
            else:
                ckpt = results_dir / spec["exp_id"] / f"{method}_seed{train_seed}" / "checkpoint.pt"
                if not ckpt.exists():
                    continue
                env_obj = AeroAllocWrapper(env, mode=spec["wrapper"], use_ocp_reward=False) if spec["wrapper"] else env
                policy, _ = _load_policy(ckpt, env_obj)
                if isinstance(env_obj, AeroAllocWrapper):
                    def _fn(eo=env_obj, pol=policy, bo=base_obs):
                        return eo.act_full_step(pol, base_obs_td=bo)
                else:
                    def _fn(pol=policy, bo=base_obs):
                        return pol(bo).clamp(-1.0, 1.0)
            for _ in range(warmup):
                _ = _fn()
            if dev_name == "cuda":
                torch.cuda.synchronize()
            times_ms = np.empty(iters, dtype=np.float64)
            for i in range(iters):
                t0 = time.perf_counter()
                _ = _fn()
                if dev_name == "cuda":
                    torch.cuda.synchronize()
                times_ms[i] = (time.perf_counter() - t0) * 1000.0
            benchmarks.setdefault(method, {})[dev_name] = dict(
                mean_ms=round(float(times_ms.mean()), 4),
                p50_ms=round(float(np.percentile(times_ms, 50)), 4),
                p95_ms=round(float(np.percentile(times_ms, 95)), 4),
                p99_ms=round(float(np.percentile(times_ms, 99)), 4),
            )
            print(
                f"[E6] {method:20s} [{dev_name}] "
                f"mean={times_ms.mean():.3f} p50={np.percentile(times_ms,50):.3f} "
                f"p95={np.percentile(times_ms,95):.3f} p99={np.percentile(times_ms,99):.3f} ms",
                flush=True,
            )
        env.close()

    return dict(metadata=meta, benchmarks=benchmarks)


def main():
    p = argparse.ArgumentParser(description="AeroAlloc-RL v2 unified E1-E6 evaluator.")
    p.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_TRAIN_SEEDS))
    p.add_argument("--test-seeds", default=",".join(str(s) for s in TEST_SEEDS))
    p.add_argument("--methods", default=None, help="Override method list for E1/E4/E5 (comma-separated).")
    p.add_argument("--e2-methods", default=None, help="Override method list for E2/E3 (comma-separated).")
    p.add_argument("--suite", default="e1,e2,e3,e4,e5,e6")
    p.add_argument("--results-dir", type=Path, default=_EXP / "results_v2")
    p.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    p.add_argument("--num-envs", type=int, default=64, help="Replicas per test seed (x4 test seeds = episodes/seed).")
    p.add_argument("--max-steps", type=int, default=None, help="Optional cap on rollout steps (for smoke testing).")
    p.add_argument("--e4-cases", default=None, help="Optional subset of E4 cases (comma-separated).")
    p.add_argument("--e5-cases", default=None, help="Optional subset of E5 cases (comma-separated).")
    p.add_argument("--latency-devices", default=None, help="Comma-separated devices for E6 (default: cpu,cuda or cpu).")
    p.add_argument("--latency-warmup", type=int, default=50)
    p.add_argument("--latency-iters", type=int, default=500)
    args = p.parse_args()

    train_seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    test_seeds = tuple(int(s.strip()) for s in args.test_seeds.split(",") if s.strip())
    suites = {s.strip().lower() for s in args.suite.split(",") if s.strip()}

    main_methods = [m.strip() for m in args.methods.split(",") if m.strip()] if args.methods else list(MAIN_METHODS)
    all_methods = [m.strip() for m in args.e2_methods.split(",") if m.strip()] if args.e2_methods else (
        list(ALL_METHODS) if args.methods is None else list(main_methods)
    )

    out_dir = args.results_dir / "eval_summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    full_report = {
        "metadata": dict(
            protocol_version="v2.0",
            timestamp_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            train_seeds=train_seeds,
            test_seeds=list(test_seeds),
            num_envs_per_test_seed=int(args.num_envs),
            episodes_per_train_seed=int(args.num_envs * len(test_seeds)),
            backend=args.backend,
        )
    }

    if "e1" in suites:
        res, _ = evaluate_regime(
            "E1_legacy_calm",
            build_e1_kwargs(),
            main_methods,
            train_seeds,
            test_seeds,
            results_dir=args.results_dir,
            num_envs=args.num_envs,
            backend=args.backend,
            max_steps=args.max_steps,
        )
        full_report["E1_legacy_calm"] = res
        (out_dir / "e1_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    if "e2" in suites or "e3" in suites:
        res, trajs = evaluate_regime(
            "E2_E3_realistic_dryden03_dr",
            build_e2_kwargs(),
            all_methods,
            train_seeds,
            test_seeds,
            results_dir=args.results_dir,
            num_envs=args.num_envs,
            backend=args.backend,
            max_steps=args.max_steps,
            capture_traj=True,
        )
        full_report["E2_E3_realistic_dryden03_dr"] = res
        (out_dir / "e2_e3_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        (out_dir / "trajectories_e2.json").write_text(json.dumps(trajs), encoding="utf-8")

    if "e4" in suites:
        cases = build_e4_cases()
        if args.e4_cases:
            keep = {c.strip() for c in args.e4_cases.split(",") if c.strip()}
            cases = {k: v for k, v in cases.items() if k in keep}
        e4_out = {}
        e2_cache = full_report.get("E2_E3_realistic_dryden03_dr", {})
        for cname, kw in cases.items():
            # Reuse identical E2 realistic+DR evaluation on the exact same test_seeds to avoid duplicate GPU work
            if cname in ("dryden_0.3", "wind_0mps") and all(m in e2_cache for m in main_methods):
                e4_out[cname] = {m: e2_cache[m] for m in main_methods}
                print(f"[E4_{cname}] reused identical E2_E3_realistic_dryden03_dr results (same test_seeds).", flush=True)
                continue
            res, _ = evaluate_regime(
                f"E4_{cname}",
                kw,
                main_methods,
                train_seeds,
                test_seeds,
                results_dir=args.results_dir,
                num_envs=args.num_envs,
                backend=args.backend,
                max_steps=args.max_steps,
            )
            e4_out[cname] = res
        full_report["E4_robustness"] = e4_out
        (out_dir / "e4_results.json").write_text(json.dumps(e4_out, indent=2), encoding="utf-8")

    if "e5" in suites:
        cases = build_e5_cases()
        if args.e5_cases:
            keep = {c.strip() for c in args.e5_cases.split(",") if c.strip()}
            cases = {k: v for k, v in cases.items() if k in keep}
        e5_out = {}
        for cname, kw in cases.items():
            cap = cname in ("ood_storm", "hover_transition")
            res, trajs = evaluate_regime(
                f"E5_{cname}",
                kw,
                main_methods,
                train_seeds,
                test_seeds,
                results_dir=args.results_dir,
                num_envs=args.num_envs,
                backend=args.backend,
                max_steps=args.max_steps,
                capture_traj=cap,
            )
            e5_out[cname] = res
            if cap:
                (out_dir / f"trajectories_{cname}.json").write_text(json.dumps(trajs), encoding="utf-8")
        full_report["E5_ood"] = e5_out
        (out_dir / "e5_results.json").write_text(json.dumps(e5_out, indent=2), encoding="utf-8")

    if "e6" in suites:
        if args.latency_devices:
            devs = tuple(d.strip() for d in args.latency_devices.split(",") if d.strip())
        else:
            devs = ("cpu",) if args.backend == "cpu" else ("cpu", "cuda")
        lat = bench_latency(
            all_methods,
            results_dir=args.results_dir,
            train_seed=train_seeds[0],
            devices=devs,
            warmup=args.latency_warmup,
            iters=args.latency_iters,
        )
        full_report["E6_latency"] = lat
        (out_dir / "e6_latency.json").write_text(json.dumps(lat, indent=2), encoding="utf-8")

    (out_dir / "full_eval_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print("ALL_EVAL_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
