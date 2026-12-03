"""Unified E1-E6 held-out evaluation, robustness sweeps, latency benchmark & trajectory capture.

Evaluates all classical strong baselines (se3_pusher, dp_alloc_indi) and all
trained 5-seed checkpoints on disjoint held-out test seeds {2000, 2001, 2002, 2003}
(256 episodes per test evaluation = 1,280 held-out episodes per 5-seed method).
"""

import argparse
import copy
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

import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

from algorithms.train_utils import RslVecEnv, build_cfg
from algorithms.baselines.baselines import _quat_to_R, _rot_to_rpy
from environments.vtol.env import QuadplaneWaypointsEnv
from algorithms.baselines.variants_quadplane import QuadplaneSE3PusherBaseline
from aeroalloc.allocator import DynamicPressureControlAllocator
from aeroalloc.wrapper import AeroAllocWrapper

TEST_SEEDS = (2000, 2001, 2002, 2003)

METHOD_SPECS = {
    "se3_pusher": dict(kind="classical", cls=QuadplaneSE3PusherBaseline, wrapper=None),
    "dp_alloc_indi": dict(kind="classical", cls=DynamicPressureControlAllocator, wrapper=None),
    "ppo_scratch": dict(kind="learned", exp_id="EXP-002", wrapper=None),
    "bc_ppo": dict(kind="learned", exp_id="EXP-002", wrapper=None),
    "residual_ppo": dict(kind="learned", exp_id="EXP-002", wrapper="residual_ppo"),
    "aeroalloc_rl": dict(kind="learned", exp_id="EXP-002", wrapper="aeroalloc_rl"),
    "ablation_no_gate": dict(kind="learned", exp_id="EXP-003", wrapper="ablation_no_gate"),
    "ablation_no_hist": dict(kind="learned", exp_id="EXP-003", wrapper="ablation_no_hist"),
    "ablation_se3_base": dict(kind="learned", exp_id="EXP-003", wrapper="ablation_se3_base"),
}


def _load_policy(ckpt_path, env_obj):
    cfg = build_cfg(
        lr_schedule="fixed",
        learning_rate=3e-4,
        num_steps_per_env=64,
        num_learning_epochs=10,
        entropy_coef=0.0,
        value_loss_coef=0.5,
    )
    runner = OnPolicyRunner(RslVecEnv(env_obj), copy.deepcopy(cfg), log_dir=None, device=str(env_obj.device))
    runner.load(str(ckpt_path))
    policy = runner.get_inference_policy(device=str(env_obj.device))
    return policy, runner


@torch.no_grad()
def rollout_once(base_env, method, ckpt_path=None, record_traj=False):
    spec = METHOD_SPECS[method]
    n = base_env.num_envs
    d = base_env.device

    if spec["kind"] == "classical":
        env_obj = base_env
        ctl = spec["cls"](base_env)
        obs = base_env.reset()
        ctl.reset_idx(torch.ones(n, dtype=torch.bool, device=d))
        policy = None
    else:
        env_obj = AeroAllocWrapper(base_env, mode=spec["wrapper"]) if spec["wrapper"] else base_env
        obs = env_obj.reset()
        policy, _ = _load_policy(ckpt_path, env_obj)
        ctl = None

    done_seen = torch.zeros(n, dtype=torch.bool, device=d)
    ep_max_r = torch.zeros(n, device=d)
    ep_max_p = torch.zeros(n, device=d)
    ep_qp2 = torch.zeros(n, device=d)
    ep_qp3 = torch.zeros(n, device=d)
    ep_pp2 = torch.zeros(n, device=d)
    ep_pp3 = torch.zeros(n, device=d)
    ep_surf = torch.zeros(n, device=d)
    ep_du = torch.zeros(n, device=d)
    ep_v = torch.zeros(n, device=d)
    ep_steps = torch.zeros(n, device=d)
    prev_applied = torch.zeros((n, 8), device=d)

    stats = dict(
        episodes=0, success=0, crash=0, timeout=0, wp_sum=0.0,
        max_roll=[], max_pitch=[], mean_v=[],
        quad_u2=[], quad_u3=[], push_u2=[], push_u3=[],
        surf_abs=[], du_norm=[], time_s_suc=[],
    )
    traj = [] if record_traj else None

    for t in range(1205):
        if done_seen.all():
            break
        if spec["kind"] == "classical":
            act = ctl.actions(obs)
            applied = act
        else:
            act = policy(obs)
            applied = env_obj._apply_residual(act) if isinstance(env_obj, AeroAllocWrapper) else act.clamp(-1.0, 1.0)

        active = ~done_seen
        col = (applied[:, 3] + 1.0) * 0.5
        psh = (applied[:, 7] + 1.0) * 0.5
        ep_qp2 += active * (col ** 2)
        ep_qp3 += active * (col ** 3)
        ep_pp2 += active * (psh ** 2)
        ep_pp3 += active * (psh ** 3)
        ep_surf += active * (applied[:, 4].abs() + applied[:, 5].abs()) * 0.5
        if t > 0:
            ep_du += active * (applied - prev_applied).norm(dim=-1)
        prev_applied.copy_(applied)

        o = base_env.get_observations()["policy"].to(torch.float64)
        R = _quat_to_R(o[:, 3:7])
        roll, pitch, _ = _rot_to_rpy(R)
        v_norm = o[:, 7:10].norm(dim=-1)
        ep_max_r = torch.where(active, torch.maximum(ep_max_r, roll.abs().float()), ep_max_r)
        ep_max_p = torch.where(active, torch.maximum(ep_max_p, pitch.abs().float()), ep_max_p)
        ep_v += active * v_norm.float()
        ep_steps += active.float()

        if record_traj and not bool(done_seen[0]):
            _, sig0 = DynamicPressureControlAllocator.compute_sigma_and_qbar(o[:1, 7:10])
            traj.append(
                [
                    round(t / 40.0, 3),
                    round(float(o[0, 10]), 3),
                    round(float(o[0, 11]), 3),
                    round(float(o[0, 12]), 3),
                    round(float(v_norm[0]), 3),
                    round(float(roll[0]) * 57.2958, 2),
                    round(float(pitch[0]) * 57.2958, 2),
                    round(float(col[0]), 4),
                    round(float(psh[0]), 4),
                    round(float(applied[0, 4]), 4),
                    round(float(applied[0, 5]), 4),
                    round(float(sig0[0]), 4),
                ]
            )

        prev_suc = base_env.completed_successes.clone()
        prev_ti = base_env.target_index.clone()
        obs, _, term, trunc, _ = env_obj.step(act)
        newly_done = (term | trunc) & active
        if newly_done.any():
            suc = newly_done & (base_env.completed_successes > prev_suc)
            stats["episodes"] += int(newly_done.sum())
            stats["success"] += int(suc.sum())
            stats["crash"] += int((newly_done & term).sum())
            stats["timeout"] += int((newly_done & trunc & ~suc).sum())
            wp = torch.where(suc, torch.tensor(4, device=d), prev_ti)
            stats["wp_sum"] += float(wp[newly_done].sum())
            for idx in newly_done.nonzero(as_tuple=False).squeeze(-1).tolist():
                s_len = max(float(ep_steps[idx]), 1.0)
                stats["max_roll"].append(float(ep_max_r[idx]) * 57.2958)
                stats["max_pitch"].append(float(ep_max_p[idx]) * 57.2958)
                stats["mean_v"].append(float(ep_v[idx]) / s_len)
                stats["quad_u2"].append(float(ep_qp2[idx]) / s_len)
                stats["quad_u3"].append(float(ep_qp3[idx]) / s_len)
                stats["push_u2"].append(float(ep_pp2[idx]) / s_len)
                stats["push_u3"].append(float(ep_pp3[idx]) / s_len)
                stats["surf_abs"].append(float(ep_surf[idx]) / s_len)
                stats["du_norm"].append(float(ep_du[idx]) / max(s_len - 1.0, 1.0))
                if bool(suc[idx]):
                    stats["time_s_suc"].append(s_len / 40.0)
            done_seen |= newly_done
        if ctl is not None:
            ctl.reset_idx(term | trunc)

    m = max(stats["episodes"], 1)
    ms = max(len(stats["time_s_suc"]), 1)
    summary = dict(
        episodes=m,
        success_rate=round(stats["success"] / m, 4),
        crash_rate=round(stats["crash"] / m, 4),
        timeout_rate=round(stats["timeout"] / m, 4),
        mean_wp=round(stats["wp_sum"] / m, 3),
        time_s_suc=round(sum(stats["time_s_suc"]) / ms, 2) if stats["time_s_suc"] else 30.0,
        mean_v_mps=round(sum(stats["mean_v"]) / m, 2),
        peak_roll_deg=round(sum(stats["max_roll"]) / m, 1),
        peak_pitch_deg=round(sum(stats["max_pitch"]) / m, 1),
        quad_u2=round(sum(stats["quad_u2"]) / m, 4),
        quad_u3=round(sum(stats["quad_u3"]) / m, 4),
        push_u2=round(sum(stats["push_u2"]) / m, 4),
        push_u3=round(sum(stats["push_u3"]) / m, 4),
        power_idx=round((sum(stats["quad_u3"]) + sum(stats["push_u3"])) / m, 4),
        surf_abs=round(sum(stats["surf_abs"]) / m, 4),
        du_norm=round(sum(stats["du_norm"]) / m, 4),
    )
    return summary, traj


def evaluate_regime(regime_name, env_kwargs, methods, train_seeds, num_envs=256, eval_seed=2000, capture_traj=False):
    torch.manual_seed(eval_seed)
    env = QuadplaneWaypointsEnv(num_envs=num_envs, backend="gpu", seed=eval_seed, **env_kwargs)
    out = {}
    trajs = {}
    for method in methods:
        spec = METHOD_SPECS[method]
        if spec["kind"] == "classical":
            torch.manual_seed(eval_seed)
            summary, traj = rollout_once(env, method, record_traj=capture_traj)
            out[method] = dict(per_seed=[summary], mean=summary, std={k: 0.0 for k in summary})
            if capture_traj and traj is not None:
                trajs[method] = traj
            print(f"[{regime_name}] {method}: sr={summary['success_rate']:.4f} qu2={summary['quad_u2']:.4f} pidx={summary['power_idx']:.4f}", flush=True)
        else:
            per_seed = []
            for s in train_seeds:
                ckpt = _EXP / "results" / spec["exp_id"] / f"{method}_seed{s}" / "checkpoint.pt"
                if not ckpt.exists():
                    print(f"[WARN] missing {ckpt}", flush=True)
                    continue
                torch.manual_seed(eval_seed)
                summary, traj = rollout_once(env, method, ckpt_path=ckpt, record_traj=(capture_traj and s == train_seeds[0]))
                summary["train_seed"] = s
                per_seed.append(summary)
                if capture_traj and s == train_seeds[0] and traj is not None:
                    trajs[method] = traj
            if per_seed:
                keys = [k for k in per_seed[0] if k != "train_seed"]
                mean_d = {k: round(float(np.mean([r[k] for r in per_seed])), 4) for k in keys}
                std_d = {k: round(float(np.std([r[k] for r in per_seed], ddof=1 if len(per_seed) > 1 else 0)), 4) for k in keys}
                out[method] = dict(per_seed=per_seed, mean=mean_d, std=std_d)
                print(
                    f"[{regime_name}] {method} ({len(per_seed)} seeds): sr={mean_d['success_rate']:.4f}±{std_d['success_rate']:.4f} "
                    f"qu2={mean_d['quad_u2']:.4f} pidx={mean_d['power_idx']:.4f}",
                    flush=True,
                )
    env.close()
    return out, trajs


def bench_latency(train_seed=7):
    """E6: Measure 40 Hz single-sample (batch=1) inference latency on CPU and GPU."""
    results = {}
    for dev_name in ("cpu", "cuda"):
        if dev_name == "cuda" and not torch.cuda.is_available():
            continue
        dev = torch.device(dev_name)
        env = QuadplaneWaypointsEnv(num_envs=1, backend="cpu" if dev_name == "cpu" else "gpu", seed=2000)
        for method in ("se3_pusher", "dp_alloc_indi", "ppo_scratch", "residual_ppo", "aeroalloc_rl"):
            spec = METHOD_SPECS[method]
            if spec["kind"] == "classical":
                ctl = spec["cls"](env)
                obs = env.get_observations()
                fn = lambda: ctl.actions(obs)
            else:
                ckpt = _EXP / "results" / spec["exp_id"] / f"{method}_seed{train_seed}" / "checkpoint.pt"
                if not ckpt.exists():
                    continue
                env_obj = AeroAllocWrapper(env, mode=spec["wrapper"]) if spec["wrapper"] else env
                obs = env_obj.get_observations()
                policy, _ = _load_policy(ckpt, env_obj)
                if isinstance(env_obj, AeroAllocWrapper):
                    fn = lambda: env_obj._apply_residual(policy(obs))
                else:
                    fn = lambda: policy(obs)
            # Warmup
            for _ in range(50):
                _ = fn()
            if dev_name == "cuda":
                torch.cuda.synchronize()
            times_ms = []
            for _ in range(500):
                t0 = time.perf_counter()
                _ = fn()
                if dev_name == "cuda":
                    torch.cuda.synchronize()
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            arr = np.array(times_ms)
            results[f"{method}_{dev_name}"] = dict(
                mean_ms=round(float(arr.mean()), 4),
                p95_ms=round(float(np.percentile(arr, 95)), 4),
                p99_ms=round(float(np.percentile(arr, 99)), 4),
            )
        env.close()
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default="7,13,21,42,101")
    p.add_argument("--suite", default="e1,e2,e3,e4,e5,e6")
    args = p.parse_args()
    train_seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    suites = {s.strip().lower() for s in args.suite.split(",") if s.strip()}

    main_methods = ["se3_pusher", "dp_alloc_indi", "ppo_scratch", "bc_ppo", "residual_ppo", "aeroalloc_rl"]
    all_methods = main_methods + ["ablation_no_gate", "ablation_no_hist", "ablation_se3_base"]

    out_dir = _EXP / "results" / "eval_summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    full_report = {}

    if "e1" in suites:
        res, _ = evaluate_regime(
            "E1_legacy_calm",
            dict(aero="legacy", dryden=0.0, domain_randomize=None),
            main_methods,
            train_seeds,
            num_envs=256,
            eval_seed=2000,
        )
        full_report["E1_legacy_calm"] = res
        (out_dir / "e1_results.json").write_text(json.dumps(res, indent=2))

    if "e2" in suites or "e3" in suites:
        res, trajs = evaluate_regime(
            "E2_E3_realistic_dryden03_dr",
            dict(aero="realistic", dryden=0.3, severity="moderate", domain_randomize=True),
            all_methods,
            train_seeds,
            num_envs=256,
            eval_seed=2000,
            capture_traj=True,
        )
        full_report["E2_E3_realistic_dryden03_dr"] = res
        (out_dir / "e2_e3_results.json").write_text(json.dumps(res, indent=2))
        (out_dir / "trajectories_e2.json").write_text(json.dumps(trajs))

    if "e4" in suites:
        e4_cases = {
            "dryden_0.0": dict(aero="realistic", dryden=0.0, severity="moderate", domain_randomize=True),
            "dryden_0.6": dict(aero="realistic", dryden=0.6, severity="moderate", domain_randomize=True),
            "dryden_1.0": dict(aero="realistic", dryden=1.0, severity="moderate", domain_randomize=True),
            "wind_3mps": dict(aero="realistic", steady_wind=(3.0, 0.0, 0.0), dryden=0.3, severity="moderate", domain_randomize=True),
            "wind_5mps": dict(aero="realistic", steady_wind=(5.0, 0.0, 0.0), dryden=0.3, severity="moderate", domain_randomize=True),
            "wind_8mps": dict(aero="realistic", steady_wind=(8.0, 0.0, 0.0), dryden=0.3, severity="moderate", domain_randomize=True),
            "pm_mass_1.20": dict(aero="realistic", dryden=0.3, severity="moderate", domain_randomize=None, param_mismatch={"mass": 1.20}),
            "pm_thrust_0.80": dict(aero="realistic", dryden=0.3, severity="moderate", domain_randomize=None, param_mismatch={"thrust": 0.80}),
            "pm_cg_1.20": dict(aero="realistic", dryden=0.3, severity="moderate", domain_randomize=None, param_mismatch={"cg": 1.20}),
            "pm_delay_2": dict(aero="realistic", dryden=0.3, severity="moderate", domain_randomize=None, param_mismatch={"actuator_delay": 2.0}),
        }
        e4_out = {}
        for cname, kw in e4_cases.items():
            res, _ = evaluate_regime(f"E4_{cname}", kw, main_methods, train_seeds, num_envs=256, eval_seed=2001)
            e4_out[cname] = res
        full_report["E4_robustness"] = e4_out
        (out_dir / "e4_results.json").write_text(json.dumps(e4_out, indent=2))

    if "e5" in suites:
        e5_cases = {
            "ood_storm": dict(
                aero="realistic",
                steady_wind=(6.0, 2.0, 0.0),
                dryden=0.6,
                severity="moderate",
                domain_randomize=None,
                param_mismatch={"mass": 1.15, "thrust": 0.85},
            ),
            "ood_fault": dict(
                aero="realistic",
                dryden=0.4,
                severity="moderate",
                domain_randomize=None,
                param_mismatch={"actuator_asymmetry": 1.4, "actuator_deadband": 2.5, "cd0": 1.25},
            ),
            "ood_degraded": dict(
                aero="realistic",
                steady_wind=(7.0, 2.0, 0.0),
                dryden=0.5,
                severity="moderate",
                domain_randomize=None,
                param_mismatch={"mass": 1.20, "thrust": 0.70},
            ),
        }
        e5_out = {}
        for cname, kw in e5_cases.items():
            res, trajs = evaluate_regime(
                f"E5_{cname}", kw, main_methods, train_seeds, num_envs=256, eval_seed=2002, capture_traj=(cname == "ood_storm")
            )
            e5_out[cname] = res
            if cname == "ood_storm":
                (out_dir / "trajectories_ood_storm.json").write_text(json.dumps(trajs))
        full_report["E5_ood"] = e5_out
        (out_dir / "e5_results.json").write_text(json.dumps(e5_out, indent=2))

    if "e6" in suites:
        lat = bench_latency(train_seed=train_seeds[0])
        full_report["E6_latency"] = lat
        (out_dir / "e6_latency.json").write_text(json.dumps(lat, indent=2))

    (out_dir / "full_eval_report.json").write_text(json.dumps(full_report, indent=2))
    print("ALL_EVAL_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
