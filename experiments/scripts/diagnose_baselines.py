"""Stage 1 diagnostic script: analyze failure modes of se3_pusher (and reference baselines)
under calm legacy vs realistic aerodynamics + Dryden turbulence + Domain Randomization.
"""
import json
import math
import sys
from pathlib import Path

_REPO = Path("/home/ubuntu/AerospaceRLBenchmark/aerospace-rl-benchmark")
if _REPO.exists():
    sys.path.insert(0, str(_REPO))
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "aerospace-rl-benchmark"))

import torch
from environments.vtol.env import QuadplaneWaypointsEnv
from algorithms.baselines.variants_quadplane import QuadplaneSE3PusherBaseline
from algorithms.baselines.baselines import _quat_to_R, _rot_to_rpy


def diagnose(label, env_kwargs, seeds=(2000,), num_envs=256):
    stats = dict(
        episodes=0,
        success=0,
        crash=0,
        oob=0,
        timeout=0,
        wp_sum=0.0,
        max_roll=[],
        max_pitch=[],
        mean_v=[],
        mean_quad_p2=[],
        mean_push_p2=[],
        sat_frac=[],
        fail_roll=[],
        fail_pitch=[],
        fail_v=[],
        fail_reason_crash_only=0,
        fail_reason_oob=0,
        ep_len_success=[],
    )
    for seed in seeds:
        torch.manual_seed(seed)
        env = QuadplaneWaypointsEnv(num_envs=num_envs, backend="gpu", seed=seed, **env_kwargs)
        ctl = QuadplaneSE3PusherBaseline(env)
        obs = env.get_observations()
        done_seen = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
        ep_max_r = torch.zeros(num_envs, device=env.device)
        ep_max_p = torch.zeros(num_envs, device=env.device)
        ep_qp2 = torch.zeros(num_envs, device=env.device)
        ep_pp2 = torch.zeros(num_envs, device=env.device)
        ep_v = torch.zeros(num_envs, device=env.device)
        ep_steps = torch.zeros(num_envs, device=env.device)
        ep_sat = torch.zeros(num_envs, device=env.device)
        for _ in range(1205):
            if done_seen.all():
                break
            act = ctl.actions(obs)
            active = ~done_seen
            col = (act[:, 3] + 1.0) * 0.5
            psh = (act[:, 7] + 1.0) * 0.5
            ep_qp2 += active * (col ** 2)
            ep_pp2 += active * (psh ** 2)
            ep_sat += active * (act.abs() >= 0.999).any(-1).float()
            o = obs["policy"].to(torch.float64)
            R = _quat_to_R(o[:, 3:7])
            roll, pitch, _ = _rot_to_rpy(R)
            v_norm = o[:, 7:10].norm(dim=-1)
            ep_max_r = torch.where(active, torch.maximum(ep_max_r, roll.abs().float()), ep_max_r)
            ep_max_p = torch.where(active, torch.maximum(ep_max_p, pitch.abs().float()), ep_max_p)
            ep_v += active * v_norm.float()
            ep_steps += active.float()
            prev_suc = env.completed_successes.clone()
            prev_ti = env.target_index.clone()
            prev_crashes = float(env.completed_metrics["crashes"].sum().item())
            prev_oob = float(env.completed_metrics["out_of_bounds"].sum().item())
            obs, _, term, trunc, _ = env.step(act)
            newly_done = (term | trunc) & active
            if newly_done.any():
                # Note: completed_metrics counts all envs finishing this step
                # Since we only care about first episode per env, track exact masks:
                suc = newly_done & (env.completed_successes > prev_suc)
                stats["episodes"] += int(newly_done.sum())
                stats["success"] += int(suc.sum())
                stats["crash"] += int((newly_done & term).sum())
                stats["timeout"] += int((newly_done & trunc & ~suc).sum())
                wp = torch.where(suc, torch.tensor(4, device=env.device), prev_ti)
                stats["wp_sum"] += float(wp[newly_done].sum())
                for idx in newly_done.nonzero(as_tuple=False).squeeze(-1).tolist():
                    s_len = max(float(ep_steps[idx]), 1.0)
                    stats["max_roll"].append(float(ep_max_r[idx]) * 57.2958)
                    stats["max_pitch"].append(float(ep_max_p[idx]) * 57.2958)
                    stats["mean_v"].append(float(ep_v[idx]) / s_len)
                    stats["mean_quad_p2"].append(float(ep_qp2[idx]) / s_len)
                    stats["mean_push_p2"].append(float(ep_pp2[idx]) / s_len)
                    stats["sat_frac"].append(float(ep_sat[idx]) / s_len)
                    if bool(suc[idx]):
                        stats["ep_len_success"].append(s_len / 40.0)
                    else:
                        stats["fail_roll"].append(float(ep_max_r[idx]) * 57.2958)
                        stats["fail_pitch"].append(float(ep_max_p[idx]) * 57.2958)
                        stats["fail_v"].append(float(ep_v[idx]) / s_len)
                done_seen |= newly_done
            ctl.reset_idx(term | trunc)
        stats["fail_reason_crash_only"] += int(env.completed_metrics["crashes"].sum().item())
        stats["fail_reason_oob"] += int(env.completed_metrics["out_of_bounds"].sum().item())
        env.close()

    n = max(stats["episodes"], 1)
    n_fail = max(len(stats["fail_roll"]), 1)
    n_suc = max(len(stats["ep_len_success"]), 1)
    out = dict(
        label=label,
        episodes=n,
        success_rate=round(stats["success"] / n, 4),
        term_rate=round(stats["crash"] / n, 4),
        timeout_rate=round(stats["timeout"] / n, 4),
        cum_ground_crashes=stats["fail_reason_crash_only"],
        cum_oob=stats["fail_reason_oob"],
        mean_wp=round(stats["wp_sum"] / n, 3),
        mean_time_s_suc=round(sum(stats["ep_len_success"]) / n_suc, 2),
        mean_v_mps=round(sum(stats["mean_v"]) / n, 2),
        mean_max_roll_deg=round(sum(stats["max_roll"]) / n, 1),
        mean_max_pitch_deg=round(sum(stats["max_pitch"]) / n, 1),
        fail_max_roll_deg=round(sum(stats["fail_roll"]) / n_fail, 1) if stats["fail_roll"] else 0.0,
        fail_max_pitch_deg=round(sum(stats["fail_pitch"]) / n_fail, 1) if stats["fail_pitch"] else 0.0,
        fail_mean_v_mps=round(sum(stats["fail_v"]) / n_fail, 2) if stats["fail_v"] else 0.0,
        mean_quad_u2=round(sum(stats["mean_quad_p2"]) / n, 4),
        mean_push_u2=round(sum(stats["mean_push_p2"]) / n, 4),
        mean_sat_frac=round(sum(stats["sat_frac"]) / n, 4),
    )
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    results = []
    cases = [
        ("legacy_calm", dict(aero="legacy", dryden=0.0, domain_randomize=None)),
        ("realistic_dryden03_dr", dict(aero="realistic", dryden=0.3, severity="moderate", domain_randomize=True)),
        ("realistic_wind5_dryden03_dr", dict(aero="realistic", steady_wind=(5.0, 0.0, 0.0), dryden=0.3, severity="moderate", domain_randomize=True)),
    ]
    for label, kw in cases:
        results.append(diagnose(label, kw))
    out_path = Path(__file__).resolve().parent / "diag_se3_pusher.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved -> {out_path}", flush=True)
