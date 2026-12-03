"""Unit tests + head-to-head GPU verification of dp_alloc_indi vs se3_pusher."""
import json
import sys
from pathlib import Path

_REPO = Path("/home/ubuntu/AerospaceRLBenchmark/aerospace-rl-benchmark")
_EXP = Path("/home/ubuntu/AerospaceRLBenchmark/papers/quadplane_vtol/experiments")
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_EXP))

import torch
from environments.vtol.env import QuadplaneWaypointsEnv
from algorithms.baselines.baselines import _quat_to_R, _rot_to_rpy
from aeroalloc.allocator import DynamicPressureControlAllocator
from aeroalloc.wrapper import AeroAllocWrapper


def eval_controller(label, env_kwargs, num_envs=256, seed=2000):
    torch.manual_seed(seed)
    env = QuadplaneWaypointsEnv(num_envs=num_envs, backend="gpu", seed=seed, **env_kwargs)
    ctl = DynamicPressureControlAllocator(env)
    obs = env.get_observations()
    done_seen = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
    ep_max_r = torch.zeros(num_envs, device=env.device)
    ep_max_p = torch.zeros(num_envs, device=env.device)
    ep_qp2 = torch.zeros(num_envs, device=env.device)
    ep_qp3 = torch.zeros(num_envs, device=env.device)
    ep_pp2 = torch.zeros(num_envs, device=env.device)
    ep_pp3 = torch.zeros(num_envs, device=env.device)
    ep_surf = torch.zeros(num_envs, device=env.device)
    ep_v = torch.zeros(num_envs, device=env.device)
    ep_steps = torch.zeros(num_envs, device=env.device)

    stats = dict(episodes=0, success=0, crash=0, timeout=0, wp_sum=0.0,
                 max_roll=[], max_pitch=[], mean_v=[], quad_u2=[], quad_u3=[],
                 push_u2=[], push_u3=[], surf_abs=[], time_s_suc=[])

    for _ in range(1205):
        if done_seen.all():
            break
        act = ctl.actions(obs)
        assert torch.isfinite(act).all(), "Non-finite action!"
        assert (act[:, 6] == 0.0).all(), "Dead channel a6 non-zero!"
        active = ~done_seen
        col = (act[:, 3] + 1.0) * 0.5
        psh = (act[:, 7] + 1.0) * 0.5
        ep_qp2 += active * (col ** 2)
        ep_qp3 += active * (col ** 3)
        ep_pp2 += active * (psh ** 2)
        ep_pp3 += active * (psh ** 3)
        ep_surf += active * (act[:, 4].abs() + act[:, 5].abs()) * 0.5
        o = obs["policy"].to(torch.float64)
        R = _quat_to_R(o[:, 3:7])
        roll, pitch, _ = _rot_to_rpy(R)
        ep_max_r = torch.where(active, torch.maximum(ep_max_r, roll.abs().float()), ep_max_r)
        ep_max_p = torch.where(active, torch.maximum(ep_max_p, pitch.abs().float()), ep_max_p)
        ep_v += active * o[:, 7:10].norm(dim=-1).float()
        ep_steps += active.float()

        prev_suc = env.completed_successes.clone()
        prev_ti = env.target_index.clone()
        obs, _, term, trunc, _ = env.step(act)
        newly_done = (term | trunc) & active
        if newly_done.any():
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
                stats["quad_u2"].append(float(ep_qp2[idx]) / s_len)
                stats["quad_u3"].append(float(ep_qp3[idx]) / s_len)
                stats["push_u2"].append(float(ep_pp2[idx]) / s_len)
                stats["push_u3"].append(float(ep_pp3[idx]) / s_len)
                stats["surf_abs"].append(float(ep_surf[idx]) / s_len)
                if bool(suc[idx]):
                    stats["time_s_suc"].append(s_len / 40.0)
            done_seen |= newly_done
        ctl.reset_idx(term | trunc)

    # Quick wrapper unit test on same env before closing
    if label == "legacy_calm":
        for mode, exp_dim in [("aeroalloc_rl", 68), ("ablation_no_gate", 68),
                              ("ablation_no_hist", 47), ("ablation_se3_base", 68),
                              ("residual_ppo", 47)]:
            w = AeroAllocWrapper(env, mode=mode)
            wo = w.reset()
            assert wo["policy"].shape == (num_envs, exp_dim), f"{mode} shape mismatch"
            z = torch.zeros((num_envs, 8), device=env.device)
            wo2, rew, t, tr, ex = w.step(z)
            assert wo2["policy"].shape == (num_envs, exp_dim)
            assert torch.isfinite(wo2["policy"]).all()
        print("UNIT_TESTS_PASSED", flush=True)

    env.close()
    n = max(stats["episodes"], 1)
    ns = max(len(stats["time_s_suc"]), 1)
    out = dict(
        method="dp_alloc_indi",
        label=label,
        episodes=n,
        success_rate=round(stats["success"] / n, 4),
        crash_rate=round(stats["crash"] / n, 4),
        timeout_rate=round(stats["timeout"] / n, 4),
        mean_wp=round(stats["wp_sum"] / n, 3),
        mean_time_s_suc=round(sum(stats["time_s_suc"]) / ns, 2),
        mean_v_mps=round(sum(stats["mean_v"]) / n, 2),
        mean_max_roll_deg=round(sum(stats["max_roll"]) / n, 1),
        mean_max_pitch_deg=round(sum(stats["max_pitch"]) / n, 1),
        mean_quad_u2=round(sum(stats["quad_u2"]) / n, 4),
        mean_quad_u3=round(sum(stats["quad_u3"]) / n, 4),
        mean_push_u2=round(sum(stats["push_u2"]) / n, 4),
        mean_push_u3=round(sum(stats["push_u3"]) / n, 4),
        mean_surf_abs=round(sum(stats["surf_abs"]) / n, 4),
    )
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    cases = [
        ("legacy_calm", dict(aero="legacy", dryden=0.0, domain_randomize=None)),
        ("realistic_dryden03_dr", dict(aero="realistic", dryden=0.3, severity="moderate", domain_randomize=True)),
        ("realistic_wind5_dryden03_dr", dict(aero="realistic", steady_wind=(5.0, 0.0, 0.0), dryden=0.3, severity="moderate", domain_randomize=True)),
    ]
    res = [eval_controller(lbl, kw) for lbl, kw in cases]
    out_p = _EXP / "results" / "verify_dp_alloc_indi.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print("DONE_VERIFY", flush=True)
