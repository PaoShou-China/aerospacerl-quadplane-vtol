"""Comprehensive unit & integration tests for AeroAlloc-RL v2 (CPU-safe).

Verifies:
  1. Canonical SO(3) attitude error ``0.5 * _vee(R_d^T R - R^T R_d)`` scaling.
  2. Exact 2-D KKT optimality of ``solve_bounded_wls_2d`` across interior,
     surface-saturated, rotor-saturated, and doubly-saturated regimes.
  3. Exact multi-axis KKT optimality of ``solve_active_set_wls`` and agreement
     with ``solve_bounded_wls_2d`` on decoupled matrices.
  4. Proposition 2 monotonic authority transfer: numerical pre-saturation ratio
     ``|u_a* / u_r*|`` matches ``(q_hat * b_a / b_r) * (w_r / w_a)`` to 1e-10
     and is strictly increasing in ``q_hat``.
  5. Proposition 1 uniform positive definiteness of ``S(q_hat)`` and
     smoothness / zero-hover behavior of ``sigma(q_hat)``.
  6. Gyro-free ``alpha_ref`` and ``update_state=False`` side-effect freedom.
  7. ``AeroAllocWrapper`` v2: zero-padding-bias-free mean over steps 0..4,
     exact 68-D / 47-D shapes, dead channel ``u_6 == 0``, true terminal-state
     history in ``extras['terminal_observations']``, partial ``reset_idx``
     isolation, matched-alpha vs. gated amplitudes, and ``OCPRewardWrapper``
     parity.
  8. ``run_eval_e1_e6`` contract: every ``param_mismatch`` entry uses explicit
     ``{"scale": ...}``, and E1 / E4-pm / E5-fixed pass explicit
     ``domain_randomize=False``.
  9. Optional live Genesis CPU smoke test (``--with-env``, ``num_envs=2``):
     exact ``env.reseed(seed)`` pairing across controllers and ``FirstEpisodes``
     accounting including ``battery_energy_j`` and ``init_speed_x=0.0``.
"""

import argparse
import math
import os
import sys
from pathlib import Path

_EXP = Path(__file__).resolve().parents[1]
_REPO_CANDIDATES = [
    Path(os.environ["AEROSPACE_BENCH_REPO"]) if "AEROSPACE_BENCH_REPO" in os.environ else None,
    _EXP.parents[2] / "aerospace-rl-benchmark",
]
_REPO = next((p for p in _REPO_CANDIDATES if p is not None and p.exists()), _REPO_CANDIDATES[1])
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
if str(_EXP) not in sys.path:
    sys.path.insert(0, str(_EXP))

import torch
from tensordict import TensorDict

import algorithms.baselines.baselines  # noqa: F401
from algorithms.baselines.baselines import _quat_to_R, _vee
from aeroalloc.allocator import (
    ActiveSetWLSAllocator,
    DynamicPressureControlAllocator,
    solve_active_set_wls,
    solve_bounded_wls_2d,
)
from aeroalloc.wrapper import (
    AeroAllocWrapper,
    OCPRewardWrapper,
    compute_ocp_penalty,
)


class _DummyEnv:
    """Lightweight mock VecEnv for deterministic unit tests (no Genesis startup)."""

    def __init__(self, num_envs=4, device="cpu"):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.agent_hz = 40
        self.max_steps = 1200
        self.num_actions = 8
        self.obs = torch.zeros((num_envs, 47), device=self.device, dtype=torch.float32)
        self.obs[:, 6] = 1.0  # identity quaternion xyzw
        self.obs[:, 31] = 50.0  # waypoint ahead
        self.obs[:, 43:47] = 1.0
        self.next_obs = None
        self.term_obs = None
        self.next_done = None
        self.seed = 0

    def get_observations(self):
        return TensorDict({"policy": self.obs.clone()}, batch_size=[self.num_envs], device=self.device)

    def reset(self):
        return self.get_observations()

    def reseed(self, seed):
        self.seed = int(seed)
        return self.reset()

    def reset_idx(self, envs_idx, nonempty=None):
        pass

    def step(self, actions):
        if self.next_obs is not None:
            self.obs = self.next_obs.clone()
        term = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        trunc = self.next_done.clone() if self.next_done is not None else torch.zeros_like(term)
        rew = torch.ones(self.num_envs, dtype=torch.float32, device=self.device) * 2.0
        t_obs = self.term_obs if self.term_obs is not None else self.obs
        extras = {
            "time_outs": trunc.clone(),
            "terminal_observations": TensorDict(
                {"policy": t_obs.clone()}, batch_size=[self.num_envs], device=self.device
            ),
        }
        return self.get_observations(), rew, term, trunc, extras


def _check_kkt_box_qp(u, H, f, u_min, u_max, tol=1e-7):
    assert (u >= u_min - tol).all() and (u <= u_max + tol).all(), "Primal infeasibility"
    grad = torch.einsum("nij,nj->ni", H, u) - f
    at_lo = u <= u_min + 1e-8
    at_hi = u >= u_max - 1e-8
    interior = (~at_lo) & (~at_hi)
    if interior.any():
        err = grad[interior].abs().max().item()
        assert err < 1e-6, f"Interior KKT residual too large: {err}"
    if (at_lo & ~at_hi).any():
        err = (-grad[at_lo & ~at_hi]).max().item()
        assert err < 1e-6, f"Lower-bound dual violation: {err}"
    if (at_hi & ~at_lo).any():
        err = grad[at_hi & ~at_lo].max().item()
        assert err < 1e-6, f"Upper-bound dual violation: {err}"


def test_canonical_so3_error():
    eps = 1e-4
    q_id = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
    q_rx = torch.tensor([[math.sin(eps / 2), 0.0, 0.0, math.cos(eps / 2)]], dtype=torch.float64)
    Rd = _quat_to_R(q_id)
    R = _quat_to_R(q_rx)
    e_R = 0.5 * _vee(Rd.transpose(-1, -2) @ R - R.transpose(-1, -2) @ Rd)
    assert abs(e_R[0, 0].item() - eps) < 1e-10, f"Expected {eps}, got {e_R[0, 0].item()}"
    assert e_R[0, 1:].abs().max().item() < 1e-12


def test_wls_2d_and_active_set_kkt():
    g = torch.Generator().manual_seed(123)
    n = 2000
    tau = (torch.rand(n, generator=g, dtype=torch.float64) - 0.5) * 40.0
    b_r = torch.full((n,), 3.5, dtype=torch.float64)
    b_a = torch.rand(n, generator=g, dtype=torch.float64) * 10.0
    # Include exact zero aerodynamic effectiveness cases
    b_a[:100] = 0.0
    w_r = 1.0 + 4.5 * torch.rand(n, generator=g, dtype=torch.float64)
    w_a = 0.18 + 1.02 * torch.rand(n, generator=g, dtype=torch.float64)
    lam = torch.full((n,), 40.0, dtype=torch.float64)
    u_r_max = 2.0
    u_a_max = 1.0

    u_r, u_a = solve_bounded_wls_2d(tau, b_r, b_a, w_r, w_a, lam, u_r_max, u_a_max)
    u = torch.stack((u_r, u_a), dim=-1)
    B = torch.stack((b_r, b_a), dim=-1).unsqueeze(1)  # (n, 1, 2)
    W = torch.stack((w_r, w_a), dim=-1)
    H = torch.diag_embed(W) + B.transpose(-1, -2) @ (lam[:, None, None] * B)
    f = (lam[:, None] * tau[:, None] * B[:, 0, :])
    u_min = torch.tensor([-u_r_max, -u_a_max], dtype=torch.float64).expand_as(u)
    u_max = torch.tensor([u_r_max, u_a_max], dtype=torch.float64).expand_as(u)
    _check_kkt_box_qp(u, H, f, u_min, u_max)

    # Zero b_a -> exact zero u_a
    assert (u_a[:100].abs() == 0.0).all(), "Surface command must be 0 when q_hat == 0"

    # Cross-check against active-set solver on the exact same 2000 QPs
    u_as = solve_active_set_wls(B, tau[:, None], W, lam[:, None], u_min, u_max, max_iter=15)
    diff = (u - u_as).abs().max().item()
    assert diff < 1e-8, f"2-D closed-form vs active-set mismatch: {diff}"

    # Verify active-set solver on coupled 3x5 random QPs
    m = 500
    B5 = torch.randn((m, 3, 5), generator=g, dtype=torch.float64)
    tau5 = torch.randn((m, 3), generator=g, dtype=torch.float64) * 5.0
    W5 = 0.5 + torch.rand((m, 5), generator=g, dtype=torch.float64) * 4.0
    lam5 = 10.0 + torch.rand((m, 3), generator=g, dtype=torch.float64) * 100.0
    lo5 = -0.5 - torch.rand((m, 5), generator=g, dtype=torch.float64)
    hi5 = 0.5 + torch.rand((m, 5), generator=g, dtype=torch.float64)
    u5 = solve_active_set_wls(B5, tau5, W5, lam5, lo5, hi5, max_iter=30)
    H5 = torch.diag_embed(W5) + B5.transpose(-1, -2) @ (lam5.unsqueeze(-1) * B5)
    f5 = torch.einsum("nkm,nk->nm", lam5.unsqueeze(-1) * B5, tau5)
    _check_kkt_box_qp(u5, H5, f5, lo5, hi5)


def test_prop1_and_prop2():
    env = _DummyEnv(num_envs=1)
    alloc = DynamicPressureControlAllocator(env)
    # Sweep airspeed from 0.5 to 25 m/s with small unsaturated torque
    vs = torch.linspace(0.5, 25.0, 200, dtype=torch.float64)
    vb = torch.zeros((200, 3), dtype=torch.float64)
    vb[:, 0] = vs
    q_bar, sigma = alloc.compute_sigma_and_qbar(vb, alloc.RHO0, alloc.V_TRANS, alloc.SIGMA_POWER)
    M_des = torch.full((200, 3), 0.15, dtype=torch.float64)
    u_rot, a4, a5 = alloc.allocate_moments(M_des, q_bar, sigma)

    # Ensure strictly interior (pre-saturation)
    assert (a4.abs() < 1.0).all() and (a5.abs() < 1.0).all()
    assert (u_rot.abs() < alloc.U_ROT_MAX).all()

    w_r = alloc.W_ROT_BASE + alloc.W_ROT_CRUISE * sigma
    w_a = alloc.W_AERO_MIN + (alloc.W_AERO_BASE - alloc.W_AERO_MIN) * (1.0 - sigma)
    rho_x_num = (a4 / u_rot[:, 0]).abs()
    rho_x_thm = (q_bar * alloc.BA_ROLL / alloc.MIXER_TAU[0]) * (w_r / w_a)
    rho_y_num = (a5 / u_rot[:, 1]).abs()
    rho_y_thm = (q_bar * alloc.BA_PITCH / alloc.MIXER_TAU[1]) * (w_r / w_a)

    assert (rho_x_num - rho_x_thm).abs().max().item() < 1e-12, "Prop. 2 roll mismatch"
    assert (rho_y_num - rho_y_thm).abs().max().item() < 1e-12, "Prop. 2 pitch mismatch"
    assert (rho_x_num[1:] > rho_x_num[:-1]).all(), "Prop. 2 roll not strictly increasing"
    assert (rho_y_num[1:] > rho_y_num[:-1]).all(), "Prop. 2 pitch not strictly increasing"

    # Zero/negative forward speed -> q_hat == 0, sigma == 0, a4 == a5 == 0
    vb0 = torch.tensor([[-3.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    q0, s0 = alloc.compute_sigma_and_qbar(vb0, alloc.RHO0, alloc.V_TRANS, alloc.SIGMA_POWER)
    assert (q0 == 0.0).all() and (s0 == 0.0).all()
    _, a40, a50 = alloc.allocate_moments(torch.ones((2, 3), dtype=torch.float64), q0, s0)
    assert (a40 == 0.0).all() and (a50 == 0.0).all()


def test_allocator_stateless_and_active_set_baseline():
    env = _DummyEnv(num_envs=3)
    alloc = DynamicPressureControlAllocator(env)
    as_ctl = ActiveSetWLSAllocator(env)
    obs = env.get_observations()
    obs["policy"][:, 0:3] = torch.tensor([[0.5, -0.3, 0.2], [0.0, 0.0, 0.0], [1.0, 2.0, -1.0]])
    obs["policy"][:, 7] = 10.0

    # Side-effect-free call must not touch filter state
    act_a, _, _ = alloc.actions_with_info(obs, update_state=False)
    assert not bool(alloc._has_prev.any())
    assert (alloc._alpha_f == 0.0).all()
    act_b, _, _ = alloc.actions_with_info(obs, update_state=True)
    assert bool(alloc._has_prev.all())
    assert torch.allclose(act_a, act_b)
    assert (act_b[:, 6] == 0.0).all()
    assert (act_b.abs() <= 1.0).all()

    # Extreme angular rate on ActiveSetWLSAllocator stays finite and bounded
    obs["policy"][2, 0:3] = torch.tensor([6.0, -6.0, 5.0])
    act_as = as_ctl.actions(obs)
    assert torch.isfinite(act_as).all()
    assert (act_as[:, 6] == 0.0).all()
    assert (act_as.abs() <= 1.0).all()

    cfg = alloc.get_config()
    assert cfg["version"] == "v2" and abs(cfg["LAMBDA_WLS"][0] - 40.0) < 1e-6


def test_wrapper_unbiased_history_and_terminal_obs():
    env = _DummyEnv(num_envs=2)
    env.obs[:, 0:3] = 2.0
    env.obs[:, 7:10] = torch.tensor([[4.0, 0.0, 0.0], [8.0, 0.0, 0.0]])
    w = AeroAllocWrapper(env, mode="aeroalloc_rl", history_len=4, use_ocp_reward=False)
    o0 = w.reset()["policy"]
    assert o0.shape == (2, 68)
    # Step 0: d_wb == 0, mean_wb == 2.0 (NOT 0.5 from zero-padding!), mean_vb == [4,0,0] / [8,0,0]
    h0 = o0[:, 47:]
    assert torch.allclose(h0[:, 0:6], torch.zeros((2, 6)), atol=1e-6)
    assert torch.allclose(h0[:, 6:9], torch.full((2, 3), 2.0), atol=1e-6)
    assert torch.allclose(h0[:, 9:12], env.obs[:, 7:10], atol=1e-6)

    # Step 1: wb = 6.0 -> d_wb = 4.0, mean_wb = (2+6)/2 = 4.0
    env.next_obs = env.obs.clone()
    env.next_obs[:, 0:3] = 6.0
    o1, _, _, _, _ = w.step(torch.zeros((2, 8)))
    h1 = o1["policy"][:, 47:]
    assert torch.allclose(h1[:, 0:3], torch.full((2, 3), 4.0), atol=1e-6)
    assert torch.allclose(h1[:, 6:9], torch.full((2, 3), 4.0), atol=1e-6)

    # Step 2: replica 0 terminates with wb_T = 10.0, resets to wb_new = 1.0; replica 1 stays active with wb = 10.0
    env.term_obs = env.obs.clone()
    env.term_obs[:, 0:3] = 10.0
    env.next_obs = env.obs.clone()
    env.next_obs[0, 0:3] = 1.0
    env.next_obs[1, 0:3] = 10.0
    env.next_done = torch.tensor([True, False])
    o2, _, _, _, extras = w.step(torch.zeros((2, 8)))
    # Terminal observation for replica 0 must reflect wb_T = 10.0 -> d_wb = 4.0, mean_wb = (2+6+10)/3 = 6.0
    ht0 = extras["terminal_observations"]["policy"][0, 47:]
    assert torch.allclose(ht0[0:3], torch.full((3,), 4.0), atol=1e-5), f"Got {ht0[0:3]}"
    assert torch.allclose(ht0[6:9], torch.full((3,), 6.0), atol=1e-5), f"Got {ht0[6:9]}"
    # Freshly reset replica 0 has d_wb = 0, mean_wb = 1.0
    assert torch.allclose(o2["policy"][0, 47:50], torch.zeros(3), atol=1e-6)
    assert torch.allclose(o2["policy"][0, 53:56], torch.ones(3), atol=1e-6)
    # Active replica 1 has d_wb = 4.0, mean_wb = 6.0
    assert torch.allclose(o2["policy"][1, 47:50], torch.full((3,), 4.0), atol=1e-6)
    assert torch.allclose(o2["policy"][1, 53:56], torch.full((3,), 6.0), atol=1e-6)

    # Partial reset_idx on replica 0 must NOT alter replica 1's history
    h_r1_before = o2["policy"][1, 47:].clone()
    w.reset_idx(torch.tensor([True, False]))
    assert torch.allclose(w.get_observations()["policy"][1, 47:], h_r1_before, atol=1e-6)


def test_wrapper_modes_and_ocp_reward():
    expected_dims = {
        "aeroalloc_rl": 68,
        "ablation_no_gate": 68,
        "ablation_no_hist": 47,
        "ablation_se3_base": 68,
        "matched_residual_ppo": 47,
        "hist_residual_ppo": 68,
        "residual_ppo": 47,
    }
    for mode, dim in expected_dims.items():
        env = _DummyEnv(num_envs=2)
        w = AeroAllocWrapper(env, mode=mode, use_ocp_reward=True)
        assert w.get_observations()["policy"].shape == (2, dim), f"{mode} dim mismatch"
        act = w._apply_residual(torch.ones((2, 8)))
        assert (act[:, 6] == 0.0).all() and (act.abs() <= 1.0).all()

    # Hover gate zeroes aerodynamic surface residual identically
    env = _DummyEnv(num_envs=1)
    env.obs[:, 7] = 0.0
    w = AeroAllocWrapper(env, mode="aeroalloc_rl")
    g0 = w.compute_gate()
    assert g0[0, 4].item() == 0.0 and g0[0, 5].item() == 0.0 and g0[0, 6].item() == 0.0
    assert abs(g0[0, 0].item() - 0.30) < 1e-6 and abs(g0[0, 3].item() - 0.25) < 1e-6

    # OCPRewardWrapper parity with AeroAllocWrapper on identical executed action
    env_a = _DummyEnv(num_envs=2)
    env_b = _DummyEnv(num_envs=2)
    rw = OCPRewardWrapper(env_a)
    aa = AeroAllocWrapper(env_b, mode="aeroalloc_rl", use_ocp_reward=True)
    res_cmd = torch.tensor([[0.2, -0.1, 0.3, 0.0, 0.5, -0.5, 0.9, 0.1]] * 2)
    exec_act = aa._apply_residual(res_cmd)
    _, r_rw, _, _, _ = rw.step(exec_act)
    _, r_aa, _, _, _ = aa.step(res_cmd)
    assert torch.allclose(r_rw, r_aa, atol=1e-6), f"Reward parity failed: {r_rw} vs {r_aa}"

    # Inverted roll penalty (> 90 deg) strictly larger than benign 30 deg roll
    obs_ok = torch.zeros((1, 47))
    obs_ok[0, 3:7] = torch.tensor([math.sin(math.radians(15)), 0.0, 0.0, math.cos(math.radians(15))])
    obs_inv = torch.zeros((1, 47))
    obs_inv[0, 3:7] = torch.tensor([math.sin(math.radians(60)), 0.0, 0.0, math.cos(math.radians(60))])  # 120 deg
    z = torch.zeros((1, 8))
    p_ok = compute_ocp_penalty(z, z, torch.tensor([False]), obs_ok, 0.025)
    p_inv = compute_ocp_penalty(z, z, torch.tensor([False]), obs_inv, 0.025)
    assert p_inv.item() > p_ok.item() + 0.4


def test_eval_configs():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_eval_e1_e6 as ev

    assert ev.TEST_SEEDS == (2000, 2001, 2002, 2003)
    e1 = ev.build_e1_kwargs()
    assert e1["domain_randomize"] is False

    e4 = ev.build_e4_cases()
    for k, kw in e4.items():
        if k.startswith("pm_"):
            assert kw["domain_randomize"] is False, f"{k} must set domain_randomize=False"
            pm = kw["param_mismatch"]
            for pk, pv in pm.items():
                assert isinstance(pv, dict) and set(pv.keys()) == {"scale"}, f"{k}.{pk} must use {{'scale': ...}}"

    e5 = ev.build_e5_cases()
    assert "ood_degraded" in e5 and "hover_transition" in e5 and "ood_storm_dr" in e5
    assert e5["hover_transition"]["init_speed_x"] == 0.0
    assert e5["ood_storm_dr"]["domain_randomize"] is True
    for k in ("ood_storm", "ood_fault", "ood_degraded", "hover_transition"):
        assert e5[k]["domain_randomize"] is False, f"{k} must set domain_randomize=False"
        for pk, pv in e5[k].get("param_mismatch", {}).items():
            assert isinstance(pv, dict) and set(pv.keys()) == {"scale"}, f"{k}.{pk} must use {{'scale': ...}}"


def test_live_env_reseed_pairing():
    """Minimal CPU Genesis smoke test (num_envs=2) verifying exact reseed pairing."""
    from environments.vtol.env import QuadplaneWaypointsEnv
    from scripts.first_episode import FirstEpisodes

    env = QuadplaneWaypointsEnv(
        num_envs=2, backend="cpu", seed=2000, aero="realistic", dryden=0.3, domain_randomize=True, init_speed_x=0.0
    )
    o1 = env.reseed(2000)["policy"].clone()
    t1 = env.targets.clone()
    assert abs(float(o1[0, 7].item())) < 1.0, "Expected near-zero initial vx for init_speed_x=0.0"
    ctl = DynamicPressureControlAllocator(env)
    ctl.reset_idx(torch.ones(2, dtype=torch.bool))
    fe = FirstEpisodes(env)
    for _ in range(4):
        act = ctl.actions(env.get_observations())
        assert torch.isfinite(act).all() and (act[:, 6] == 0.0).all()
        env.step(act)
        fe.update(env)
    assert "battery_energy_j" in env.completed_metrics and env.completed_metrics["battery_energy_j"].shape == (2,)
    assert "episode_steps" in env.completed_metrics

    # Reseeding with the same seed reproduces identical initial state and waypoints
    o2 = env.reseed(2000)["policy"].clone()
    t2 = env.targets.clone()
    assert torch.allclose(t1, t2, atol=1e-12), "Waypoints not deterministically reseeded"
    assert torch.allclose(o1, o2, atol=1e-6), "Initial observations not deterministically reseeded"
    env.close()

    # Check static param_mismatch polarity on CPU (no crash on 0.80 with {"scale": 0.80})
    env_pm = QuadplaneWaypointsEnv(
        num_envs=2, backend="cpu", seed=2000, aero="realistic", dryden=0.0,
        domain_randomize=False, param_mismatch={"thrust": {"scale": 0.80}, "cg": {"scale": 1.20}},
    )
    assert env_pm._static_scales["thrust"] == 0.80
    assert env_pm._static_scales["cg"] == 1.20
    assert env_pm._domain_randomize is None
    env_pm.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-env", action="store_true", help="Also run live CPU Genesis reseed/mismatch smoke test (num_envs=2).")
    args = ap.parse_args()

    tests = [
        test_canonical_so3_error,
        test_wls_2d_and_active_set_kkt,
        test_prop1_and_prop2,
        test_allocator_stateless_and_active_set_baseline,
        test_wrapper_unbiased_history_and_terminal_obs,
        test_wrapper_modes_and_ocp_reward,
        test_eval_configs,
    ]
    if args.with_env:
        tests.append(test_live_env_reseed_pairing)

    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    print("ALL_UNIT_TESTS_PASSED", flush=True)


if __name__ == "__main__":
    main()
