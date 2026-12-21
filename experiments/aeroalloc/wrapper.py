"""M2: Authority-Gated History-Conditioned Residual Wrapper (AeroAlloc-RL, v2),
OCP-aligned reward wrapper, and controlled ablation / fair-baseline wrappers.

Single source of truth for the v2 gating schedule (matches Section III-B and
Table I of the manuscript identically). All wrappers operate strictly outside the
upstream benchmark environment, preserving its dynamics, 47-D base observation
contract, and 8-D action contract untouched.
"""

import math
import torch
from tensordict import TensorDict

import algorithms.baselines.baselines  # ensure baselines initializes before variants_quadplane
from algorithms.baselines.baselines import _quat_to_R, _rot_to_rpy
from algorithms.baselines.variants_quadplane import QuadplaneSE3PusherBaseline
from environments.common.spaces import Box
from .allocator import DynamicPressureControlAllocator


# --------------------------------------------------------------------------- #
# OCP-aligned training reward penalty (matches Eq. (10) in main.tex)
# --------------------------------------------------------------------------- #
DEFAULT_OCP_REWARD_CFG = dict(
    c_quad=1.5,          # s^-1, multiplies u_tilde_3^3 * dt
    c_push=1.0,          # s^-1, multiplies u_tilde_7^3 * dt
    c_delta=5.0,         # s^-1, multiplies ||u_t - u_{t-1}||_2^2 * dt
    c_att=8.0,           # s^-1, multiplies ((|phi|-phi_soft)_+^2 + (|theta|-theta_soft)_+^2) * dt
    c_inv=20.0,          # s^-1, multiplies 1[R_{22} < 0] * dt (gimbal-lock-free inversion)
    phi_soft_deg=50.0,   # deg, soft roll threshold (benign turns unpenalized)
    theta_soft_deg=35.0, # deg, soft pitch threshold
)


def compute_ocp_penalty(applied, prev_applied, has_prev, obs_policy, dt, cfg=None):
    """Compute per-replica per-step OCP penalty (>= 0) on the executed action.

    Uses only the executed normalized action ``applied`` in ``[-1, 1]^8`` and
    the post-step causal policy observation ``obs_policy`` (quaternion in
    ``[:, 3:7]``, ``xyzw`` order). At episode start (``has_prev == False``),
    the action-step difference is masked to zero so reset transitions are never
    penalized.
    """
    c = DEFAULT_OCP_REWARD_CFG if cfg is None else {**DEFAULT_OCP_REWARD_CFG, **cfg}
    col = (applied[:, 3] + 1.0) * 0.5
    psh = (applied[:, 7] + 1.0) * 0.5
    du = torch.where(has_prev[:, None], applied - prev_applied, torch.zeros_like(applied))
    du_sq = (du * du).sum(dim=-1)

    q = obs_policy[:, 3:7].to(torch.float64)
    R = _quat_to_R(q)
    roll, pitch, _ = _rot_to_rpy(R)
    abs_roll = roll.abs().to(torch.float32)
    abs_pitch = pitch.abs().to(torch.float32)
    phi_soft = math.radians(float(c["phi_soft_deg"]))
    theta_soft = math.radians(float(c["theta_soft_deg"]))
    att_excess = (abs_roll - phi_soft).clamp_min(0.0).square() + (
        abs_pitch - theta_soft
    ).clamp_min(0.0).square()
    # Gimbal-lock-free inversion indicator: R[2, 2] = b3 . e3 < 0.
    inv_flag = (R[:, 2, 2] < 0.0).to(torch.float32)

    rate = (
        float(c["c_quad"]) * (col * col * col)
        + float(c["c_push"]) * (psh * psh * psh)
        + float(c["c_delta"]) * du_sq
        + float(c["c_att"]) * att_excess
        + float(c["c_inv"]) * inv_flag
    )
    return (rate * float(dt)).to(torch.float32)


class OCPRewardWrapper:
    """Minimal reward wrapper for non-residual baselines (e.g., ``energy_ppo``).

    Subtracts the identical OCP-aligned power/smoothness/attitude penalty as
    ``AeroAllocWrapper(..., use_ocp_reward=True)`` while leaving observations,
    actions, dynamics, and evaluation metrics 100% untouched.
    """

    VERSION = "v2"

    def __init__(self, env, ocp_reward_cfg=None, mode="energy_ppo"):
        self.__dict__["env"] = env
        self.mode = mode
        self.version = self.VERSION
        self.num_envs = env.num_envs
        self.device = env.device
        self.dt = 1.0 / float(getattr(env, "agent_hz", 40))
        self.ocp_reward_cfg = (
            dict(DEFAULT_OCP_REWARD_CFG)
            if ocp_reward_cfg is None
            else {**DEFAULT_OCP_REWARD_CFG, **ocp_reward_cfg}
        )
        self._prev_applied = torch.zeros((self.num_envs, 8), device=self.device, dtype=torch.float32)
        self._has_prev_act = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self._wrapped_returns = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        self.completed_wrapped_returns = torch.zeros(
            (self.num_envs,), device=self.device, dtype=torch.float32
        )

    def get_config(self):
        return dict(
            wrapper_class="OCPRewardWrapper",
            version=self.version,
            mode=self.mode,
            use_ocp_reward=True,
            ocp_reward_cfg=dict(self.ocp_reward_cfg),
        )

    def _reset_act_buf(self, mask):
        if mask is None or not bool(mask.any()):
            return
        m = mask.to(device=self.device, dtype=torch.bool)
        self._prev_applied.masked_fill_(m[:, None], 0.0)
        self._has_prev_act.masked_fill_(m, False)
        self._wrapped_returns.masked_fill_(m, 0.0)

    def reset(self):
        obs = self.env.reset()
        self._reset_act_buf(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))
        return obs

    def reseed(self, seed):
        obs = self.env.reseed(seed)
        self.completed_wrapped_returns.zero_()
        self._reset_act_buf(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))
        return obs

    def reset_idx(self, envs_idx, nonempty=None):
        self.env.reset_idx(envs_idx, nonempty=nonempty)
        self._reset_act_buf(envs_idx)

    def get_observations(self):
        return self.env.get_observations()

    def step(self, actions):
        applied = actions.to(device=self.device, dtype=torch.float32)
        applied = torch.where(torch.isfinite(applied), applied, torch.zeros_like(applied))
        applied = applied.clamp(-1.0, 1.0)
        applied[:, 6] = 0.0  # dead main-wing channel (matches AeroAllocWrapper._apply_residual)
        obs, rew, term, trunc, extras = self.env.step(applied)
        done = (term | trunc).to(device=self.device, dtype=torch.bool)
        obs_next_pol = obs["policy"]
        term_td = extras.get("terminal_observations")
        if term_td is not None:
            obs_post = torch.where(done[:, None], term_td["policy"], obs_next_pol)
        else:
            obs_post = obs_next_pol
        penalty = compute_ocp_penalty(
            applied, self._prev_applied, self._has_prev_act, obs_post, self.dt, self.ocp_reward_cfg
        )
        self._prev_applied.copy_(applied)
        self._has_prev_act.fill_(True)
        wrapped_rew = rew - penalty.to(rew.dtype)
        self._wrapped_returns += wrapped_rew.to(self._wrapped_returns.dtype)
        self.completed_wrapped_returns += torch.where(
            done, self._wrapped_returns, torch.zeros_like(self._wrapped_returns)
        )
        self._reset_act_buf(done)
        return obs, wrapped_rew, term, trunc, extras

    def __getattr__(self, name):
        return getattr(self.env, name)


class AeroAllocWrapper:
    """Project-local VecEnv wrapper implementing AeroAlloc-RL (v2), its
    controlled ablations, and fair residual-RL baselines.

    Supported modes:
      - ``aeroalloc_rl``:        M1 (dp_alloc) + 21-D causal history + dynamic-pressure gate G(q_hat)
      - ``ablation_no_gate``:    M1 (dp_alloc) + 21-D causal history + constant matched-alpha gate (no sigma)
      - ``ablation_no_hist``:    M1 (dp_alloc) + dynamic-pressure gate G(q_hat) + 47-D obs only
      - ``ablation_se3_base``:   se3_pusher base + 21-D causal history + dynamic-pressure gate G(q_hat)
      - ``matched_residual_ppo``: se3_pusher base + 47-D obs + constant matched-alpha gate (no sigma)
      - ``hist_residual_ppo``:   se3_pusher base + 21-D causal history + constant matched-alpha gate
      - ``residual_ppo``:        se3_pusher base + 47-D obs + unstructured additive residual (alpha = 1.0)
    """

    VERSION = "v2"

    # Single source of truth: v2 physical authority gating scales
    ALPHA_OMEGA = 0.30   # max rotor-rate residual at hover (u0-u2)
    ETA_OMEGA = 0.55     # smooth rotor-rate residual taper as sigma -> 1
    ALPHA_QUAD = 0.25    # max quad collective residual at hover (u3)
    ETA_QUAD = 0.65      # smooth quad collective taper as sigma -> 1 (preserves wing-lift offload)
    ALPHA_AERO = 0.70    # max aerodynamic surface residual at cruise (u4-u5, scaled by sigma)
    ALPHA_PUSH = 0.25    # forward axial thruster residual (u7)
    UNIFORM_ALPHA = 0.50 # retained legacy reference scalar (unused in matched-alpha modes)

    VALID_MODES = (
        "aeroalloc_rl",
        "ablation_no_gate",
        "ablation_no_hist",
        "ablation_se3_base",
        "matched_residual_ppo",
        "hist_residual_ppo",
        "residual_ppo",
    )

    def __init__(self, env, mode="aeroalloc_rl", history_len=4, use_ocp_reward=False, ocp_reward_cfg=None):
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unknown AeroAllocWrapper mode {mode!r}; expected one of {self.VALID_MODES}")
        self.__dict__["env"] = env
        self.version = self.VERSION
        self.mode = mode
        self.history_len = int(history_len)
        self.use_m1 = mode in ("aeroalloc_rl", "ablation_no_gate", "ablation_no_hist")
        self.use_gating = mode in ("aeroalloc_rl", "ablation_no_hist", "ablation_se3_base")
        self.use_matched_alpha = mode in ("ablation_no_gate", "matched_residual_ppo", "hist_residual_ppo")
        self.use_history = mode in ("aeroalloc_rl", "ablation_no_gate", "ablation_se3_base", "hist_residual_ppo")
        self.unstructured_residual = (mode == "residual_ppo")

        self.use_ocp_reward = bool(use_ocp_reward)
        self.ocp_reward_cfg = (
            dict(DEFAULT_OCP_REWARD_CFG)
            if ocp_reward_cfg is None
            else {**DEFAULT_OCP_REWARD_CFG, **ocp_reward_cfg}
        )
        self.dt = 1.0 / float(getattr(env, "agent_hz", 40))

        if self.use_m1:
            self.base_ctrl = DynamicPressureControlAllocator(env)
        else:
            self.base_ctrl = QuadplaneSE3PusherBaseline(env)

        self.num_envs = env.num_envs
        self.device = env.device
        self._matched_gate_vec = torch.tensor(
            (
                self.ALPHA_OMEGA,
                self.ALPHA_OMEGA,
                self.ALPHA_OMEGA,
                self.ALPHA_QUAD,
                self.ALPHA_AERO,
                self.ALPHA_AERO,
                0.0,
                self.ALPHA_PUSH,
            ),
            device=self.device,
            dtype=torch.float32,
        )
        self._init_buffers()

    def get_config(self):
        """Return complete wrapper + allocator configuration for config.json provenance."""
        cfg = dict(
            wrapper_class="AeroAllocWrapper",
            version=self.version,
            mode=self.mode,
            history_len=self.history_len,
            use_m1=self.use_m1,
            use_gating=self.use_gating,
            use_matched_alpha=self.use_matched_alpha,
            use_history=self.use_history,
            unstructured_residual=self.unstructured_residual,
            ALPHA_OMEGA=self.ALPHA_OMEGA,
            ETA_OMEGA=self.ETA_OMEGA,
            ALPHA_QUAD=self.ALPHA_QUAD,
            ETA_QUAD=self.ETA_QUAD,
            ALPHA_AERO=self.ALPHA_AERO,
            ALPHA_PUSH=self.ALPHA_PUSH,
            use_ocp_reward=self.use_ocp_reward,
            ocp_reward_cfg=dict(self.ocp_reward_cfg) if self.use_ocp_reward else None,
        )
        if hasattr(self.base_ctrl, "get_config"):
            cfg["base_ctrl"] = self.base_ctrl.get_config()
        else:
            cfg["base_ctrl"] = {"name": getattr(self.base_ctrl, "name", type(self.base_ctrl).__name__)}
        return cfg

    def _init_buffers(self):
        n = self.num_envs
        d = self.device
        self._wb_hist = torch.zeros((n, self.history_len, 3), device=d, dtype=torch.float32)
        self._vb_hist = torch.zeros((n, self.history_len, 3), device=d, dtype=torch.float32)
        self._prev_wb = torch.zeros((n, 3), device=d, dtype=torch.float32)
        self._prev_vb = torch.zeros((n, 3), device=d, dtype=torch.float32)
        self._hist_count = torch.zeros((n,), device=d, dtype=torch.long)
        self._last_base_act = torch.zeros((n, 8), device=d, dtype=torch.float32)
        self._last_sigma = torch.zeros((n,), device=d, dtype=torch.float32)
        self._last_base_obs_pol = torch.zeros((n, 47), device=d, dtype=torch.float32)
        self._prev_applied = torch.zeros((n, 8), device=d, dtype=torch.float32)
        self._has_prev_act = torch.zeros((n,), device=d, dtype=torch.bool)
        self._wrapped_returns = torch.zeros((n,), device=d, dtype=torch.float32)
        self.completed_wrapped_returns = torch.zeros((n,), device=d, dtype=torch.float32)
        self._last_obs_td = None
        all_mask = torch.ones(n, dtype=torch.bool, device=d)
        self._refresh_from_env(reset_mask=all_mask)

    def _as_bool_mask(self, mask):
        if mask is None:
            return None
        m = torch.as_tensor(mask, device=self.device)
        if m.dtype == torch.bool:
            return m.reshape(self.num_envs)
        out = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        out[m.reshape(-1).to(torch.long)] = True
        return out

    def _reset_buffers(self, mask):
        m = self._as_bool_mask(mask)
        if m is None or not bool(m.any()):
            return
        self.base_ctrl.reset_idx(m)
        self._wb_hist.masked_fill_(m[:, None, None], 0.0)
        self._vb_hist.masked_fill_(m[:, None, None], 0.0)
        self._prev_wb.masked_fill_(m[:, None], 0.0)
        self._prev_vb.masked_fill_(m[:, None], 0.0)
        self._hist_count.masked_fill_(m, 0)
        self._prev_applied.masked_fill_(m[:, None], 0.0)
        self._has_prev_act.masked_fill_(m, False)
        self._wrapped_returns.masked_fill_(m, 0.0)

    def _compute_base_and_sigma(self, base_obs_td, update_state=True):
        if self.use_m1:
            base_act, _, sigma = self.base_ctrl.actions_with_info(base_obs_td, update_state=update_state)
        else:
            base_act = self.base_ctrl.actions(base_obs_td)
            vb = base_obs_td["policy"][:, 7:10]
            _, sigma = DynamicPressureControlAllocator.compute_sigma_and_qbar(vb)
            sigma = sigma.to(torch.float32)
        return base_act, sigma

    def _compute_history_features(self, pol, base_act, sigma, mutate=True, update_mask=None):
        """Construct the 21-D unbiased causal history vector ``h_t``.

        Uses ``min(t + 1, history_len)`` as the averaging denominator so the
        first ``history_len - 1`` frames of every episode suffer zero
        zero-padding attenuation bias. When ``mutate=False``, buffers are left
        untouched (used for terminal-observation bootstrapping).
        """
        wb = pol[:, :3]
        vb = pol[:, 7:10]
        valid = self._hist_count > 0
        d_wb = torch.where(valid[:, None], wb - self._prev_wb, torch.zeros_like(wb))
        d_vb = torch.where(valid[:, None], vb - self._prev_vb, torch.zeros_like(vb))

        rolled_wb = torch.cat((self._wb_hist[:, 1:, :], wb[:, None, :]), dim=1)
        rolled_vb = torch.cat((self._vb_hist[:, 1:, :], vb[:, None, :]), dim=1)
        new_count = (self._hist_count + 1).clamp_max(self.history_len)
        denom = new_count.to(torch.float32)[:, None].clamp_min(1.0)
        mean_wb = rolled_wb.sum(dim=1) / denom
        mean_vb = rolled_vb.sum(dim=1) / denom

        if mutate:
            if update_mask is None:
                self._wb_hist.copy_(rolled_wb)
                self._vb_hist.copy_(rolled_vb)
                self._prev_wb.copy_(wb)
                self._prev_vb.copy_(vb)
                self._hist_count.copy_(new_count)
            else:
                um = update_mask
                self._wb_hist.copy_(torch.where(um[:, None, None], rolled_wb, self._wb_hist))
                self._vb_hist.copy_(torch.where(um[:, None, None], rolled_vb, self._vb_hist))
                self._prev_wb.copy_(torch.where(um[:, None], wb, self._prev_wb))
                self._prev_vb.copy_(torch.where(um[:, None], vb, self._prev_vb))
                self._hist_count.copy_(torch.where(um, new_count, self._hist_count))
                # Preserve unchanged rows' mean/diff when called from partial reset_idx
                if self._last_obs_td is not None:
                    h_new = torch.cat((d_wb, d_vb, mean_wb, mean_vb, base_act, sigma[:, None]), dim=-1)
                    h_old = self._last_obs_td["policy"][:, pol.shape[-1]:]
                    return torch.where(um[:, None], h_new, h_old)

        return torch.cat((d_wb, d_vb, mean_wb, mean_vb, base_act, sigma[:, None]), dim=-1)

    def _refresh_from_obs(self, base_obs_td, reset_mask=None, update_mask=None):
        """Refresh allocator output, gating scalar, and observation cache from ``base_obs_td``."""
        rm = self._as_bool_mask(reset_mask)
        um = self._as_bool_mask(update_mask)
        if rm is not None:
            self._reset_buffers(rm)

        pol = base_obs_td["policy"]
        if pol.shape[-1] != self._last_base_obs_pol.shape[-1]:
            self._last_base_obs_pol = pol.clone()
        else:
            self._last_base_obs_pol.copy_(pol)

        if um is None:
            base_act, sigma = self._compute_base_and_sigma(base_obs_td, update_state=True)
            self._last_base_act.copy_(base_act)
            self._last_sigma.copy_(sigma)
        else:
            # Partial reset_idx: do not mutate M1's LPF state for non-reset replicas
            if self.use_m1:
                prev_wb_s = self.base_ctrl._prev_wb.clone()
                alpha_f_s = self.base_ctrl._alpha_f.clone()
                has_prev_s = self.base_ctrl._has_prev.clone()
            base_act_all, sigma_all = self._compute_base_and_sigma(base_obs_td, update_state=True)
            if self.use_m1:
                self.base_ctrl._prev_wb.copy_(torch.where(um[:, None], self.base_ctrl._prev_wb, prev_wb_s))
                self.base_ctrl._alpha_f.copy_(torch.where(um[:, None], self.base_ctrl._alpha_f, alpha_f_s))
                self.base_ctrl._has_prev.copy_(torch.where(um, self.base_ctrl._has_prev, has_prev_s))
            self._last_base_act.copy_(torch.where(um[:, None], base_act_all, self._last_base_act))
            self._last_sigma.copy_(torch.where(um, sigma_all, self._last_sigma))
            base_act = self._last_base_act
            sigma = self._last_sigma

        if not self.use_history:
            self._last_obs_td = TensorDict(
                {"policy": pol.clone()}, batch_size=base_obs_td.batch_size, device=self.device
            )
        else:
            h = self._compute_history_features(pol, base_act, sigma, mutate=True, update_mask=um)
            aug = torch.cat((pol, h), dim=-1)
            self._last_obs_td = TensorDict(
                {"policy": aug}, batch_size=base_obs_td.batch_size, device=self.device
            )
        return self._last_obs_td

    def _refresh_from_env(self, reset_mask=None, update_mask=None):
        base_obs = self.env.get_observations()
        return self._refresh_from_obs(base_obs, reset_mask=reset_mask, update_mask=update_mask)

    @property
    def observation_space(self):
        """Return the augmented observation space (68-D with history, else base env's)."""
        if not self.use_history:
            return self.env.observation_space
        dim = int(self._last_obs_td["policy"].shape[-1])
        return Box(
            low=-math.inf, high=math.inf, shape=(dim,), dtype=torch.float32, device=self.device
        )

    def get_observations(self):
        return self._last_obs_td

    def reset(self):
        self.env.reset()
        return self._refresh_from_env(
            reset_mask=torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        )

    def reseed(self, seed):
        """Deterministically reseed underlying env and synchronize wrapper buffers."""
        self.env.reseed(seed)
        self.completed_wrapped_returns.zero_()
        return self._refresh_from_env(
            reset_mask=torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        )

    def reset_idx(self, envs_idx, nonempty=None):
        self.env.reset_idx(envs_idx, nonempty=nonempty)
        m = self._as_bool_mask(envs_idx)
        if m is not None and bool(m.any()):
            self._refresh_from_env(reset_mask=m, update_mask=m)

    def compute_gate(self, sigma=None):
        """Return the ``(num_envs, 8)`` diagonal authority-gate vector."""
        if self.use_gating:
            sig = self._last_sigma if sigma is None else sigma
            g_w = self.ALPHA_OMEGA * (1.0 - self.ETA_OMEGA * sig)[:, None]
            g_q = self.ALPHA_QUAD * (1.0 - self.ETA_QUAD * sig)[:, None]
            g_a = (self.ALPHA_AERO * sig)[:, None]
            g_dead = torch.zeros((sig.shape[0], 1), device=self.device, dtype=torch.float32)
            g_p = torch.full((sig.shape[0], 1), self.ALPHA_PUSH, device=self.device, dtype=torch.float32)
            return torch.cat((g_w.expand(-1, 3), g_q, g_a.expand(-1, 2), g_dead, g_p), dim=-1)
        if self.use_matched_alpha:
            return self._matched_gate_vec.unsqueeze(0).expand(self.num_envs, -1)
        # Unstructured additive residual (alpha = 1.0, dead channel u6 = 0)
        gate = torch.ones((self.num_envs, 8), device=self.device, dtype=torch.float32)
        gate[:, 6] = 0.0
        return gate

    def _apply_residual(self, policy_actions):
        r = policy_actions.to(device=self.device, dtype=torch.float32)
        r = torch.where(torch.isfinite(r), r, torch.zeros_like(r))
        r = r.clamp(-1.0, 1.0)
        base = self._last_base_act
        gate = self.compute_gate()
        out = (base + gate * r).clamp(-1.0, 1.0)
        out[:, 6] = 0.0
        return out

    @torch.no_grad()
    def act_full_step(self, policy, base_obs_td=None):
        """Execute a complete 40 Hz inference step for accurate latency profiling:
        ``base_obs -> M1 allocator + history update -> policy(obs) -> _apply_residual``.

        Warning: this runs a full **stateful** inference step, mutating the
        allocator filter state, history ring buffers, and cached observation
        tensors. Do not combine it with ``step()`` on the same transition
        without resetting.
        """
        obs_td = (
            self._refresh_from_env()
            if base_obs_td is None
            else self._refresh_from_obs(base_obs_td)
        )
        res = policy(obs_td)
        return self._apply_residual(res)

    def _build_terminal_obs_td(self, term_base_td):
        """Build 68-D terminal observation using true terminal-step history (non-mutating)."""
        if not self.use_history:
            return term_base_td
        term_pol = term_base_td["policy"]
        base_act_T, sigma_T = self._compute_base_and_sigma(term_base_td, update_state=False)
        h_term = self._compute_history_features(term_pol, base_act_T, sigma_T, mutate=False)
        return TensorDict(
            {"policy": torch.cat((term_pol, h_term), dim=-1)},
            batch_size=term_pol.shape[:1],
            device=self.device,
        )

    def step(self, actions):
        applied = self._apply_residual(actions)
        obs_next, rew, term, trunc, extras = self.env.step(applied)
        done = (term | trunc).to(device=self.device, dtype=torch.bool)

        penalty = None
        if self.use_ocp_reward:
            obs_next_pol = obs_next["policy"]
            term_td = extras.get("terminal_observations")
            if term_td is not None:
                obs_post = torch.where(done[:, None], term_td["policy"], obs_next_pol)
            else:
                obs_post = obs_next_pol
            penalty = compute_ocp_penalty(
                applied,
                self._prev_applied,
                self._has_prev_act,
                obs_post,
                self.dt,
                self.ocp_reward_cfg,
            )

        # Update previous applied action before reset clears done rows
        self._prev_applied.copy_(applied)
        self._has_prev_act.fill_(True)

        # Construct true terminal-state history for rsl_rl timeout bootstrapping
        if "terminal_observations" in extras and extras["terminal_observations"] is not None:
            if self.use_history and bool(done.any()):
                extras = dict(extras)
                extras["terminal_observations"] = self._build_terminal_obs_td(
                    extras["terminal_observations"]
                )
            elif self.use_history:
                # Keep expected 68-D shape even when no replica terminated on this step
                extras = dict(extras)
                extras["terminal_observations"] = self._last_obs_td

        if penalty is not None:
            rew = rew - penalty.to(rew.dtype)
        self._wrapped_returns += rew.to(self._wrapped_returns.dtype)
        self.completed_wrapped_returns += torch.where(
            done, self._wrapped_returns, torch.zeros_like(self._wrapped_returns)
        )

        obs_td = self._refresh_from_env(reset_mask=done)
        return obs_td, rew, term, trunc, extras

    def __getattr__(self, name):
        return getattr(self.env, name)


def make_env_wrapper(mode="aeroalloc_rl", use_ocp_reward=False, ocp_reward_cfg=None, history_len=4):
    """Factory compatible with ``algorithms.train_utils.run_training(..., env_wrapper=...)``."""
    if mode is None:
        if not use_ocp_reward:
            return None
        def _wrap_rew(env):
            return OCPRewardWrapper(env, ocp_reward_cfg=ocp_reward_cfg)
        return _wrap_rew

    def _wrap(env):
        return AeroAllocWrapper(
            env,
            mode=mode,
            history_len=history_len,
            use_ocp_reward=use_ocp_reward,
            ocp_reward_cfg=ocp_reward_cfg,
        )
    return _wrap
