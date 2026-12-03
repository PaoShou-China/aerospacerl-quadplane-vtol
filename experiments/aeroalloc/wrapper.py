"""M2: Authority-Gated History-Conditioned Residual Wrapper (AeroAlloc-RL)
and controlled ablation / strong-baseline wrappers.

All wrappers operate strictly outside the benchmark env via `env_wrapper` in
`algorithms.train_utils.run_training()`, preserving the benchmark task dynamics,
47-D base observation contract, 8-D action contract, and telescoping task reward
100% untouched.
"""

import torch
from tensordict import TensorDict

import algorithms.baselines.baselines  # ensure baselines initializes before variants_quadplane
from algorithms.baselines.variants_quadplane import QuadplaneSE3PusherBaseline
from .allocator import DynamicPressureControlAllocator


class AeroAllocWrapper:
    """Project-local VecEnv wrapper implementing AeroAlloc-RL and its ablations.

    Supported modes:
      - ``aeroalloc_rl``:     M1 (dp_alloc_indi) + 21-D causal history + physical authority gating G(q_bar)
      - ``ablation_no_gate``: M1 (dp_alloc_indi) + 21-D causal history + uniform residual authority
      - ``ablation_no_hist``: M1 (dp_alloc_indi) + physical authority gating G(q_bar) + 47-D obs only
      - ``ablation_se3_base``: se3_pusher base + 21-D causal history + physical authority gating G(q_bar)
      - ``residual_ppo``:     se3_pusher base + 47-D obs only + unstructured additive residual (strong baseline)
    """

    # Physical authority gating scales (v2: hover-to-cruise tapered collective + tight rotor envelope)
    ALPHA_OMEGA = 0.30   # max rotor rate residual at hover
    ETA_OMEGA = 0.55     # smooth rotor rate residual taper as sigma -> 1
    ALPHA_QUAD = 0.25    # max quad collective residual at hover
    ETA_QUAD = 0.65      # smooth quad collective taper as sigma -> 1 (preserves wing-lift offloading)
    ALPHA_AERO = 0.70    # max aerodynamic surface residual at cruise (scaled by sigma)
    ALPHA_PUSH = 0.25    # tight pusher throttle residual
    UNIFORM_ALPHA = 0.50 # uniform scale for ablation_no_gate

    def __init__(self, env, mode="aeroalloc_rl", history_len=4):
        self.__dict__["env"] = env
        self.mode = mode
        self.history_len = history_len
        self.use_m1 = mode in ("aeroalloc_rl", "ablation_no_gate", "ablation_no_hist")
        self.use_gating = mode in ("aeroalloc_rl", "ablation_no_hist", "ablation_se3_base")
        self.use_history = mode in ("aeroalloc_rl", "ablation_no_gate", "ablation_se3_base")
        self.unstructured_residual = (mode == "residual_ppo")

        if self.use_m1:
            self.base_ctrl = DynamicPressureControlAllocator(env)
        else:
            self.base_ctrl = QuadplaneSE3PusherBaseline(env)

        self.num_envs = env.num_envs
        self.device = env.device
        self._init_buffers()

    def _init_buffers(self):
        n = self.num_envs
        d = self.device
        self._wb_hist = torch.zeros((n, self.history_len, 3), device=d, dtype=torch.float32)
        self._vb_hist = torch.zeros((n, self.history_len, 3), device=d, dtype=torch.float32)
        self._prev_wb = torch.zeros((n, 3), device=d, dtype=torch.float32)
        self._prev_vb = torch.zeros((n, 3), device=d, dtype=torch.float32)
        self._valid_hist = torch.zeros((n,), device=d, dtype=torch.bool)
        self._last_base_act = torch.zeros((n, 8), device=d, dtype=torch.float32)
        self._last_sigma = torch.zeros((n,), device=d, dtype=torch.float32)
        self._last_obs_td = None
        # Refresh initial base action and observation cache
        self._refresh_from_env(reset_mask=torch.ones(n, dtype=torch.bool, device=d))

    def _reset_buffers(self, mask):
        if mask is None or not bool(mask.any()):
            return
        m = mask.to(device=self.device, dtype=torch.bool)
        self.base_ctrl.reset_idx(m)
        self._wb_hist.masked_fill_(m[:, None, None], 0.0)
        self._vb_hist.masked_fill_(m[:, None, None], 0.0)
        self._prev_wb.masked_fill_(m[:, None], 0.0)
        self._prev_vb.masked_fill_(m[:, None], 0.0)
        self._valid_hist.masked_fill_(m, False)

    def _compute_base_and_sigma(self, base_obs_td):
        if self.use_m1:
            base_act, _, sigma = self.base_ctrl.actions_with_info(base_obs_td)
        else:
            base_act = self.base_ctrl.actions(base_obs_td)
            vb = base_obs_td["policy"][:, 7:10]
            _, sigma = DynamicPressureControlAllocator.compute_sigma_and_qbar(vb)
            sigma = sigma.to(torch.float32)
        return base_act, sigma

    def _build_obs_td(self, base_obs_td, base_act, sigma):
        pol = base_obs_td["policy"]
        if not self.use_history:
            return base_obs_td

        wb = pol[:, :3]
        vb = pol[:, 7:10]
        d_wb = torch.where(self._valid_hist[:, None], wb - self._prev_wb, torch.zeros_like(wb))
        d_vb = torch.where(self._valid_hist[:, None], vb - self._prev_vb, torch.zeros_like(vb))

        # Roll short-horizon buffer (K=4 steps = 0.10 s at 40 Hz)
        self._wb_hist = torch.roll(self._wb_hist, shifts=-1, dims=1)
        self._vb_hist = torch.roll(self._vb_hist, shifts=-1, dims=1)
        self._wb_hist[:, -1, :] = wb
        self._vb_hist[:, -1, :] = vb
        mean_wb = self._wb_hist.mean(dim=1)
        mean_vb = self._vb_hist.mean(dim=1)

        self._prev_wb.copy_(wb)
        self._prev_vb.copy_(vb)
        self._valid_hist.fill_(True)

        # 21-D causal temporal + allocator feature vector:
        #   d_wb (3) + d_vb (3) + mean_wb (3) + mean_vb (3) + base_act (8) + sigma (1) = 21
        h = torch.cat((d_wb, d_vb, mean_wb, mean_vb, base_act, sigma[:, None]), dim=-1)
        aug = torch.cat((pol, h), dim=-1)
        return TensorDict({"policy": aug}, batch_size=base_obs_td.batch_size, device=self.device)

    def _refresh_from_env(self, reset_mask=None):
        if reset_mask is not None:
            self._reset_buffers(reset_mask)
        base_obs = self.env.get_observations()
        base_act, sigma = self._compute_base_and_sigma(base_obs)
        self._last_base_act.copy_(base_act)
        self._last_sigma.copy_(sigma)
        self._last_obs_td = self._build_obs_td(base_obs, base_act, sigma)
        return self._last_obs_td

    def get_observations(self):
        return self._last_obs_td

    def reset(self):
        self.env.reset()
        return self._refresh_from_env(
            reset_mask=torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        )

    def reset_idx(self, envs_idx, nonempty=None):
        self.env.reset_idx(envs_idx, nonempty=nonempty)
        self._refresh_from_env(reset_mask=envs_idx)

    def _apply_residual(self, policy_actions):
        r = policy_actions.to(device=self.device, dtype=torch.float32)
        base = self._last_base_act
        if self.unstructured_residual:
            # Standard additive residual RL (identical to ResidualActionMixin)
            out = (base + r).clamp(-1.0, 1.0)
            out[:, 6] = 0.0
            return out

        if self.use_gating:
            sig = self._last_sigma
            g_w = self.ALPHA_OMEGA * (1.0 - self.ETA_OMEGA * sig)[:, None]
            g_q = self.ALPHA_QUAD * (1.0 - self.ETA_QUAD * sig)[:, None]
            g_a = (self.ALPHA_AERO * sig)[:, None]
            g_dead = torch.zeros((self.num_envs, 1), device=self.device, dtype=torch.float32)
            g_p = torch.full((self.num_envs, 1), self.ALPHA_PUSH, device=self.device, dtype=torch.float32)
            gate = torch.cat((g_w.expand(-1, 3), g_q, g_a.expand(-1, 2), g_dead, g_p), dim=-1)
        else:
            # Uniform residual scale (ablation_no_gate), dead channel a6 masked
            gate = torch.full((self.num_envs, 8), self.UNIFORM_ALPHA, device=self.device, dtype=torch.float32)
            gate[:, 6] = 0.0

        return (base + gate * r).clamp(-1.0, 1.0)

    def step(self, actions):
        applied = self._apply_residual(actions)
        _, rew, term, trunc, extras = self.env.step(applied)
        done = term | trunc
        # Handle terminal_observations in extras for rsl_rl timeout bootstrapping
        if "terminal_observations" in extras and extras["terminal_observations"] is not None:
            if self.use_history:
                # Re-use last_obs_td shape (exact 68-D) for terminal obs bootstrap safety
                term_base = extras["terminal_observations"]["policy"]
                # Construct terminal 68-D using pre-reset base_act & sigma
                h_term = self._last_obs_td["policy"][:, 47:]
                extras["terminal_observations"] = TensorDict(
                    {"policy": torch.cat((term_base, h_term), dim=-1)},
                    batch_size=term_base.shape[:1],
                    device=self.device,
                )
        obs_td = self._refresh_from_env(reset_mask=done)
        return obs_td, rew, term, trunc, extras

    def __getattr__(self, name):
        return getattr(self.env, name)


def make_env_wrapper(mode="aeroalloc_rl"):
    """Factory compatible with `algorithms.train_utils.run_training(..., env_wrapper=...)`."""
    def _wrap(env):
        return AeroAllocWrapper(env, mode=mode)
    return _wrap
