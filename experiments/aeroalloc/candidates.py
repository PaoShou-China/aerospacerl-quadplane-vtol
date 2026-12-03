"""Algorithmic innovation candidates for rapid parallel screening on AutoDL RTX 6000D.

All candidates strictly operate outside the benchmark environment via `env_wrapper`,
using 100% causal observations from `obs['policy']` and unchanged benchmark reward.

Innovations:
  1. TaperGate (C1/C2): Hover-to-cruise tapered quad collective & rotor-rate gating
     G(q_bar) = diag(a_w*(1-e_w*sig) I3, a_q*(1-e_q*sig), a_a*sig I2, 0, a_p).
  2. AccelDOB (C3): Causal specific-force residual disturbance observer
     d_hat_t = (1-beta)*d_hat_{t-1} + beta*clip((v_{w,t}-v_{w,t-1})/dt - a_nom_{t-1}, -d_max, d_max),
     fed into both M1 force feedforward (-k_dob * m * d_hat) and M2 causal history h_t (body frame).
  3. StallGuard (C4): Dynamic-pressure-scaled tilt-cone barrier in M1 keeping wing angle
     of attack inside the high-L/D linear lift envelope during cruise/gusts.
"""

import math
import torch
from tensordict import TensorDict

import algorithms.baselines.baselines  # ensure baselines initializes before variants_quadplane
from algorithms.dtypes import COMPUTE_DTYPE
from algorithms.baselines.baselines import _vec, _quat_to_R, _vee
from .allocator import DynamicPressureControlAllocator
from .wrapper import AeroAllocWrapper


class EnhancedDynamicPressureAllocator(DynamicPressureControlAllocator):
    """M1 with optional Causal Specific-Force DOB and StallGuard tilt-cone barrier."""

    def __init__(
        self,
        env,
        design=None,
        use_dob=False,
        k_dob=0.55,
        beta_dob=0.18,
        d_max=7.0,
        use_stall_guard=False,
        max_cruise_tilt_deg=32.0,
        lift_offload_gain=0.72,
        lift_offload_max_frac=0.76,
    ):
        super().__init__(env, design=design)
        self.use_dob = use_dob
        self.k_dob = k_dob
        self.beta_dob = beta_dob
        self.d_max = d_max
        self.use_stall_guard = use_stall_guard
        self.tan_cruise_tilt = math.tan(math.radians(max_cruise_tilt_deg))
        self.LIFT_OFFLOAD_GAIN = lift_offload_gain
        self.LIFT_OFFLOAD_MAX_FRAC = lift_offload_max_frac

        d = self.device
        self._prev_vw = torch.zeros((self.num_envs, 3), device=d, dtype=COMPUTE_DTYPE)
        self._prev_anom = torch.zeros((self.num_envs, 3), device=d, dtype=COMPUTE_DTYPE)
        self._d_hat_w = torch.zeros((self.num_envs, 3), device=d, dtype=COMPUTE_DTYPE)
        self._has_prev_v = torch.zeros((self.num_envs,), device=d, dtype=torch.bool)

    def reset_idx(self, mask):
        super().reset_idx(mask)
        if mask is None:
            return
        m = mask.to(device=self.device, dtype=torch.bool)
        self._prev_vw.masked_fill_(m[:, None], 0.0)
        self._prev_anom.masked_fill_(m[:, None], 0.0)
        self._d_hat_w.masked_fill_(m[:, None], 0.0)
        self._has_prev_v.masked_fill_(m, False)

    @torch.no_grad()
    def get_dob_body(self, q):
        """Return causal disturbance specific-force estimate in body frame [m/s^2]."""
        R = _quat_to_R(q.to(COMPUTE_DTYPE))
        return torch.einsum("nji,nj->ni", R, self._d_hat_w).to(torch.float32)

    @torch.no_grad()
    def actions_with_info(self, obs):
        o = _vec(obs).to(COMPUTE_DTYPE)
        wb, q, vb, p = o[:, :3], o[:, 3:7], o[:, 7:10], o[:, 10:13]
        delta = o[:, 31:43].reshape(-1, 4, 3)

        R = _quat_to_R(q)
        b1 = R[:, :, 0]
        b3 = R[:, :, 2]
        v_w = torch.einsum("nij,nj->ni", R, vb)
        target = p + torch.einsum("nij,nj->ni", R, delta[:, 0])

        q_bar, sigma = self.compute_sigma_and_qbar(
            vb, rho0=self.RHO0, v_trans=self.V_TRANS, power=self.SIGMA_POWER
        )

        # Update causal specific-force residual DOB (zero waypoint-switching windup)
        if self.use_dob and v_w.shape[0] == self._prev_vw.shape[0]:
            a_meas = torch.where(
                self._has_prev_v[:, None],
                (v_w - self._prev_vw) / self.dt,
                torch.zeros_like(v_w),
            )
            a_res = (a_meas - self._prev_anom).clamp(-self.d_max, self.d_max)
            a_res = torch.where(self._has_prev_v[:, None], a_res, torch.zeros_like(a_res))
            self._d_hat_w.copy_((1.0 - self.beta_dob) * self._d_hat_w + self.beta_dob * a_res)
            self._prev_vw.copy_(v_w)
            self._has_prev_v.fill_(True)
            d_comp = self.k_dob * self._d_hat_w
        else:
            d_comp = torch.zeros_like(v_w)

        # Outer-loop geometric PD guidance + causal DOB feedforward
        e_x = p - target
        v_d = -(self.KX / self.KV) * e_x
        v_d_norm = v_d.norm(dim=-1, keepdim=True).clamp_min(self.V_MAX)
        v_d = v_d * (self.V_MAX / v_d_norm)
        a_cmd = self.KV * (v_d - v_w) - d_comp
        a_norm = a_cmd.norm(dim=-1, keepdim=True).clamp_min(self.A_MAX)
        a_cmd = a_cmd * (self.A_MAX / a_norm)
        F_req = self.MASS * (self.G * self.e3 + a_cmd)

        # Analytical wing-lift offloading along body +z_B
        alpha_hat = torch.atan2(-vb[:, 2], vb[:, 0].clamp_min(1.5)).clamp(
            math.radians(-10.0), math.radians(14.0)
        )
        cl_hat = (self.CL_ALPHA * (alpha_hat - self.ALPHA0)).clamp(0.0, 1.15)
        L_wing = (
            self.LIFT_OFFLOAD_GAIN * q_bar * self.WING_AREA * cl_hat
        ).clamp(0.0, self.LIFT_OFFLOAD_MAX_FRAC * self.MASS * self.G)
        upright = ((b3[:, 2] - 0.35) / 0.35).clamp(0.0, 1.0)
        F_prop = F_req - (L_wing * upright)[:, None] * b3

        # Forward pusher longitudinal thrust allocation
        v_fwd_d = (v_d * b1).sum(-1)
        err_fwd = (v_fwd_d - vb[:, 0]).clamp_min(0.0)
        F_fwd_req = (F_prop * b1).sum(-1).clamp_min(0.0)
        # Under headwind DOB, pusher also carries extra forward force
        T_push_ff = (self.K_PUSH_F + (0.20 if self.use_stall_guard else 0.0)) * sigma * F_fwd_req
        thr_from_f = torch.sqrt((T_push_ff / self.PUSHER_MAX_T).clamp(0.0, 1.0))
        thr7 = (
            self.PUSH_TRIM + self.K_PUSH_V * err_fwd + 0.38 * thr_from_f
        ).clamp(0.0, self.PUSH_MAX)
        T_push_est = self.PUSHER_MAX_T * (thr7 * thr7)

        # Residual thrust vector for quadrotor collective + desired thrust direction
        F_q = F_prop - (0.42 * sigma * T_push_est)[:, None] * b1
        F_q_z = F_q[:, 2].clamp_min(0.25 * self.MASS * self.G)

        # Optional StallGuard: smoothly bound horizontal/vertical tilt ratio as sigma -> 1
        if self.use_stall_guard:
            # Hover allows up to ~62 deg (tan=1.88); cruise tightens toward max_cruise_tilt_deg
            tan_max = (1.88 * (1.0 - sigma) + self.tan_cruise_tilt * sigma)
            horiz = F_q[:, :2]
            h_norm = horiz.norm(dim=-1).clamp_min(1e-6)
            h_cap = tan_max * F_q_z
            scale = (h_cap / h_norm).clamp_max(1.0)
            F_q = torch.stack((horiz[:, 0] * scale, horiz[:, 1] * scale, F_q_z), dim=-1)
        else:
            F_q = torch.stack((F_q[:, 0], F_q[:, 1], F_q_z), dim=-1)

        f_col = (F_q * b3).sum(-1).clamp(self.F_MIN, self.TOTAL_THRUST)
        collective = torch.sqrt(f_col / self.TOTAL_THRUST)

        # Cache nominal commanded acceleration for next step's DOB residual
        if self.use_dob and v_w.shape[0] == self._prev_anom.shape[0]:
            a_nom = (f_col[:, None] * b3 + (L_wing * upright)[:, None] * b3 + T_push_est[:, None] * b1) / self.MASS - self.G * self.e3
            self._prev_anom.copy_(a_nom)

        n_fq = F_q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        b3_d = F_q / n_fq
        psi_d = torch.atan2(target[:, 1] - p[:, 1], target[:, 0] - p[:, 0])
        c = torch.stack((torch.cos(psi_d), torch.sin(psi_d), torch.zeros_like(psi_d)), -1)
        b1_d = c - (c * b3_d).sum(-1, keepdim=True) * b3_d
        e2 = self.e2.expand_as(b3_d)
        b1_d = torch.where(
            (b1_d * b1_d).sum(-1, keepdim=True) < 1e-8,
            e2 - (e2 * b3_d).sum(-1, keepdim=True) * b3_d,
            b1_d,
        )
        b1_d = b1_d / b1_d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        Rd = torch.stack((b1_d, torch.linalg.cross(b3_d, b1_d, dim=-1), b3_d), -1)

        e_R = _vee(Rd.transpose(-1, -2) @ R - R.transpose(-1, -2) @ Rd)
        if wb.shape[0] == self._prev_wb.shape[0]:
            raw_alpha = torch.where(
                self._has_prev[:, None],
                (wb - self._prev_wb) / self.dt,
                torch.zeros_like(wb),
            )
            self._alpha_f.copy_((1.0 - self._lpf_beta) * self._alpha_f + self._lpf_beta * raw_alpha)
            self._prev_wb.copy_(wb)
            self._has_prev.fill_(True)
            alpha_f = self._alpha_f
        else:
            alpha_f = torch.zeros_like(wb)

        M_geom = -self.kr * e_R - self.kom * wb + torch.linalg.cross(wb, self.J * wb, dim=-1)
        alpha_ref = (M_geom / self.J).clamp(-12.0, 12.0)
        M_inc = self.k_inc * self.J * (alpha_ref - alpha_f).clamp(-10.0, 10.0)
        M_des = M_geom + M_inc

        w_r = self.W_ROT_BASE + self.W_ROT_CRUISE * sigma
        w_a = self.W_AERO_MIN + (self.W_AERO_BASE - self.W_AERO_MIN) * (1.0 - sigma)
        inv_g = 1.0 / self.GAMMA_QP

        br_x = self.mix[0]
        ba_x = q_bar * self.BA_ROLL
        denom_x = (br_x * br_x) / w_r + (ba_x * ba_x) / w_a + inv_g
        a4 = ((ba_x / w_a) * M_des[:, 0] / denom_x * sigma).clamp(-1.0, 1.0)
        tau_x = (M_des[:, 0] - ba_x * a4) / br_x

        br_y = self.mix[1]
        ba_y = q_bar * self.BA_PITCH
        denom_y = (br_y * br_y) / w_r + (ba_y * ba_y) / w_a + inv_g
        a5 = ((ba_y / w_a) * M_des[:, 1] / denom_y * sigma).clamp(-1.0, 1.0)
        tau_y = (M_des[:, 1] - ba_y * a5) / br_y

        tau_z = M_des[:, 2] / self.mix[2]
        tau_rot = torch.stack((tau_x, tau_y, tau_z), dim=-1)
        w_cmd = (wb + tau_rot / self.kp).clamp(-self.RATE_MAX, self.RATE_MAX)

        zero = torch.zeros_like(thr7)
        actions = torch.cat(
            (
                w_cmd / self.RATE_MAX,
                (2.0 * collective - 1.0)[:, None],
                a4[:, None],
                a5[:, None],
                zero[:, None],
                (2.0 * thr7 - 1.0)[:, None],
            ),
            dim=-1,
        ).clamp(-1.0, 1.0).to(torch.float32)
        return actions, q_bar, sigma


CANDIDATE_CONFIGS = {
    "c1_v2_taper": dict(
        use_dob=False, use_stall_guard=False,
        alpha_omega=0.30, eta_omega=0.55, alpha_quad=0.25, eta_quad=0.65,
        alpha_aero=0.70, alpha_push=0.25,
    ),
    "c2_v2_tight": dict(
        use_dob=False, use_stall_guard=False,
        alpha_omega=0.25, eta_omega=0.60, alpha_quad=0.18, eta_quad=0.75,
        alpha_aero=0.75, alpha_push=0.20,
    ),
    "c3_dob_taper": dict(
        use_dob=True, k_dob=0.50, beta_dob=0.18, use_stall_guard=False,
        alpha_omega=0.28, eta_omega=0.55, alpha_quad=0.22, eta_quad=0.68,
        alpha_aero=0.75, alpha_push=0.25,
    ),
    "c4_dob_stall": dict(
        use_dob=True, k_dob=0.50, beta_dob=0.18, use_stall_guard=True,
        alpha_omega=0.28, eta_omega=0.55, alpha_quad=0.22, eta_quad=0.68,
        alpha_aero=0.75, alpha_push=0.25,
    ),
    # Round 2: Disturbance-Modulated Authority Gating G(q_bar, ||d_hat||)
    "c5_dmag_bal": dict(
        use_dob=True, k_dob=0.50, beta_dob=0.18, use_stall_guard=False,
        use_dmag=True, d0_dmag=3.5,
        alpha_omega=0.35, eta_omega=0.55,
        alpha_quad=0.24, eta_quad=0.65, alpha_quad_emg=0.36,
        alpha_aero=0.80,
        alpha_push=0.24, alpha_push_emg=0.36,
    ),
    "c6_dmag_agile": dict(
        use_dob=True, k_dob=0.55, beta_dob=0.20, use_stall_guard=False,
        use_dmag=True, d0_dmag=2.8,
        alpha_omega=0.42, eta_omega=0.55,
        alpha_quad=0.28, eta_quad=0.65, alpha_quad_emg=0.42,
        alpha_aero=0.85,
        alpha_push=0.28, alpha_push_emg=0.42,
    ),
    "c7_dmag_stall": dict(
        use_dob=True, k_dob=0.55, beta_dob=0.20, use_stall_guard=True, max_cruise_tilt_deg=42.0,
        use_dmag=True, d0_dmag=2.8,
        alpha_omega=0.42, eta_omega=0.55,
        alpha_quad=0.28, eta_quad=0.65, alpha_quad_emg=0.42,
        alpha_aero=0.85,
        alpha_push=0.28, alpha_push_emg=0.42,
    ),
    "c8_dmag_pro": dict(
        use_dob=True, k_dob=0.55, beta_dob=0.20, use_stall_guard=True, max_cruise_tilt_deg=42.0,
        use_dmag=True, d0_dmag=3.8,
        alpha_omega=0.40, eta_omega=0.58,
        alpha_quad=0.22, eta_quad=0.72, alpha_quad_emg=0.46,
        alpha_aero=0.88,
        alpha_push=0.22, alpha_push_emg=0.68,
    ),
}


class CandidateAeroAllocWrapper(AeroAllocWrapper):
    """Configurable AeroAllocWrapper for C1-C7 parallel innovation screening."""

    def __init__(self, env, cand_name="c1_v2_taper", history_len=4):
        cfg = CANDIDATE_CONFIGS[cand_name]
        self.cand_name = cand_name
        self.cand_cfg = cfg
        self.ALPHA_OMEGA = cfg["alpha_omega"]
        self.ETA_OMEGA = cfg["eta_omega"]
        self.ALPHA_QUAD = cfg["alpha_quad"]
        self.ETA_QUAD = cfg["eta_quad"]
        self.ALPHA_AERO = cfg["alpha_aero"]
        self.ALPHA_PUSH = cfg["alpha_push"]
        self.use_dmag = bool(cfg.get("use_dmag", False))
        self.D0_DMAG = float(cfg.get("d0_dmag", 3.5))
        self.ALPHA_QUAD_EMG = float(cfg.get("alpha_quad_emg", 0.0))
        self.ALPHA_PUSH_EMG = float(cfg.get("alpha_push_emg", 0.0))

        self.__dict__["env"] = env
        self.mode = cand_name
        self.history_len = history_len
        self.use_m1 = True
        self.use_gating = True
        self.use_history = True
        self.unstructured_residual = False
        self.use_dob_feat = bool(cfg.get("use_dob", False))

        self.base_ctrl = EnhancedDynamicPressureAllocator(
            env,
            use_dob=cfg.get("use_dob", False),
            k_dob=cfg.get("k_dob", 0.50),
            beta_dob=cfg.get("beta_dob", 0.18),
            use_stall_guard=cfg.get("use_stall_guard", False),
            max_cruise_tilt_deg=cfg.get("max_cruise_tilt_deg", 32.0),
        )
        self.num_envs = env.num_envs
        self.device = env.device
        self._init_buffers()

    def _apply_residual(self, policy_actions):
        if not self.use_dmag:
            return super()._apply_residual(policy_actions)
        r = policy_actions.to(device=self.device, dtype=torch.float32)
        base = self._last_base_act
        sig = self._last_sigma
        d_sq = (self.base_ctrl._d_hat_w.to(torch.float32) ** 2).sum(dim=-1)
        rho_d = d_sq / (d_sq + self.D0_DMAG * self.D0_DMAG)

        g_w = (self.ALPHA_OMEGA * (1.0 - self.ETA_OMEGA * sig * (1.0 - rho_d)))[:, None]
        g_q = (self.ALPHA_QUAD * (1.0 - self.ETA_QUAD * sig * (1.0 - rho_d)) + self.ALPHA_QUAD_EMG * rho_d)[:, None]
        g_a = (self.ALPHA_AERO * sig)[:, None]
        g_dead = torch.zeros((self.num_envs, 1), device=self.device, dtype=torch.float32)
        g_p = (self.ALPHA_PUSH + self.ALPHA_PUSH_EMG * rho_d)[:, None]
        gate = torch.cat((g_w.expand(-1, 3), g_q, g_a.expand(-1, 2), g_dead, g_p), dim=-1)
        return (base + gate * r).clamp(-1.0, 1.0)

    def _build_obs_td(self, base_obs_td, base_act, sigma):
        td = super()._build_obs_td(base_obs_td, base_act, sigma)
        if not self.use_dob_feat:
            return td
        # Append 3-D causal body-frame DOB estimate (scaled by 1/10) -> 71-D obs
        q = base_obs_td["policy"][:, 3:7]
        d_b = self.base_ctrl.get_dob_body(q) * 0.1
        aug = torch.cat((td["policy"], d_b), dim=-1)
        return TensorDict({"policy": aug}, batch_size=base_obs_td.batch_size, device=self.device)


def make_candidate_wrapper(name):
    if name in CANDIDATE_CONFIGS:
        def _wrap(env):
            return CandidateAeroAllocWrapper(env, cand_name=name)
        return _wrap
    from .wrapper import make_env_wrapper
    return make_env_wrapper(name)
