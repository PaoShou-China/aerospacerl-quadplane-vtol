"""M1: Mode-Switch-Free Dynamic-Pressure Control Allocator (dp_alloc_indi).

Standalone classical strong baseline and physics-informed backbone for AeroAlloc-RL.
Operates strictly on causal obs['policy'] (no privileged/hidden environment state).
"""

import math
import torch

from algorithms.dtypes import COMPUTE_DTYPE
from algorithms.baselines.baselines import Baseline, _vec, _quat_to_R, _vee


class DynamicPressureControlAllocator(Baseline):
    """Mode-switch-free dynamic-pressure control allocator with INDI augmentation.

    Key mechanisms:
      1. Smooth C^inf dynamic-pressure authority factor sigma(q_bar) = q^p / (q^p + q0^p)
         centered in the quadplane transition regime (V0 = 8.5 m/s).
      2. Analytical wing-lift feedforward offloading vertical rotor collective thrust
         as airspeed builds, coupled with pusher longitudinal force sharing so the
         airframe avoids excessive nose-down tilt (which turns the wing into a drag brake).
      3. Geometric SE(3) attitude control augmented with low-pass filtered incremental
         angular-acceleration feedback (INDI-inspired disturbance rejection).
      4. Closed-form dynamic-pressure weighted least-squares (QP) moment allocation
         across heterogeneous lift-rotor rate channels and aerodynamic surfaces (a4, a5),
         with box projection and 1-step saturation redistribution.
    """

    name = "dp_alloc_indi"

    # Frozen quadplane physical constants (from environments/common/plant.py)
    MASS = 2.35          # kg
    G = 9.81             # m/s^2
    RHO0 = 1.225         # kg/m^3
    TOTAL_THRUST = 58.86 # N (4 lift rotors at collective=1)
    PUSHER_MAX_T = 58.86 # N (forward pusher at throttle=1)
    F_MIN = 0.25         # N (minimum collective lift thrust to preserve rate-mixer margin)
    INERTIA = (0.51, 0.31, 0.80)       # kg*m^2
    KP_RATE = (0.9, 0.8, 4.0)          # inner rate-PID P gains
    MIXER_TAU = (3.50, 3.50, 0.1758)   # N*m per PID unit (hover linearization)

    # Nominal wing polar & surface effectiveness (from quadplane.yaml)
    WING_AREA = 0.66     # m^2 (main wing 1.6x0.3 + ailerons 2x0.3x0.3)
    CL_ALPHA = 4.25      # 1/rad
    ALPHA0 = math.radians(-2.0)  # zero-lift angle of attack [rad]
    LIFT_OFFLOAD_GAIN = 0.65     # conservative lift-offload factor (leaves gust margin)
    LIFT_OFFLOAD_MAX_FRAC = 0.72 # cap offloaded lift at 72% of mg (keeps rotor control authority)

    # Smooth dynamic-pressure blending sigma(q_bar)
    V_TRANS = 8.5        # transition center speed [m/s]
    SIGMA_POWER = 2.0    # Hill exponent p

    # Outer-loop geometric guidance gains
    KX = 3.2             # position P [1/s^2]
    KV = 3.0             # velocity D [1/s]
    V_MAX = 20.5         # max reference speed [m/s]
    A_MAX = 12.5         # max acceleration norm [m/s^2]

    # Attitude geometric PD + filtered INDI gains
    KR = (4.8, 3.0, 0.65)     # attitude P [N*m/rad]
    KOM = (2.80, 1.75, 0.85)  # attitude D [N*m*s/rad]
    K_INC = (0.18, 0.18, 0.05)  # conservative filtered INDI gain (noise-robust at 40 Hz)
    TAU_LPF = 0.06            # angular-acceleration low-pass time constant [s]
    RATE_MAX = math.pi * 0.75 # rate command saturation [rad/s]

    # Forward pusher allocation
    K_PUSH_V = 0.065     # speed deficit -> throttle [1/(m/s)]
    K_PUSH_F = 0.45      # longitudinal force sharing weight scaled by sigma
    PUSH_TRIM = 0.22     # base pusher throttle
    PUSH_MAX = 0.92      # max pusher throttle

    # Dynamic-pressure weighted QP moment allocation parameters
    # Effective aerodynamic moment per unit deflection per Pa of dynamic pressure [m^3]
    BA_ROLL = 0.032      # a4 -> roll torque = q_bar * BA_ROLL * a4
    BA_PITCH = 0.026     # a5 -> pitch torque = q_bar * BA_PITCH * a5
    W_ROT_BASE = 1.0     # base rotor moment cost
    W_ROT_CRUISE = 4.5   # extra rotor moment penalty as sigma -> 1 (offloads to surfaces)
    W_AERO_BASE = 1.2    # aerodynamic surface cost near hover
    W_AERO_MIN = 0.18    # aerodynamic surface cost in cruise
    GAMMA_QP = 40.0      # virtual moment tracking weight in regularized LS/QP

    def __init__(self, env, design=None):
        super().__init__(env, design=design)
        d = self.device
        self.dt = 1.0 / float(getattr(env, "agent_hz", 40))
        self.q0 = 0.5 * self.RHO0 * (self.V_TRANS ** 2)
        self.e3 = torch.tensor((0.0, 0.0, 1.0), device=d, dtype=COMPUTE_DTYPE)
        self.e2 = torch.tensor((0.0, 1.0, 0.0), device=d, dtype=COMPUTE_DTYPE)
        self.kr = torch.tensor(self.KR, device=d, dtype=COMPUTE_DTYPE)
        self.kom = torch.tensor(self.KOM, device=d, dtype=COMPUTE_DTYPE)
        self.k_inc = torch.tensor(self.K_INC, device=d, dtype=COMPUTE_DTYPE)
        self.J = torch.tensor(self.INERTIA, device=d, dtype=COMPUTE_DTYPE)
        self.kp = torch.tensor(self.KP_RATE, device=d, dtype=COMPUTE_DTYPE)
        self.mix = torch.tensor(self.MIXER_TAU, device=d, dtype=COMPUTE_DTYPE)
        # INDI filter state buffers
        self._prev_wb = torch.zeros((self.num_envs, 3), device=d, dtype=COMPUTE_DTYPE)
        self._alpha_f = torch.zeros((self.num_envs, 3), device=d, dtype=COMPUTE_DTYPE)
        self._has_prev = torch.zeros((self.num_envs,), device=d, dtype=torch.bool)
        self._lpf_beta = self.dt / (self.TAU_LPF + self.dt)

    def reset_idx(self, mask):
        if mask is None:
            return
        m = mask.to(device=self.device, dtype=torch.bool)
        self._prev_wb.masked_fill_(m[:, None], 0.0)
        self._alpha_f.masked_fill_(m[:, None], 0.0)
        self._has_prev.masked_fill_(m, False)

    @staticmethod
    def compute_sigma_and_qbar(vb, rho0=1.225, v_trans=8.5, power=2.0):
        """Compute causal dynamic pressure estimate q_bar [Pa] and smooth sigma in [0, 1)."""
        v_fwd = vb[:, 0].clamp_min(0.0)
        q_bar = 0.5 * rho0 * (v_fwd * v_fwd)
        q0 = 0.5 * rho0 * (v_trans * v_trans)
        qp = q_bar.pow(power)
        sigma = qp / (qp + (q0 ** power))
        return q_bar, sigma

    @torch.no_grad()
    def actions_with_info(self, obs):
        """Compute normalized 8-D actions in [-1, 1] and return (actions, q_bar, sigma)."""
        o = _vec(obs).to(COMPUTE_DTYPE)
        wb, q, vb, p = o[:, :3], o[:, 3:7], o[:, 7:10], o[:, 10:13]
        delta = o[:, 31:43].reshape(-1, 4, 3)

        R = _quat_to_R(q)         # body -> world
        b1 = R[:, :, 0]           # body +x (nose / pusher)
        b3 = R[:, :, 2]           # body +z (quad thrust / wing lift normal)
        v_w = torch.einsum("nij,nj->ni", R, vb)
        target = p + torch.einsum("nij,nj->ni", R, delta[:, 0])

        # 1. Smooth dynamic-pressure authority blending factor sigma(q_bar)
        q_bar, sigma = self.compute_sigma_and_qbar(
            vb, rho0=self.RHO0, v_trans=self.V_TRANS, power=self.SIGMA_POWER
        )

        # 2. Outer-loop geometric PD guidance -> desired inertial force
        e_x = p - target
        v_d = -(self.KX / self.KV) * e_x
        v_d_norm = v_d.norm(dim=-1, keepdim=True).clamp_min(self.V_MAX)
        v_d = v_d * (self.V_MAX / v_d_norm)
        a_cmd = self.KV * (v_d - v_w)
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
        # Only offload lift when vehicle is reasonably upright (b3_z > 0.35)
        upright = ((b3[:, 2] - 0.35) / 0.35).clamp(0.0, 1.0)
        F_prop = F_req - (L_wing * upright)[:, None] * b3

        # Forward pusher longitudinal thrust allocation
        v_fwd_d = (v_d * b1).sum(-1)
        err_fwd = (v_fwd_d - vb[:, 0]).clamp_min(0.0)
        F_fwd_req = (F_prop * b1).sum(-1).clamp_min(0.0)
        T_push_ff = self.K_PUSH_F * sigma * F_fwd_req
        thr_from_f = torch.sqrt((T_push_ff / self.PUSHER_MAX_T).clamp(0.0, 1.0))
        thr7 = (
            self.PUSH_TRIM + self.K_PUSH_V * err_fwd + 0.35 * thr_from_f
        ).clamp(0.0, self.PUSH_MAX)
        T_push_est = self.PUSHER_MAX_T * (thr7 * thr7)

        # Residual thrust vector for quadrotor collective + desired thrust direction
        # Subtract partial pusher contribution along b1 to reduce excessive pitch-down tilt
        F_q = F_prop - (0.35 * sigma * T_push_est)[:, None] * b1
        # Keep vertical support positive so b3_d never inverts
        F_q_z = F_q[:, 2].clamp_min(0.25 * self.MASS * self.G)
        F_q = torch.stack((F_q[:, 0], F_q[:, 1], F_q_z), dim=-1)

        f_col = (F_q * b3).sum(-1).clamp(self.F_MIN, self.TOTAL_THRUST)
        collective = torch.sqrt(f_col / self.TOTAL_THRUST)

        # Desired attitude R_d from F_q direction and waypoint azimuth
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

        # 3. Geometric attitude PD + filtered incremental (INDI) moment demand
        e_R = _vee(Rd.transpose(-1, -2) @ R - R.transpose(-1, -2) @ Rd)
        # Update filtered angular acceleration estimate
        if wb.shape[0] == self._prev_wb.shape[0]:
            raw_alpha = torch.where(
                self._has_prev[:, None],
                (wb - self._prev_wb) / self.dt,
                torch.zeros_like(wb),
            )
            self._alpha_f.copy_(
                (1.0 - self._lpf_beta) * self._alpha_f + self._lpf_beta * raw_alpha
            )
            self._prev_wb.copy_(wb)
            self._has_prev.fill_(True)
            alpha_f = self._alpha_f
        else:
            alpha_f = torch.zeros_like(wb)

        M_geom = -self.kr * e_R - self.kom * wb + torch.linalg.cross(wb, self.J * wb, dim=-1)
        alpha_ref = (M_geom / self.J).clamp(-12.0, 12.0)
        M_inc = self.k_inc * self.J * (alpha_ref - alpha_f).clamp(-10.0, 10.0)
        M_des = M_geom + M_inc

        # 4. Closed-form dynamic-pressure weighted QP moment allocation
        # Roll (axis 0) and Pitch (axis 1) are decoupled 2-actuator allocations [rot_i, aero_i]
        # Yaw (axis 2) is rotor-only (v-tail is coupled with h-tail on a5).
        # For each decoupled axis i in {0, 1}:
        #   min 0.5*(w_r * u_r^2 + w_a * u_a^2) + 0.5*gamma*(b_r * u_r + b_a * u_a - M_i)^2
        # Exact closed-form weighted pseudo-inverse:
        #   denom = b_r^2 / w_r + b_a^2 / w_a + 1 / gamma
        #   u_r = (b_r / w_r) * M_i / denom,   u_a = (b_a / w_a) * M_i / denom
        w_r = self.W_ROT_BASE + self.W_ROT_CRUISE * sigma
        w_a = self.W_AERO_MIN + (self.W_AERO_BASE - self.W_AERO_MIN) * (1.0 - sigma)
        inv_g = 1.0 / self.GAMMA_QP

        # Roll allocation (rotor PID unit tau_x vs aileron a4)
        br_x = self.mix[0]
        ba_x = q_bar * self.BA_ROLL
        denom_x = (br_x * br_x) / w_r + (ba_x * ba_x) / w_a + inv_g
        a4_raw = (ba_x / w_a) * M_des[:, 0] / denom_x
        a4 = (a4_raw * sigma).clamp(-1.0, 1.0)
        # 1-step saturation redistribution: rotor carries exact remaining roll moment
        M_rem_x = M_des[:, 0] - ba_x * a4
        tau_x = M_rem_x / br_x

        # Pitch allocation (rotor PID unit tau_y vs h-tail/v-tail a5)
        br_y = self.mix[1]
        ba_y = q_bar * self.BA_PITCH
        denom_y = (br_y * br_y) / w_r + (ba_y * ba_y) / w_a + inv_g
        a5_raw = (ba_y / w_a) * M_des[:, 1] / denom_y
        a5 = (a5_raw * sigma).clamp(-1.0, 1.0)
        # 1-step saturation redistribution: rotor carries exact remaining pitch moment
        M_rem_y = M_des[:, 1] - ba_y * a5
        tau_y = M_rem_y / br_y

        # Yaw: rotor mixer channel
        tau_z = M_des[:, 2] / self.mix[2]

        tau_rot = torch.stack((tau_x, tau_y, tau_z), dim=-1)
        w_cmd = (wb + tau_rot / self.kp).clamp(-self.RATE_MAX, self.RATE_MAX)

        zero = torch.zeros_like(thr7)
        actions = (
            torch.cat(
                (
                    w_cmd / math.pi,               # a0-a2: physical rate / pi -> [-1, 1]
                    (2.0 * collective - 1.0)[:, None],  # a3: quad collective
                    a4[:, None],                   # a4: aileron differential
                    a5[:, None],                   # a5: horizontal + vertical tail
                    zero[:, None],                 # a6: unused main-wing channel (always 0)
                    (2.0 * thr7 - 1.0)[:, None],   # a7: forward pusher throttle
                ),
                dim=-1,
            )
            .clamp(-1.0, 1.0)
            .to(torch.float32)
        )
        return actions, q_bar.to(torch.float32), sigma.to(torch.float32)

    @torch.no_grad()
    def actions(self, obs):
        act, _, _ = self.actions_with_info(obs)
        return act
