"""M1: Mode-Switch-Free Dynamic-Pressure Control Allocator (dp_alloc)
and classical Active-Set / Bounded WLS baseline (active_set_wls).

Both controllers operate strictly on causal ``obs['policy']`` (no privileged or
hidden environment state, no airspeed/pitot sensor) and return normalized 8-D
commands in ``[-1, 1]`` with dead channel ``a6 == 0``.
"""

import math
import torch

from algorithms.dtypes import COMPUTE_DTYPE
from algorithms.baselines.baselines import Baseline, _vec, _quat_to_R, _vee


def solve_bounded_wls_2d(tau_des, b_r, b_a, w_r, w_a, lam, u_r_max, u_a_max=1.0):
    """Exact vectorized KKT solver for the decoupled 2-actuator bounded WLS QP:

        min_{u_r, u_a}  0.5 * (w_r * u_r^2 + w_a * u_a^2)
                      + 0.5 * lam * (b_r * u_r + b_a * u_a - tau_des)^2
        s.t.  |u_r| <= u_r_max,   |u_a| <= u_a_max.

    Assumes ``w_r > 0``, ``w_a > 0``, ``lam > 0``, ``b_r >= 0``, ``b_a >= 0``.
    Because the Hessian off-diagonal ``lam * b_r * b_a >= 0`` is non-negative,
    both unconstrained optimizers share the sign of ``tau_des``; clamping a
    violated coordinate strictly increases the magnitude of the complementary
    1-D optimum in the same direction, so the 3-branch rule below satisfies the
    exact Karush-Kuhn-Tucker (KKT) optimality conditions in O(1) operations.
    """
    inv_lam = 1.0 / lam
    br_over_wr = b_r / w_r
    ba_over_wa = b_a / w_a
    denom = b_r * br_over_wr + b_a * ba_over_wa + inv_lam

    u_r_unc = (br_over_wr * tau_des) / denom
    u_a_unc = (ba_over_wa * tau_des) / denom

    sat_a = u_a_unc.abs() > u_a_max
    sat_r_only = (~sat_a) & (u_r_unc.abs() > u_r_max)

    # Branch 1: aerodynamic surface saturates -> clamp u_a, redistribute to u_r
    u_a_b1 = u_a_unc.clamp(-u_a_max, u_a_max)
    tau_rem_r = tau_des - b_a * u_a_b1
    u_r_b1 = ((br_over_wr * tau_rem_r) / (b_r * br_over_wr + inv_lam)).clamp(-u_r_max, u_r_max)

    # Branch 2: rotor channel saturates while surface is interior -> clamp u_r, solve u_a
    u_r_b2 = u_r_unc.clamp(-u_r_max, u_r_max)
    tau_rem_a = tau_des - b_r * u_r_b2
    u_a_b2 = ((ba_over_wa * tau_rem_a) / (b_a * ba_over_wa + inv_lam)).clamp(-u_a_max, u_a_max)

    u_r = torch.where(sat_a, u_r_b1, torch.where(sat_r_only, u_r_b2, u_r_unc))
    u_a = torch.where(sat_a, u_a_b1, torch.where(sat_r_only, u_a_b2, u_a_unc))
    return u_r, u_a


def solve_active_set_wls(B, tau_des, W_diag, lam_diag, u_min, u_max, max_iter=15):
    """Batched prioritized active-set / projected WLS solver (Harkegard 2002).

    Solves, for each sample in the batch:
        min_u  0.5 * sum_j W_j u_j^2 + 0.5 * sum_i lam_i ( (B u)_i - tau_des_i )^2
        s.t.   u_min <= u <= u_max.

    Uses exact primal-dual active-set iterations on the strictly convex QP
    ``0.5 u^T H u - f^T u`` with ``H = diag(W) + B^T diag(lam) B``,
    ``f = B^T diag(lam) tau_des``.
    """
    n, m = u_min.shape
    dtype = tau_des.dtype
    dev = tau_des.device

    # H: (n, m, m), f: (n, m)
    lam_B = lam_diag.unsqueeze(-1) * B  # (n, k, m)
    H = torch.diag_embed(W_diag) + B.transpose(-1, -2) @ lam_B
    f = torch.einsum("nkm,nk->nm", lam_B, tau_des)

    # Initialize at clamped unconstrained optimum; active set encoded in {-1, 0, +1}
    u = torch.linalg.solve(H, f.unsqueeze(-1)).squeeze(-1).clamp(u_min, u_max)
    active = torch.zeros((n, m), dtype=torch.int8, device=dev)
    active = torch.where(u <= u_min + 1e-12, torch.full_like(active, -1), active)
    active = torch.where(u >= u_max - 1e-12, torch.full_like(active, 1), active)

    eye = torch.eye(m, device=dev, dtype=dtype).unsqueeze(0).expand(n, -1, -1)
    tol = 1e-9

    for _ in range(max_iter):
        free = active == 0
        # Build masked linear system: H_ff u_f = f_f - H_fa u_a, u_a = bound
        u_fixed = torch.where(active < 0, u_min, torch.where(active > 0, u_max, u))
        rhs = f - torch.einsum("nij,nj->ni", H, torch.where(free, torch.zeros_like(u), u_fixed))
        free_f = free.to(dtype)
        free_mat = free_f.unsqueeze(-1) * free_f.unsqueeze(-2)
        H_sub = H * free_mat + eye * (1.0 - free_f.unsqueeze(-1))
        rhs_sub = torch.where(free, rhs, u_fixed)
        u_cand = torch.linalg.solve(H_sub, rhs_sub.unsqueeze(-1)).squeeze(-1)

        # Check primal feasibility on free variables
        viol_lo = free & (u_cand < u_min - tol)
        viol_hi = free & (u_cand > u_max + tol)
        primal_bad = viol_lo | viol_hi
        any_primal_bad = primal_bad.any(dim=-1)

        if any_primal_bad.any():
            # Step to the most blocking free bound
            du = u_cand - u
            alpha_lo = torch.where(viol_lo & (du < -1e-15), (u_min - u) / du.clamp_max(-1e-15), torch.full_like(u, 2.0))
            alpha_hi = torch.where(viol_hi & (du > 1e-15), (u_max - u) / du.clamp_min(1e-15), torch.full_like(u, 2.0))
            alpha_all = torch.minimum(alpha_lo, alpha_hi).clamp(0.0, 1.0)
            # Only consider violating coords for alpha selection
            alpha_masked = torch.where(primal_bad, alpha_all, torch.full_like(u, 2.0))
            min_alpha, block_idx = alpha_masked.min(dim=-1)
            step = min_alpha.clamp(0.0, 1.0).unsqueeze(-1)
            u_step = (u + step * du).clamp(u_min, u_max)
            u = torch.where(any_primal_bad.unsqueeze(-1), u_step, u_cand)

            # Add blocking constraint to active set
            new_act = active.clone()
            rows = any_primal_bad.nonzero(as_tuple=False).squeeze(-1)
            cols = block_idx[rows]
            is_lo = viol_lo[rows, cols]
            new_act[rows, cols] = torch.where(
                is_lo,
                torch.full_like(cols, -1, dtype=torch.int8),
                torch.full_like(cols, 1, dtype=torch.int8),
            )
            active = new_act
        else:
            u = u_cand

        # For primal-feasible rows, check dual feasibility (Lagrange multipliers)
        grad = torch.einsum("nij,nj->ni", H, u) - f
        # KKT: lower bound needs grad >= 0 (drop if grad < -tol); upper needs grad <= 0 (drop if grad > tol).
        # Pinned coordinates (u_min == u_max) must never be dropped from the active set.
        pinned = (u_max - u_min) <= 1e-12
        dual_score = torch.where(
            pinned,
            torch.full_like(grad, 1.0),
            torch.where(
                active < 0,
                grad,
                torch.where(active > 0, -grad, torch.full_like(grad, 1.0)),
            ),
        )
        min_dual, drop_idx = dual_score.min(dim=-1)
        need_drop = (~any_primal_bad) & (min_dual < -tol)
        if not bool(any_primal_bad.any()) and not bool(need_drop.any()):
            break
        if need_drop.any():
            rows = need_drop.nonzero(as_tuple=False).squeeze(-1)
            cols = drop_idx[rows]
            active[rows, cols] = 0

    return u.clamp(u_min, u_max)


class DynamicPressureControlAllocator(Baseline):
    """Mode-switch-free dynamic-pressure control allocator (M1, v2).

    Key mechanisms:
      1. Smooth dynamic-pressure authority factor
         ``sigma(q_hat) = q_hat^p / (q_hat^p + q0^p)`` computed causally from
         pitot-free body-x velocity ``v_x = max(v_{b,x}, 0)`` and sea-level
         density ``rho0 = 1.225 kg/m^3`` (``V0 = 8.5 m/s``, ``p = 2``).
      2. Analytical wing-lift feedforward offloading vertical rotor collective
         thrust as forward speed builds, paired with partial pusher longitudinal
         force sharing to avoid steep nose-down drag-brake attitudes.
      3. Geometric SE(3) attitude control using the canonical orientation error
         ``e_R = 0.5 * (R_d^T R - R^T R_d)^vee``, augmented with low-pass
         filtered incremental angular-acceleration feedback referencing the
         gyro-free desired angular acceleration ``alpha_ref = J^{-1}(-K_R e_R - K_w w)``
         (distinct from classical sensor-based INDI, which requires filtered
         prior-step control torque).
      4. Exact closed-form, box-constrained (bounded) weighted least-squares
         (WLS) moment allocation across decoupled roll/pitch rotor-and-surface
         pairs (with ``a5`` h-tail/v-tail yaw coupling treated as an unmodeled
         disturbance, and yaw allocated on the single-channel rotor axis).
         Redistribution to rotors occurs strictly upon aerodynamic-surface
         saturation via exact 2-D KKT optimality (no spurious extra ``* sigma``
         factor and no unconditional overwrite), so the pre-saturation ratio
         matches Proposition 2 identically. Dead main-wing channel ``a6`` is
         identically zero (``deflection_limit = 0`` in ``quadplane.yaml``).
    """

    name = "dp_alloc"
    version = "v2"

    # Frozen quadplane physical constants (from environments/common/plant.py)
    MASS = 2.35                        # kg
    G = 9.81                           # m/s^2
    RHO0 = 1.225                       # kg/m^3 (sea-level ISA)
    TOTAL_THRUST = 58.86               # N (4 lift rotors at collective=1)
    PUSHER_MAX_T = 58.86               # N (forward axial motor at throttle=1)
    F_MIN = 0.25                       # N (minimum collective lift thrust)
    INERTIA = (0.51, 0.31, 0.80)       # kg*m^2
    KP_RATE = (0.9, 0.8, 4.0)          # inner rate-PI proportional gains
    MIXER_TAU = (3.50, 3.50, 0.1758)   # N*m per PID unit (hover linearization)
    U_ROT_MAX = 2.0                    # PID unit limit (matches plant.py lim=2.0)

    # Nominal wing polar (from quadplane.yaml)
    WING_AREA = 0.66                   # m^2 (main wing 1.6x0.3 + ailerons 2x0.3x0.3)
    CL_ALPHA = 4.25                    # 1/rad
    ALPHA0 = math.radians(-2.0)        # zero-lift angle of attack [rad]
    ALPHA_HAT_MIN = math.radians(-10.0)
    ALPHA_HAT_MAX = math.radians(14.0)
    ALPHA_VX_FLOOR = 1.5               # m/s denominator floor for atan2
    CL_HAT_MAX = 1.15                  # conservative lift coefficient cap
    LIFT_OFFLOAD_GAIN = 0.65           # conservative lift-offload factor (kappa_L)
    LIFT_OFFLOAD_MAX_FRAC = 0.72       # cap offloaded lift at 72% of mg (lambda_L)
    UPRIGHT_MIN_B3Z = 0.35             # b3_z threshold below which offload is zero
    UPRIGHT_SPAN_B3Z = 0.35            # ramp width to full offload at b3_z = 0.70
    FQ_Z_MIN_FRAC = 0.25               # minimum vertical support fraction of mg

    # Smooth dynamic-pressure blending sigma(q_hat)
    V_TRANS = 8.5                      # transition center speed V_0 [m/s]
    SIGMA_POWER = 2.0                  # Hill exponent nu

    # Outer-loop geometric guidance gains
    KX = 3.2                           # position P [1/s^2]
    KV = 3.0                           # velocity D [1/s]
    V_MAX = 20.5                       # max reference speed [m/s]
    A_MAX = 12.5                       # max acceleration norm [m/s^2]

    # Attitude geometric PD + filtered incremental angular-acceleration feedback
    # Note: e_R = 0.5 * (R_d^T R - R^T R_d)^vee (canonical Lee 2010 convention),
    # so KR = (9.6, 6.0, 1.30) N*m/rad preserves the physical stiffness of the
    # unhalved _vee convention (4.8, 3.0, 0.65).
    KR = (9.6, 6.0, 1.30)              # attitude P [N*m/rad]
    KOM = (2.80, 1.75, 0.85)           # attitude D [N*m*s/rad]
    K_INC = (0.18, 0.18, 0.05)         # filtered angular-accel feedback gain
    TAU_LPF = 0.06                     # angular-accel low-pass time constant [s]
    ALPHA_REF_MAX = 12.0               # clamp on |alpha_ref| [rad/s^2]
    ALPHA_ERR_MAX = 10.0               # clamp on |alpha_ref - alpha_f| [rad/s^2]
    RATE_MAX = math.pi * 0.75          # rate command saturation [rad/s]

    # Forward axial thruster (pusher) allocation
    K_PUSH_V = 0.065                   # speed deficit -> throttle [1/(m/s)]
    K_PUSH_F = 0.45                    # longitudinal force sharing factor (k_{p,f})
    K_PUSH_THR_BLEND = 0.35            # throttle blend coefficient (c_f)
    K_PUSH_SUB_BLEND = 0.35            # fraction of estimated T_p subtracted from F_q (c_s)
    PUSH_TRIM = 0.22                   # base pusher throttle
    PUSH_MAX = 0.92                    # max pusher throttle

    # Dynamic-pressure weighted bounded WLS moment allocation parameters
    # Effective aerodynamic moment per unit deflection per Pa of dynamic pressure [m^3]
    BA_ROLL = 0.032                    # a4 -> roll torque = q_hat * BA_ROLL * a4
    BA_PITCH = 0.026                   # a5 -> pitch torque = q_hat * BA_PITCH * a5
    W_ROT_BASE = 1.0                   # w_{r,0}: base rotor moment cost
    W_ROT_CRUISE = 4.5                 # c_r: extra rotor penalty as sigma -> 1
    W_AERO_BASE = 1.2                  # w_{a,0}: surface cost near hover
    W_AERO_MIN = 0.18                  # w_{a,min}: surface cost in cruise
    # Dimensionless tracking weight gamma_0; axis tracking weight lambda_i = gamma_0 / b_{r,i}^2
    # yields lambda_x = lambda_y = 40.0 (N*m)^{-2} and equalizes relative tracking precision
    # across the weak yaw axis (b_{r,z} = 0.1758 N*m -> lambda_z = 15854.7 (N*m)^{-2}).
    GAMMA_WLS = 490.0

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
        self.lam_wls = self.GAMMA_WLS / (self.mix * self.mix)
        # Filtered angular-acceleration state buffers
        self._prev_wb = torch.zeros((self.num_envs, 3), device=d, dtype=COMPUTE_DTYPE)
        self._alpha_f = torch.zeros((self.num_envs, 3), device=d, dtype=COMPUTE_DTYPE)
        self._has_prev = torch.zeros((self.num_envs,), device=d, dtype=torch.bool)
        self._lpf_beta = self.dt / (self.TAU_LPF + self.dt)

    def get_config(self):
        """Return complete dictionary of all physical and tuning parameters."""
        return dict(
            name=self.name,
            version=self.version,
            dt=self.dt,
            MASS=self.MASS,
            G=self.G,
            RHO0=self.RHO0,
            TOTAL_THRUST=self.TOTAL_THRUST,
            PUSHER_MAX_T=self.PUSHER_MAX_T,
            F_MIN=self.F_MIN,
            INERTIA=list(self.INERTIA),
            KP_RATE=list(self.KP_RATE),
            MIXER_TAU=list(self.MIXER_TAU),
            U_ROT_MAX=self.U_ROT_MAX,
            WING_AREA=self.WING_AREA,
            CL_ALPHA=self.CL_ALPHA,
            ALPHA0_DEG=math.degrees(self.ALPHA0),
            ALPHA_HAT_MIN_DEG=math.degrees(self.ALPHA_HAT_MIN),
            ALPHA_HAT_MAX_DEG=math.degrees(self.ALPHA_HAT_MAX),
            ALPHA_VX_FLOOR=self.ALPHA_VX_FLOOR,
            CL_HAT_MAX=self.CL_HAT_MAX,
            LIFT_OFFLOAD_GAIN=self.LIFT_OFFLOAD_GAIN,
            LIFT_OFFLOAD_MAX_FRAC=self.LIFT_OFFLOAD_MAX_FRAC,
            UPRIGHT_MIN_B3Z=self.UPRIGHT_MIN_B3Z,
            UPRIGHT_SPAN_B3Z=self.UPRIGHT_SPAN_B3Z,
            FQ_Z_MIN_FRAC=self.FQ_Z_MIN_FRAC,
            V_TRANS=self.V_TRANS,
            SIGMA_POWER=self.SIGMA_POWER,
            KX=self.KX,
            KV=self.KV,
            V_MAX=self.V_MAX,
            A_MAX=self.A_MAX,
            KR=list(self.KR),
            KOM=list(self.KOM),
            K_INC=list(self.K_INC),
            TAU_LPF=self.TAU_LPF,
            ALPHA_REF_MAX=self.ALPHA_REF_MAX,
            ALPHA_ERR_MAX=self.ALPHA_ERR_MAX,
            RATE_MAX=self.RATE_MAX,
            K_PUSH_V=self.K_PUSH_V,
            K_PUSH_F=self.K_PUSH_F,
            K_PUSH_THR_BLEND=self.K_PUSH_THR_BLEND,
            K_PUSH_SUB_BLEND=self.K_PUSH_SUB_BLEND,
            PUSH_TRIM=self.PUSH_TRIM,
            PUSH_MAX=self.PUSH_MAX,
            BA_ROLL=self.BA_ROLL,
            BA_PITCH=self.BA_PITCH,
            W_ROT_BASE=self.W_ROT_BASE,
            W_ROT_CRUISE=self.W_ROT_CRUISE,
            W_AERO_BASE=self.W_AERO_BASE,
            W_AERO_MIN=self.W_AERO_MIN,
            GAMMA_WLS=self.GAMMA_WLS,
            LAMBDA_WLS=[round(self.GAMMA_WLS / (b * b), 4) for b in self.MIXER_TAU],
        )

    def reset_idx(self, mask):
        if mask is None:
            return
        m = mask.to(device=self.device, dtype=torch.bool)
        self._prev_wb.masked_fill_(m[:, None], 0.0)
        self._alpha_f.masked_fill_(m[:, None], 0.0)
        self._has_prev.masked_fill_(m, False)

    @staticmethod
    def compute_sigma_and_qbar(vb, rho0=1.225, v_trans=8.5, power=2.0):
        """Compute causal pitot-free dynamic pressure q_hat [Pa] and sigma in [0, 1).

        Note: ``v_fwd = max(v_{b,x}, 0)`` makes ``q_hat(v_{b,x})`` C^1 at 0 and
        ``sigma(v_{b,x})`` C^3 at 0 (for ``power=2``), while ``sigma(q_hat)`` is
        ``C^inf`` on ``[0, inf)`` as a function of ``q_hat``.
        """
        v_fwd = vb[:, 0].clamp_min(0.0)
        q_bar = 0.5 * rho0 * (v_fwd * v_fwd)
        q0 = 0.5 * rho0 * (v_trans * v_trans)
        qp = q_bar.pow(power)
        sigma = qp / (qp + (q0 ** power))
        return q_bar, sigma

    def allocate_moments(self, M_des, q_bar, sigma):
        """Exact closed-form bounded WLS moment allocation across 3 axes.

        Roll (x) and pitch (y) solve decoupled 2-actuator box-constrained WLS
        problems ``(u_{r,i}, u_{a,i})`` in ``[-U_ROT_MAX, U_ROT_MAX] x [-1, 1]``
        via exact KKT optimality. Yaw (z) is single-channel rotor-only because
        ``a5`` couples horizontal and vertical tails in the plant.

        Returns ``(tau_rot_pid, a4, a5)`` where ``tau_rot_pid`` has shape ``(N, 3)``
        in inner rate-PID units and ``a4, a5`` have shape ``(N,)`` in ``[-1, 1]``.
        """
        w_r = self.W_ROT_BASE + self.W_ROT_CRUISE * sigma
        w_a = self.W_AERO_MIN + (self.W_AERO_BASE - self.W_AERO_MIN) * (1.0 - sigma)

        # Roll allocation (rotor PID unit u_{r,x} vs aileron a4)
        br_x = self.mix[0]
        ba_x = q_bar * self.BA_ROLL
        u_rx, a4 = solve_bounded_wls_2d(
            M_des[:, 0], br_x, ba_x, w_r, w_a, self.lam_wls[0], self.U_ROT_MAX, 1.0
        )

        # Pitch allocation (rotor PID unit u_{r,y} vs tail a5)
        br_y = self.mix[1]
        ba_y = q_bar * self.BA_PITCH
        u_ry, a5 = solve_bounded_wls_2d(
            M_des[:, 1], br_y, ba_y, w_r, w_a, self.lam_wls[1], self.U_ROT_MAX, 1.0
        )

        # Yaw allocation (single-channel rotor PID unit u_{r,z})
        br_z = self.mix[2]
        lam_z = self.lam_wls[2]
        u_rz = ((br_z / w_r) * M_des[:, 2] / ((br_z * br_z) / w_r + 1.0 / lam_z)).clamp(
            -self.U_ROT_MAX, self.U_ROT_MAX
        )
        return torch.stack((u_rx, u_ry, u_rz), dim=-1), a4, a5

    @torch.no_grad()
    def actions_with_info(self, obs, update_state=True):
        """Compute normalized 8-D actions in [-1, 1] and return ``(actions, q_hat, sigma)``.

        Pass ``update_state=False`` for side-effect-free queries (e.g., terminal
        observation history construction or stateless inspection).
        """
        o = _vec(obs).to(COMPUTE_DTYPE)
        wb, q, vb, p = o[:, :3], o[:, 3:7], o[:, 7:10], o[:, 10:13]
        delta = o[:, 31:43].reshape(-1, 4, 3)

        R = _quat_to_R(q)         # body -> world
        b1 = R[:, :, 0]           # body +x (nose / axial thruster)
        b3 = R[:, :, 2]           # body +z (quad thrust axis)
        v_w = torch.einsum("nij,nj->ni", R, vb)
        target = p + torch.einsum("nij,nj->ni", R, delta[:, 0])

        # 1. Smooth dynamic-pressure authority blending factor sigma(q_hat)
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
        alpha_hat = torch.atan2(-vb[:, 2], vb[:, 0].clamp_min(self.ALPHA_VX_FLOOR)).clamp(
            self.ALPHA_HAT_MIN, self.ALPHA_HAT_MAX
        )
        cl_hat = (self.CL_ALPHA * (alpha_hat - self.ALPHA0)).clamp(0.0, self.CL_HAT_MAX)
        L_wing = (
            self.LIFT_OFFLOAD_GAIN * q_bar * self.WING_AREA * cl_hat
        ).clamp(0.0, self.LIFT_OFFLOAD_MAX_FRAC * self.MASS * self.G)
        upright = ((b3[:, 2] - self.UPRIGHT_MIN_B3Z) / self.UPRIGHT_SPAN_B3Z).clamp(0.0, 1.0)
        F_prop = F_req - (L_wing * upright)[:, None] * b3

        # Forward axial thruster (pusher) longitudinal allocation
        v_fwd_d = (v_d * b1).sum(-1)
        err_fwd = (v_fwd_d - vb[:, 0]).clamp_min(0.0)
        F_fwd_req = (F_prop * b1).sum(-1).clamp_min(0.0)
        T_push_ff = self.K_PUSH_F * sigma * F_fwd_req
        thr_from_f = torch.sqrt((T_push_ff / self.PUSHER_MAX_T).clamp(0.0, 1.0))
        thr7 = (
            self.PUSH_TRIM + self.K_PUSH_V * err_fwd + self.K_PUSH_THR_BLEND * thr_from_f
        ).clamp(0.0, self.PUSH_MAX)
        T_push_est = self.PUSHER_MAX_T * (thr7 * thr7)

        # Residual thrust vector for quadrotor collective + desired thrust axis
        F_q = F_prop - (self.K_PUSH_SUB_BLEND * sigma * T_push_est)[:, None] * b1
        F_q_z = F_q[:, 2].clamp_min(self.FQ_Z_MIN_FRAC * self.MASS * self.G)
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

        # 3. Canonical geometric attitude PD + filtered angular-acceleration feedback
        # _vee extracts the vee of a skew-symmetric matrix, so 0.5*_vee gives Lee's e_R.
        e_R = 0.5 * _vee(Rd.transpose(-1, -2) @ R - R.transpose(-1, -2) @ Rd)

        if wb.shape[0] == self._prev_wb.shape[0]:
            raw_alpha = torch.where(
                self._has_prev[:, None],
                (wb - self._prev_wb) / self.dt,
                torch.zeros_like(wb),
            )
            alpha_f = (1.0 - self._lpf_beta) * self._alpha_f + self._lpf_beta * raw_alpha
            if update_state:
                self._alpha_f.copy_(alpha_f)
                self._prev_wb.copy_(wb)
                self._has_prev.fill_(True)
        else:
            alpha_f = torch.zeros_like(wb)

        # Desired gyro-free angular acceleration alpha_ref = J^{-1}(-K_R e_R - K_w w)
        # (gyroscopic feedforward +w x Jw is added only to the torque M_geom).
        tau_pd = -self.kr * e_R - self.kom * wb
        M_geom = tau_pd + torch.linalg.cross(wb, self.J * wb, dim=-1)
        alpha_ref = (tau_pd / self.J).clamp(-self.ALPHA_REF_MAX, self.ALPHA_REF_MAX)
        M_inc = self.k_inc * self.J * (alpha_ref - alpha_f).clamp(
            -self.ALPHA_ERR_MAX, self.ALPHA_ERR_MAX
        )
        M_des = M_geom + M_inc

        # 4. Exact closed-form bounded WLS moment allocation
        u_rot_pid, a4, a5 = self.allocate_moments(M_des, q_bar, sigma)

        # Invert inner rate-PI proportional gain to normalized body-rate commands
        w_cmd = (wb + u_rot_pid / self.kp).clamp(-self.RATE_MAX, self.RATE_MAX)

        zero = torch.zeros_like(thr7)
        actions = (
            torch.cat(
                (
                    w_cmd / math.pi,                    # a0-a2: physical rate / pi -> [-1, 1]
                    (2.0 * collective - 1.0)[:, None],  # a3: quad collective
                    a4[:, None],                        # a4: differential ailerons
                    a5[:, None],                        # a5: horizontal + vertical tail
                    zero[:, None],                      # a6: dead main-wing channel (always 0)
                    (2.0 * thr7 - 1.0)[:, None],        # a7: forward axial thruster throttle
                ),
                dim=-1,
            )
            .clamp(-1.0, 1.0)
            .to(torch.float32)
        )
        return actions, q_bar.to(torch.float32), sigma.to(torch.float32)

    @torch.no_grad()
    def actions(self, obs):
        act, _, _ = self.actions_with_info(obs, update_state=True)
        return act


class ActiveSetWLSAllocator(Baseline):
    """Classical box-constrained active-set WLS control allocation baseline.

    Uses the standard SE(3)+Pusher translational/attitude outer loop (without
    M1's wing-lift offloading, Hill-function sigma weight scheduling, or
    filtered angular-acceleration feedback) and resolves roll/pitch/yaw moment
    redundancy via the iterative primal-dual active-set WLS solver of
    Harkegard (2002) with fixed actuator weights and exact box constraints
    (including inner rate-command bounds).
    """

    name = "active_set_wls"

    MASS = 2.35
    G = 9.81
    RHO0 = 1.225
    TOTAL_THRUST = 58.86
    F_MIN = 0.2
    INERTIA = (0.51, 0.31, 0.80)
    KP_RATE = (0.9, 0.8, 4.0)
    MIXER_TAU = (3.50, 3.50, 0.1758)
    U_ROT_MAX = 2.0

    KX, KV = 3.0, 3.0
    V_MAX = 20.0
    A_MAX = 12.0
    KR = (9.2, 5.6, 1.2)          # canonical e_R convention (matches se3_pusher stiffness)
    KOM = (2.75, 1.67, 0.8)
    RATE_MAX = math.pi * 0.7

    K_PUSH = 0.06
    PUSH_TRIM = 0.20
    PUSH_MAX = 0.90

    BA_ROLL = 0.032
    BA_PITCH = 0.026
    W_ROT_FIXED = 3.0             # fixed (unscheduled) rotor weight
    W_AERO_FIXED = 0.5            # fixed (unscheduled) surface weight
    GAMMA_WLS = 490.0
    MAX_ITER = 15

    def __init__(self, env, design=None):
        super().__init__(env, design=design)
        d = self.device
        self.e2 = torch.tensor((0.0, 1.0, 0.0), device=d, dtype=COMPUTE_DTYPE)
        self.e3 = torch.tensor((0.0, 0.0, 1.0), device=d, dtype=COMPUTE_DTYPE)
        self.kr = torch.tensor(self.KR, device=d, dtype=COMPUTE_DTYPE)
        self.kom = torch.tensor(self.KOM, device=d, dtype=COMPUTE_DTYPE)
        self.J = torch.tensor(self.INERTIA, device=d, dtype=COMPUTE_DTYPE)
        self.kp = torch.tensor(self.KP_RATE, device=d, dtype=COMPUTE_DTYPE)
        self.mix = torch.tensor(self.MIXER_TAU, device=d, dtype=COMPUTE_DTYPE)
        self.lam_wls = self.GAMMA_WLS / (self.mix * self.mix)
        self.w_diag = torch.tensor(
            (self.W_ROT_FIXED, self.W_ROT_FIXED, self.W_ROT_FIXED, self.W_AERO_FIXED, self.W_AERO_FIXED),
            device=d,
            dtype=COMPUTE_DTYPE,
        )

    @torch.no_grad()
    def actions(self, obs):
        o = _vec(obs).to(COMPUTE_DTYPE)
        n = o.shape[0]
        wb, q, vb, p = o[:, :3], o[:, 3:7], o[:, 7:10], o[:, 10:13]
        delta = o[:, 31:43].reshape(-1, 4, 3)

        R = _quat_to_R(q)
        b1 = R[:, :, 0]
        b3 = R[:, :, 2]
        v_w = torch.einsum("nij,nj->ni", R, vb)
        target = p + torch.einsum("nij,nj->ni", R, delta[:, 0])

        # SE(3) outer loop (identical to se3_pusher, no lift offload)
        e_x = p - target
        v_d = -(self.KX / self.KV) * e_x
        v_d = v_d * (self.V_MAX / v_d.norm(dim=-1, keepdim=True).clamp_min(self.V_MAX))
        a_cmd = self.KV * (v_d - v_w)
        a_cmd = a_cmd * (self.A_MAX / a_cmd.norm(dim=-1, keepdim=True).clamp_min(self.A_MAX))
        F_des = self.MASS * (self.G * self.e3 + a_cmd)

        f = (F_des * b3).sum(-1).clamp(self.F_MIN, self.TOTAL_THRUST)
        collective = torch.sqrt(f / self.TOTAL_THRUST)

        n2 = F_des.norm(dim=-1)
        b3_d = torch.where((n2 > 1e-6)[:, None], F_des / n2[:, None].clamp_min(1e-6), b3)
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

        e_R = 0.5 * _vee(Rd.transpose(-1, -2) @ R - R.transpose(-1, -2) @ Rd)
        M_des = -self.kr * e_R - self.kom * wb + torch.linalg.cross(wb, self.J * wb, dim=-1)

        # Build effectiveness matrix B_m(q_hat) of shape (n, 3, 5)
        v_fwd = vb[:, 0].clamp_min(0.0)
        q_bar = 0.5 * self.RHO0 * (v_fwd * v_fwd)
        B = torch.zeros((n, 3, 5), device=self.device, dtype=COMPUTE_DTYPE)
        B[:, 0, 0] = self.mix[0]
        B[:, 1, 1] = self.mix[1]
        B[:, 2, 2] = self.mix[2]
        B[:, 0, 3] = q_bar * self.BA_ROLL
        B[:, 1, 4] = q_bar * self.BA_PITCH

        # Box constraints combining mixer PID limits and rate-command limits
        u_r_lo = ((-self.RATE_MAX - wb) * self.kp).clamp(-self.U_ROT_MAX, self.U_ROT_MAX)
        u_r_hi = ((self.RATE_MAX - wb) * self.kp).clamp(-self.U_ROT_MAX, self.U_ROT_MAX)
        u_r_lo = torch.minimum(u_r_lo, u_r_hi)
        ones_a = torch.ones((n, 2), device=self.device, dtype=COMPUTE_DTYPE)
        u_min = torch.cat((u_r_lo, -ones_a), dim=-1)
        u_max = torch.cat((u_r_hi, ones_a), dim=-1)

        u_opt = solve_active_set_wls(
            B,
            M_des,
            self.w_diag.unsqueeze(0).expand(n, -1),
            self.lam_wls.unsqueeze(0).expand(n, -1),
            u_min,
            u_max,
            max_iter=self.MAX_ITER,
        )
        u_rot_pid = u_opt[:, :3]
        a4, a5 = u_opt[:, 3], u_opt[:, 4]
        w_cmd = (wb + u_rot_pid / self.kp).clamp(-self.RATE_MAX, self.RATE_MAX)

        v_fwd_d = (v_d * b1).sum(-1)
        err_fwd = (v_fwd_d - vb[:, 0]).clamp_min(0.0)
        thr7 = (self.PUSH_TRIM + self.K_PUSH * err_fwd).clamp(0.0, self.PUSH_MAX)
        zero = torch.zeros_like(thr7)

        return (
            torch.cat(
                (
                    w_cmd / math.pi,
                    (2.0 * collective - 1.0)[:, None],
                    a4[:, None],
                    a5[:, None],
                    zero[:, None],
                    (2.0 * thr7 - 1.0)[:, None],
                ),
                dim=-1,
            )
            .clamp(-1.0, 1.0)
            .to(torch.float32)
        )
