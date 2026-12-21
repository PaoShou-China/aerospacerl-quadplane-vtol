"""AeroAlloc-RL (v2): Authority-Gated Residual Control Allocation for Quadplane-VTOL."""

from .allocator import (
    ActiveSetWLSAllocator,
    DynamicPressureControlAllocator,
    solve_active_set_wls,
    solve_bounded_wls_2d,
)
from .wrapper import (
    DEFAULT_OCP_REWARD_CFG,
    AeroAllocWrapper,
    OCPRewardWrapper,
    compute_ocp_penalty,
    make_env_wrapper,
)

__all__ = [
    "ActiveSetWLSAllocator",
    "DynamicPressureControlAllocator",
    "solve_active_set_wls",
    "solve_bounded_wls_2d",
    "DEFAULT_OCP_REWARD_CFG",
    "AeroAllocWrapper",
    "OCPRewardWrapper",
    "compute_ocp_penalty",
    "make_env_wrapper",
]
