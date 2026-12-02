"""Differential privacy accounting using Rényi DP (dp-accounting)."""

from __future__ import annotations

from functools import lru_cache
from typing import List, Tuple

from absl import logging as absl_logging
from dp_accounting import dp_event
from dp_accounting.rdp import RdpAccountant

# Silence verbose convergence warnings on fractional RDP orders inside dp_accounting
absl_logging.set_verbosity(absl_logging.ERROR)

DEFAULT_RDP_ORDERS: Tuple[float, ...] = tuple(
    [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 129))
)


@lru_cache(maxsize=256)
def compute_dp_epsilon(
    sample_rate: float,
    noise_multiplier: float,
    steps: int,
    delta: float = 1e-5,
) -> float:
    """Compute (epsilon, delta)-DP guarantee via RDP composition for subsampled Gaussian.

    Args:
        sample_rate: Client sampling probability q in (0, 1].
        noise_multiplier: Noise multiplier z (noise std = z * C / m).
        steps: Number of communication rounds T.
        delta: Target delta (e.g., 1e-5).

    Returns:
        Epsilon value (float('inf') when noise_multiplier <= 0).
    """
    if steps <= 0 or sample_rate <= 0.0:
        return 0.0
    if noise_multiplier <= 0.0:
        return float("inf")
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must lie in (0, 1).")

    q = min(1.0, float(sample_rate))
    acct = RdpAccountant(orders=list(DEFAULT_RDP_ORDERS))
    gaussian_event = dp_event.GaussianDpEvent(float(noise_multiplier))
    if q >= 1.0:
        round_event: dp_event.DpEvent = gaussian_event
    else:
        round_event = dp_event.PoissonSampledDpEvent(q, gaussian_event)

    acct.compose(round_event, int(steps))
    return float(acct.get_epsilon(float(delta)))


@lru_cache(maxsize=256)
def compute_epsilon_trajectory(
    sample_rate: float,
    noise_multiplier: float,
    total_rounds: int,
    delta: float = 1e-5,
) -> Tuple[float, ...]:
    """Compute cumulative epsilon after each round 1..total_rounds efficiently."""
    if total_rounds <= 0:
        return ()
    if noise_multiplier <= 0.0 or sample_rate <= 0.0:
        return tuple([float("inf") if noise_multiplier <= 0.0 else 0.0] * total_rounds)

    q = min(1.0, float(sample_rate))
    acct = RdpAccountant(orders=list(DEFAULT_RDP_ORDERS))
    gaussian_event = dp_event.GaussianDpEvent(float(noise_multiplier))
    round_event: dp_event.DpEvent = (
        gaussian_event if q >= 1.0 else dp_event.PoissonSampledDpEvent(q, gaussian_event)
    )

    epsilons: List[float] = []
    for _ in range(total_rounds):
        acct.compose(round_event, 1)
        epsilons.append(float(acct.get_epsilon(float(delta))))
    return tuple(epsilons)


def effective_noise_multiplier_for_adaptive(
    total_z: float,
    bit_noise_ratio: float = 5.0,
) -> Tuple[float, float]:
    """Split privacy budget between update vector and adaptive quantile bit.

    Following Andrew et al. (2021), the binary indicator b_k in {-0.5, +0.5} has
    add/remove sensitivity 0.5, so adding Gaussian noise N(0, sigma_b^2) to the sum
    gives bit noise multiplier 2 * sigma_b. Choosing sigma_b >= 2 * total_z ensures
    the update noise multiplier z_u satisfies:
        z_u^{-2} + (2 * sigma_b)^{-2} = total_z^{-2},
    matching the exact privacy budget of fixed clipping at `total_z`.

    Returns:
        (update_noise_multiplier, bit_noise_std)
    """
    if total_z <= 0.0:
        return 0.0, 0.0
    sigma_b = max(2.0 * total_z, bit_noise_ratio * total_z)
    z_bit = 2.0 * sigma_b
    inv_sq = (1.0 / (total_z ** 2)) - (1.0 / (z_bit ** 2))
    z_update = float(inv_sq ** -0.5)
    return z_update, float(sigma_b)
