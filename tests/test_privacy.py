"""Unit tests for RDP privacy accounting."""

import numpy as np
from dp_accounting import dp_event
from dp_accounting.rdp import RdpAccountant

from fl.privacy import (
    DEFAULT_RDP_ORDERS,
    compute_dp_epsilon,
    compute_epsilon_trajectory,
    effective_noise_multiplier_for_adaptive,
)


def test_privacy_matches_dp_accounting_directly():
    q = 0.2
    z = 1.1
    steps = 40
    delta = 1e-5

    eps = compute_dp_epsilon(sample_rate=q, noise_multiplier=z, steps=steps, delta=delta)

    acct = RdpAccountant(orders=list(DEFAULT_RDP_ORDERS))
    acct.compose(dp_event.PoissonSampledDpEvent(q, dp_event.GaussianDpEvent(z)), steps)
    expected = acct.get_epsilon(delta)

    assert np.isclose(eps, expected, rtol=1e-7)


def test_privacy_monotonicity_and_edge_cases():
    # Zero noise => infinite epsilon
    assert np.isinf(compute_dp_epsilon(0.2, 0.0, 10))
    # Zero steps => zero epsilon
    assert compute_dp_epsilon(0.2, 1.0, 0) == 0.0

    # Higher noise => lower epsilon
    eps_low_noise = compute_dp_epsilon(0.2, 0.6, 30)
    eps_high_noise = compute_dp_epsilon(0.2, 1.5, 30)
    assert eps_high_noise < eps_low_noise

    # More rounds => higher epsilon
    traj = compute_epsilon_trajectory(0.2, 1.0, 20)
    assert len(traj) == 20
    assert all(traj[i] < traj[i + 1] for i in range(len(traj) - 1))


def test_adaptive_noise_split_preserves_total_budget():
    for total_z in [0.5, 1.0, 2.0]:
        z_u, sigma_b = effective_noise_multiplier_for_adaptive(total_z)
        z_bit = 2.0 * sigma_b
        reconstructed_z = (z_u ** -2 + z_bit ** -2) ** -0.5
        assert np.isclose(reconstructed_z, total_z, rtol=1e-7)
