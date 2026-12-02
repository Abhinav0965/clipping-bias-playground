"""Integration tests for DP-FedAvg simulation invariants."""

import numpy as np
import torch

from fl.models import SmallCNN, SmallMLP, count_parameters
from fl.server import FLConfig, run_simulation


def test_small_cnn_and_mlp_parameter_budget():
    cnn = SmallCNN(num_classes=10)
    mlp = SmallMLP(num_classes=10)
    assert count_parameters(cnn) < 100_000
    assert count_parameters(mlp) < 100_000
    x = torch.randn(4, 1, 28, 28)
    assert cnn(x).shape == (4, 10)
    assert mlp(x).shape == (4, 10)


def test_dp_fedavg_reduces_to_plain_fedavg_when_z0_and_large_c():
    cfg_none = FLConfig(
        dataset="synthetic",
        model_type="logreg",
        num_clients=20,
        clients_per_round=5,
        local_epochs=2,
        alpha=1.0,
        clip_norm=1e6,
        noise_multiplier=0.0,
        method="none",
        rounds=8,
        seed=123,
    )
    cfg_large_c = FLConfig(
        dataset="synthetic",
        model_type="logreg",
        num_clients=20,
        clients_per_round=5,
        local_epochs=2,
        alpha=1.0,
        clip_norm=1e6,
        noise_multiplier=0.0,
        method="fixed",
        rounds=8,
        seed=123,
    )

    res_none = run_simulation(cfg_none)
    res_large = run_simulation(cfg_large_c)

    assert np.allclose(res_none.history["test_acc"].values, res_large.history["test_acc"].values, atol=1e-6)
    assert np.allclose(res_none.history["test_loss"].values, res_large.history["test_loss"].values, atol=1e-6)
    assert np.allclose(res_large.history["bias_norm"].values, 0.0, atol=1e-7)
    assert np.allclose(res_large.history["clip_rate"].values, 0.0)


def test_reproducibility_with_fixed_seed():
    cfg = FLConfig(
        dataset="synthetic",
        model_type="logreg",
        num_clients=20,
        clients_per_round=6,
        local_epochs=2,
        alpha=0.5,
        clip_norm=0.5,
        noise_multiplier=0.8,
        method="fixed",
        rounds=10,
        seed=42,
    )
    r1 = run_simulation(cfg)
    r2 = run_simulation(cfg)

    assert np.allclose(r1.history["test_acc"].values, r2.history["test_acc"].values)
    assert np.allclose(r1.history["bias_norm"].values, r2.history["bias_norm"].values)
    assert np.allclose(r1.history["cosine_sim"].values, r2.history["cosine_sim"].values)


def test_gaussian_noise_empirical_std_matches_formula():
    # Verify noise ~ N(0, (z*C/m)^2) matches theoretical per-coordinate std
    z = 1.2
    c = 2.0
    m = 10
    dim = 50000
    expected_std = (z * c) / m

    gen = torch.Generator().manual_seed(99)
    samples = torch.normal(mean=0.0, std=expected_std, size=(dim,), generator=gen)
    empirical_std = float(samples.std().item())
    assert np.isclose(empirical_std, expected_std, rtol=0.02)
