"""Clipping Bias Playground - Federated Learning Simulation Package."""

from fl.clipping import ClippingMethod, clip_updates
from fl.data import (
    compute_client_dominant_labels,
    dirichlet_partition,
    get_client_label_matrix,
    load_dataset,
    load_mnist,
    load_synthetic_gmm,
)
from fl.metrics import compute_round_metrics, evaluate_model
from fl.models import LogisticRegression, SmallCNN, SmallMLP, build_model, count_parameters
from fl.privacy import compute_dp_epsilon, effective_noise_multiplier_for_adaptive
from fl.server import FLConfig, SimulationResult, run_simulation

__all__ = [
    "ClippingMethod",
    "FLConfig",
    "LogisticRegression",
    "SimulationResult",
    "SmallCNN",
    "SmallMLP",
    "build_model",
    "clip_updates",
    "compute_client_dominant_labels",
    "compute_dp_epsilon",
    "compute_round_metrics",
    "count_parameters",
    "dirichlet_partition",
    "effective_noise_multiplier_for_adaptive",
    "evaluate_model",
    "get_client_label_matrix",
    "load_dataset",
    "load_mnist",
    "load_synthetic_gmm",
    "run_simulation",
]
