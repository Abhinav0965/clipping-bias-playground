"""Federated server loop for DP-FedAvg simulation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from fl.client import apply_flat_update, flatten_params, get_layer_slices, train_client
from fl.clipping import ClippingMethod, clip_updates
from fl.data import (
    compute_client_dominant_labels,
    dirichlet_partition,
    get_client_label_matrix,
    load_dataset,
)
from fl.metrics import compute_round_metrics, evaluate_model
from fl.models import build_model
from fl.privacy import compute_epsilon_trajectory, effective_noise_multiplier_for_adaptive


@dataclass
class FLConfig:
    """Configuration for a DP-FedAvg experiment."""

    dataset: str = "synthetic"  # "synthetic" or "mnist"
    model_type: str = "logreg"  # "logreg" or "small_cnn"
    num_clients: int = 50
    clients_per_round: int = 10
    local_epochs: int = 2
    batch_size: int = 32
    client_lr: float = 0.05
    server_lr: float = 1.0
    alpha: float = 1.0
    clip_norm: float = 1.0
    noise_multiplier: float = 0.8
    method: str = "fixed"  # fixed, adaptive, normalize, per_layer, none
    rounds: int = 30
    seed: int = 42
    delta: float = 1e-5
    target_quantile: float = 0.5
    adaptive_lr: float = 0.2
    quantity_skew_beta: Optional[float] = None
    data_dir: str = "./data"
    device: str = "auto"

    def resolve_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cpu")
        return torch.device(self.device)


@dataclass
class SimulationResult:
    """Container for simulation outputs and diagnostics."""

    config: FLConfig
    history: pd.DataFrame
    final_per_class_acc: List[float]
    last_round_norms: List[float]
    last_round_clip_norm: float
    client_label_matrix: np.ndarray
    group_clip_summary: Dict[int, float]
    group_norm_summary: Dict[int, float]
    num_classes: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "config": asdict(self.config),
            "final_test_acc": float(self.history["test_acc"].iloc[-1]),
            "final_test_loss": float(self.history["test_loss"].iloc[-1]),
            "mean_bias_norm": float(self.history["bias_norm"].mean()),
            "mean_cosine_sim": float(self.history["cosine_sim"].mean()),
            "mean_clip_rate": float(self.history["clip_rate"].mean()),
            "final_epsilon": float(self.history["epsilon"].iloc[-1]),
        }


def _set_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_simulation(
    config: FLConfig,
    progress_callback: Optional[Callable[[int, int, Dict[str, object]], None]] = None,
    preloaded_data: Optional[Tuple[object, object, int]] = None,
) -> SimulationResult:
    """Execute a complete DP-FedAvg simulation with clipping bias diagnostics."""
    _set_seeds(config.seed)
    device = config.resolve_device()
    rng = np.random.default_rng(config.seed)

    if preloaded_data is not None:
        train_ds, test_ds, num_classes = preloaded_data
    else:
        train_ds, test_ds, num_classes = load_dataset(
            config.dataset, data_dir=config.data_dir, seed=config.seed
        )

    in_features = getattr(train_ds, "n_features", 20)
    client_indices = dirichlet_partition(
        train_ds.targets,
        num_clients=config.num_clients,
        alpha=config.alpha,
        seed=config.seed,
        quantity_skew_beta=config.quantity_skew_beta,
    )
    dominant_labels = compute_client_dominant_labels(train_ds.targets, client_indices)
    label_matrix = get_client_label_matrix(train_ds.targets, client_indices, num_classes)

    test_loader = DataLoader(test_ds, batch_size=1024, shuffle=False)

    # Reset model initialization seed so identical seed gives identical init across methods
    _set_seeds(config.seed)
    global_model = build_model(
        config.model_type, num_classes=num_classes, in_features=in_features
    ).to(device)
    layer_slices = get_layer_slices(global_model)

    m_clients = max(1, min(config.clients_per_round, config.num_clients))
    sample_rate = m_clients / float(config.num_clients)
    method_enum = ClippingMethod(config.method)

    # Compute privacy trajectory and noise split for adaptive clipping
    if method_enum == ClippingMethod.NONE:
        eff_z_update = 0.0
        bit_noise_std = 0.0
        eps_trajectory = [float("inf")] * config.rounds
    else:
        eps_trajectory = compute_epsilon_trajectory(
            sample_rate=sample_rate,
            noise_multiplier=config.noise_multiplier,
            total_rounds=config.rounds,
            delta=config.delta,
        )
        if method_enum == ClippingMethod.ADAPTIVE:
            eff_z_update, bit_noise_std = effective_noise_multiplier_for_adaptive(
                config.noise_multiplier
            )
        else:
            eff_z_update = float(config.noise_multiplier)
            bit_noise_std = 0.0

    current_clip_norm = float(config.clip_norm)
    rows: List[Dict[str, object]] = []
    agg_group_clip: Dict[int, List[float]] = {}
    agg_group_norm: Dict[int, List[float]] = {}

    last_norms: List[float] = []
    last_clip_used = current_clip_norm
    final_per_class = [0.0] * num_classes

    # Dedicated generator for client sampling & Gaussian DP noise
    noise_gen = torch.Generator(device=device)
    noise_gen.manual_seed(config.seed + 99991)

    import copy
    local_model_buf = copy.deepcopy(global_model).to(device)

    for round_idx in range(1, config.rounds + 1):
        sampled_clients = rng.choice(
            config.num_clients, size=m_clients, replace=False
        ).tolist()

        global_vec_buf = flatten_params(global_model).to(device)
        unclipped_deltas: List[torch.Tensor] = []
        for cid in sampled_clients:
            delta_k = train_client(
                global_model=global_model,
                dataset=train_ds,
                indices=client_indices[cid],
                epochs=config.local_epochs,
                batch_size=config.batch_size,
                lr=config.client_lr,
                device=device,
                local_model_buf=local_model_buf,
                global_vec_buf=global_vec_buf,
            )
            unclipped_deltas.append(delta_k)

        clip_res = clip_updates(
            deltas=unclipped_deltas,
            method=method_enum,
            clip_norm=current_clip_norm,
            layer_slices=layer_slices,
            target_quantile=config.target_quantile,
            adaptive_lr=config.adaptive_lr,
            bit_noise_std=bit_noise_std,
            rng=rng,
        )

        clipped_mean = torch.stack(clip_res.clipped_deltas, dim=0).mean(dim=0)

        # Add Gaussian mechanism noise: N(0, (z * C / m)^2 I)
        if method_enum != ClippingMethod.NONE and eff_z_update > 0.0:
            noise_std = (eff_z_update * clip_res.clip_norm_used) / float(m_clients)
            noise = torch.normal(
                mean=0.0,
                std=noise_std,
                size=clipped_mean.shape,
                generator=noise_gen,
                device=device,
                dtype=clipped_mean.dtype,
            )
            noisy_update = clipped_mean + noise
        else:
            noisy_update = clipped_mean

        apply_flat_update(global_model, noisy_update, scale=config.server_lr)

        test_loss, test_acc, per_class_acc = evaluate_model(
            global_model, test_loader, num_classes=num_classes, device=device
        )

        row, grp_clip, grp_norm = compute_round_metrics(
            round_idx=round_idx,
            unclipped_deltas=unclipped_deltas,
            clipped_deltas=clip_res.clipped_deltas,
            unclipped_norms=clip_res.unclipped_norms,
            clip_mask=clip_res.clip_mask,
            clip_norm_used=clip_res.clip_norm_used,
            sampled_client_ids=sampled_clients,
            client_dominant_labels=dominant_labels,
            test_loss=test_loss,
            test_acc=test_acc,
            per_class_acc=per_class_acc,
            epsilon=eps_trajectory[round_idx - 1],
        )
        rows.append(row)

        for cls_id, val in grp_clip.items():
            agg_group_clip.setdefault(cls_id, []).append(val)
        for cls_id, val in grp_norm.items():
            agg_group_norm.setdefault(cls_id, []).append(val)

        last_norms = clip_res.unclipped_norms.tolist()
        last_clip_used = clip_res.clip_norm_used
        final_per_class = per_class_acc
        current_clip_norm = clip_res.next_clip_norm

        if progress_callback is not None:
            progress_callback(round_idx, config.rounds, row)

    history_df = pd.DataFrame(rows)
    group_clip_summary = {
        cls_id: float(np.mean(vals)) for cls_id, vals in sorted(agg_group_clip.items())
    }
    group_norm_summary = {
        cls_id: float(np.mean(vals)) for cls_id, vals in sorted(agg_group_norm.items())
    }

    return SimulationResult(
        config=config,
        history=history_df,
        final_per_class_acc=final_per_class,
        last_round_norms=last_norms,
        last_round_clip_norm=last_clip_used,
        client_label_matrix=label_matrix,
        group_clip_summary=group_clip_summary,
        group_norm_summary=group_norm_summary,
        num_classes=num_classes,
    )
