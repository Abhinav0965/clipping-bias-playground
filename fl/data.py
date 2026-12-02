"""Dataset loading and non-IID Dirichlet partitioning utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, TensorDataset
from torchvision import datasets, transforms


class SyntheticDataset(TensorDataset):
    """TensorDataset with a `.targets` attribute matching torchvision datasets."""

    def __init__(self, features: torch.Tensor, targets: torch.Tensor, num_classes: int):
        super().__init__(features, targets)
        self.targets = targets
        self.num_classes = num_classes
        self.n_features = features.shape[1]


def load_synthetic_gmm(
    n_train: int = 4000,
    n_test: int = 1000,
    n_features: int = 20,
    n_classes: int = 5,
    seed: int = 42,
) -> Tuple[SyntheticDataset, SyntheticDataset]:
    """Generate a multi-class Gaussian mixture dataset with heterogeneous class difficulty.

    Classes have distinct cluster centers and class-dependent feature scales/spreads
    so that non-IID clients naturally exhibit heterogeneous gradient norms.
    """
    rng = np.random.default_rng(seed)

    # Create well-separated class centroids in R^n_features
    centroids = rng.normal(0.0, 1.5, size=(n_classes, n_features))
    # Vary cluster scale across classes so rare/hard classes have larger curvature/norms
    class_scales = np.linspace(0.65, 1.45, n_classes)

    def _sample(n_total: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Mildly imbalanced or balanced base classes; let Dirichlet drive client skew
        counts = np.full(n_classes, n_total // n_classes, dtype=int)
        counts[: n_total % n_classes] += 1

        xs = []
        ys = []
        for cls_idx in range(n_classes):
            n_c = counts[cls_idx]
            cov_scale = class_scales[cls_idx]
            pts = centroids[cls_idx] + rng.normal(0.0, cov_scale, size=(n_c, n_features))
            xs.append(pts.astype(np.float32))
            ys.append(np.full(n_c, cls_idx, dtype=np.int64))

        x_arr = np.vstack(xs)
        y_arr = np.concatenate(ys)
        perm = rng.permutation(len(y_arr))
        return torch.from_numpy(x_arr[perm]), torch.from_numpy(y_arr[perm])

    x_tr, y_tr = _sample(n_train)
    x_te, y_te = _sample(n_test)

    # Standardize using train statistics
    mean = x_tr.mean(dim=0, keepdim=True)
    std = x_tr.std(dim=0, keepdim=True).clamp(min=1e-6)
    x_tr = (x_tr - mean) / std
    x_te = (x_te - mean) / std

    return (
        SyntheticDataset(x_tr, y_tr, num_classes=n_classes),
        SyntheticDataset(x_te, y_te, num_classes=n_classes),
    )


def load_mnist(data_dir: str | Path = "./data") -> Tuple[Dataset, Dataset]:
    """Load MNIST train and test datasets pre-materialized as normalized TensorDatasets."""
    data_path = str(data_dir)
    raw_tr = datasets.MNIST(root=data_path, train=True, download=True)
    raw_te = datasets.MNIST(root=data_path, train=False, download=True)

    x_tr = (raw_tr.data.unsqueeze(1).float() / 255.0 - 0.1307) / 0.3081
    x_te = (raw_te.data.unsqueeze(1).float() / 255.0 - 0.1307) / 0.3081
    y_tr = raw_tr.targets.long()
    y_te = raw_te.targets.long()

    return (
        SyntheticDataset(x_tr, y_tr, num_classes=10),
        SyntheticDataset(x_te, y_te, num_classes=10),
    )


def load_dataset(
    name: str = "synthetic",
    data_dir: str | Path = "./data",
    seed: int = 42,
) -> Tuple[Dataset, Dataset, int]:
    """Unified dataset loader returning (train_dataset, test_dataset, num_classes)."""
    key = name.lower().strip()
    if key == "synthetic":
        tr, te = load_synthetic_gmm(seed=seed)
        return tr, te, tr.num_classes
    if key == "mnist":
        tr, te = load_mnist(data_dir=data_dir)
        return tr, te, 10
    raise ValueError(f"Unknown dataset '{name}'. Expected 'synthetic' or 'mnist'.")


def _extract_targets(targets) -> np.ndarray:
    if isinstance(targets, torch.Tensor):
        return targets.detach().cpu().numpy().astype(np.int64)
    return np.asarray(targets, dtype=np.int64)


def dirichlet_partition(
    targets,
    num_clients: int,
    alpha: float,
    seed: int = 42,
    min_size: int = 10,
    quantity_skew_beta: Optional[float] = None,
) -> List[List[int]]:
    """Partition dataset indices across clients via Dirichlet(alpha) label distribution.

    Follows Hsu et al. (2019). Every sample index is assigned to exactly one client.
    Smaller `alpha` creates sharper label skew (alpha -> inf approaches IID).
    Optional `quantity_skew_beta` applies a Dirichlet(beta) quantity multiplier across clients.
    """
    if num_clients <= 0:
        raise ValueError("num_clients must be positive.")
    if alpha <= 0:
        raise ValueError("alpha must be positive.")

    y = _extract_targets(targets)
    n_samples = len(y)
    if n_samples < num_clients:
        raise ValueError(f"Cannot partition {n_samples} samples among {num_clients} clients.")

    effective_min_size = min(min_size, max(1, n_samples // (num_clients * 2)))
    classes = np.unique(y)
    rng = np.random.default_rng(seed)

    # Optional quantity weights per client
    if quantity_skew_beta is not None and quantity_skew_beta > 0:
        qty_weights = rng.dirichlet(np.full(num_clients, quantity_skew_beta))
        qty_weights = np.clip(qty_weights, 1e-3, None)
        qty_weights /= qty_weights.sum()
    else:
        qty_weights = None

    best_partitions: Optional[List[List[int]]] = None
    best_min_len = -1

    for _ in range(50):
        client_idx: List[List[int]] = [[] for _ in range(num_clients)]
        for cls in classes:
            cls_indices = np.where(y == cls)[0].copy()
            rng.shuffle(cls_indices)

            proportions = rng.dirichlet(np.full(num_clients, alpha))
            if qty_weights is not None:
                proportions = proportions * qty_weights
                proportions = proportions / proportions.sum()

            # Compute integer split points preserving exact sum == len(cls_indices)
            cum_props = np.cumsum(proportions)[:-1]
            split_points = (cum_props * len(cls_indices)).astype(int)
            splits = np.split(cls_indices, split_points)
            for cid, part in enumerate(splits):
                if len(part) > 0:
                    client_idx[cid].extend(part.tolist())

        min_len = min(len(c) for c in client_idx)
        if min_len > best_min_len:
            best_min_len = min_len
            best_partitions = client_idx
        if min_len >= effective_min_size:
            break

    assert best_partitions is not None
    # Guarantee no empty client while strictly preserving exact disjoint partition
    for cid in range(num_clients):
        if len(best_partitions[cid]) == 0:
            donor = max(range(num_clients), key=lambda i: len(best_partitions[i]))
            best_partitions[cid].append(best_partitions[donor].pop())

    for cid in range(num_clients):
        rng.shuffle(best_partitions[cid])

    return best_partitions


def compute_client_dominant_labels(targets, client_indices: List[List[int]]) -> Dict[int, int]:
    """Return mapping client_id -> most frequent label in that client's local dataset."""
    y = _extract_targets(targets)
    dominant: Dict[int, int] = {}
    for cid, idxs in enumerate(client_indices):
        if not idxs:
            dominant[cid] = -1
            continue
        vals, counts = np.unique(y[idxs], return_counts=True)
        dominant[cid] = int(vals[np.argmax(counts)])
    return dominant


def get_client_label_matrix(
    targets,
    client_indices: List[List[int]],
    num_classes: int,
) -> np.ndarray:
    """Return a (num_clients, num_classes) integer matrix of sample counts per client/class."""
    y = _extract_targets(targets)
    mat = np.zeros((len(client_indices), num_classes), dtype=np.int64)
    for cid, idxs in enumerate(client_indices):
        if idxs:
            counts = np.bincount(y[idxs], minlength=num_classes)
            mat[cid, : len(counts)] = counts[:num_classes]
    return mat
