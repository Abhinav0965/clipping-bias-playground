"""Unit tests for Dirichlet partitioning and dataset utilities."""

import numpy as np

from fl.data import (
    compute_client_dominant_labels,
    dirichlet_partition,
    get_client_label_matrix,
    load_synthetic_gmm,
)


def _mean_client_label_entropy(label_matrix: np.ndarray) -> float:
    probs = label_matrix / np.maximum(label_matrix.sum(axis=1, keepdims=True), 1)
    # Shannon entropy per client
    eps = 1e-12
    ent = -np.sum(probs * np.log(probs + eps), axis=1)
    return float(np.mean(ent))


def test_dirichlet_partition_covers_all_samples_exactly_once():
    train_ds, _, num_classes = None, None, 5
    tr, _ = load_synthetic_gmm(n_train=1000, n_test=200, n_classes=num_classes, seed=7)
    n_clients = 25

    for alpha in [100.0, 1.0, 0.5, 0.1]:
        parts = dirichlet_partition(tr.targets, num_clients=n_clients, alpha=alpha, seed=7)
        assert len(parts) == n_clients
        assert all(len(p) > 0 for p in parts)

        flat = [idx for p in parts for idx in p]
        assert len(flat) == len(tr)
        assert set(flat) == set(range(len(tr)))


def test_dirichlet_skew_increases_as_alpha_decreases():
    tr, _ = load_synthetic_gmm(n_train=3000, n_test=300, n_classes=5, seed=11)
    n_clients = 30

    entropies = []
    for alpha in [100.0, 1.0, 0.1]:
        parts = dirichlet_partition(tr.targets, num_clients=n_clients, alpha=alpha, seed=11)
        mat = get_client_label_matrix(tr.targets, parts, num_classes=5)
        entropies.append(_mean_client_label_entropy(mat))

    # Lower alpha => lower within-client label entropy (higher label skew)
    assert entropies[0] > entropies[1] > entropies[2]


def test_dominant_labels_match_label_matrix():
    tr, _ = load_synthetic_gmm(n_train=500, n_test=100, n_classes=5, seed=3)
    parts = dirichlet_partition(tr.targets, num_clients=10, alpha=0.5, seed=3)
    mat = get_client_label_matrix(tr.targets, parts, num_classes=5)
    dom = compute_client_dominant_labels(tr.targets, parts)
    for cid in range(10):
        assert dom[cid] == int(np.argmax(mat[cid]))
