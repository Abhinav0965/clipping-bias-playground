"""Evaluation and clipping bias metrics for DP-FedAvg."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    num_classes: int,
    device: torch.device,
) -> Tuple[float, float, List[float]]:
    """Evaluate global model on test_loader.

    Returns:
        (mean_loss, overall_accuracy, per_class_accuracy_list)
    """
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_samples = 0
    class_correct = np.zeros(num_classes, dtype=np.int64)
    class_total = np.zeros(num_classes, dtype=np.int64)

    if isinstance(test_loader.dataset, TensorDataset):
        x_all, y_all = test_loader.dataset.tensors
        n_total = x_all.size(0)
        bs = test_loader.batch_size or 512
        for start in range(0, n_total, bs):
            x_batch = x_all[start : start + bs].to(device)
            y_batch = y_all[start : start + bs].to(device)
            logits = model(x_batch)
            total_loss += float(criterion(logits, y_batch).item())
            preds = logits.argmax(dim=1)
            total_samples += y_batch.size(0)
            for cls in range(num_classes):
                mask = y_batch == cls
                if mask.any():
                    class_total[cls] += int(mask.sum().item())
                    class_correct[cls] += int((preds[mask] == cls).sum().item())
    else:
        for x_batch, y_batch in test_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model(x_batch)
            total_loss += float(criterion(logits, y_batch).item())
            preds = logits.argmax(dim=1)
            total_samples += y_batch.size(0)

            for cls in range(num_classes):
                mask = y_batch == cls
                if mask.any():
                    class_total[cls] += int(mask.sum().item())
                    class_correct[cls] += int((preds[mask] == cls).sum().item())

    mean_loss = total_loss / max(1, total_samples)
    overall_acc = float(class_correct.sum() / max(1, class_total.sum()))
    per_class_acc = [
        float(class_correct[c] / class_total[c]) if class_total[c] > 0 else 0.0
        for c in range(num_classes)
    ]
    return mean_loss, overall_acc, per_class_acc


def compute_round_metrics(
    round_idx: int,
    unclipped_deltas: List[torch.Tensor],
    clipped_deltas: List[torch.Tensor],
    unclipped_norms: np.ndarray,
    clip_mask: np.ndarray,
    clip_norm_used: float,
    sampled_client_ids: Sequence[int],
    client_dominant_labels: Dict[int, int],
    test_loss: float,
    test_acc: float,
    per_class_acc: List[float],
    epsilon: float,
) -> Tuple[Dict[str, object], Dict[int, float], Dict[int, float]]:
    """Compute all round-level bias, norm, fairness, and utility metrics."""
    unclipped_mean = torch.stack(unclipped_deltas, dim=0).mean(dim=0)
    clipped_mean = torch.stack(clipped_deltas, dim=0).mean(dim=0)

    bias_vec = clipped_mean - unclipped_mean
    bias_norm = float(torch.linalg.vector_norm(bias_vec, ord=2).item())
    unclipped_mean_norm = float(torch.linalg.vector_norm(unclipped_mean, ord=2).item())
    clipped_mean_norm = float(torch.linalg.vector_norm(clipped_mean, ord=2).item())

    if unclipped_mean_norm < 1e-12 and clipped_mean_norm < 1e-12:
        cosine_sim = 1.0
    elif unclipped_mean_norm < 1e-12 or clipped_mean_norm < 1e-12:
        cosine_sim = 0.0
    else:
        cosine_sim = float(
            F.cosine_similarity(
                clipped_mean.unsqueeze(0),
                unclipped_mean.unsqueeze(0),
                dim=1,
            ).item()
        )

    clip_rate = float(np.mean(clip_mask)) if len(clip_mask) > 0 else 0.0
    norm_median = float(np.median(unclipped_norms)) if len(unclipped_norms) else 0.0
    norm_p90 = float(np.percentile(unclipped_norms, 90)) if len(unclipped_norms) else 0.0
    norm_mean = float(np.mean(unclipped_norms)) if len(unclipped_norms) else 0.0
    norm_max = float(np.max(unclipped_norms)) if len(unclipped_norms) else 0.0

    # Group clip rate & mean norm by sampled client's dominant label
    group_clipped: Dict[int, List[float]] = {}
    group_norms: Dict[int, List[float]] = {}
    for idx, cid in enumerate(sampled_client_ids):
        dom = client_dominant_labels.get(int(cid), -1)
        group_clipped.setdefault(dom, []).append(float(clip_mask[idx]))
        group_norms.setdefault(dom, []).append(float(unclipped_norms[idx]))

    group_clip_rates = {cls: float(np.mean(vals)) for cls, vals in group_clipped.items()}
    group_mean_norms = {cls: float(np.mean(vals)) for cls, vals in group_norms.items()}

    row: Dict[str, object] = {
        "round": int(round_idx),
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "clip_rate": clip_rate,
        "bias_norm": bias_norm,
        "bias_rel": bias_norm / (unclipped_mean_norm + 1e-12),
        "unclipped_mean_norm": unclipped_mean_norm,
        "clipped_mean_norm": clipped_mean_norm,
        "cosine_sim": cosine_sim,
        "norm_median": norm_median,
        "norm_p90": norm_p90,
        "norm_mean": norm_mean,
        "norm_max": norm_max,
        "clip_norm_used": float(clip_norm_used),
        "epsilon": float(epsilon),
    }
    for cls_idx, acc in enumerate(per_class_acc):
        row[f"acc_class_{cls_idx}"] = float(acc)

    return row, group_clip_rates, group_mean_norms
