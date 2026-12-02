"""Local client training and parameter vector helpers."""

from __future__ import annotations

import copy
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset


def get_layer_slices(model: nn.Module) -> List[Tuple[int, int]]:
    """Return (start, end) index slices for each trainable parameter tensor."""
    slices: List[Tuple[int, int]] = []
    offset = 0
    for p in model.parameters():
        if p.requires_grad:
            numel = p.numel()
            slices.append((offset, offset + numel))
            offset += numel
    return slices


def flatten_params(model: nn.Module) -> torch.Tensor:
    """Flatten all trainable model parameters into a single 1D tensor."""
    return torch.cat([p.detach().reshape(-1) for p in model.parameters() if p.requires_grad])


def apply_flat_update(model: nn.Module, update_vec: torch.Tensor, scale: float = 1.0) -> None:
    """Add `scale * update_vec` in-place to the trainable parameters of `model`."""
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            if not p.requires_grad:
                continue
            numel = p.numel()
            chunk = update_vec[offset : offset + numel].view_as(p).to(p.device, dtype=p.dtype)
            p.add_(chunk, alpha=scale)
            offset += numel


def train_client(
    global_model: nn.Module,
    dataset: Dataset,
    indices: Sequence[int],
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    local_model_buf: nn.Module | None = None,
    global_vec_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run local SGD from `global_model` on `indices` and return weight delta (w_local - w_global)."""
    if local_model_buf is None:
        local_model = copy.deepcopy(global_model).to(device)
    else:
        local_model = local_model_buf
        local_model.load_state_dict(global_model.state_dict())
    local_model.train()

    global_vec = global_vec_buf if global_vec_buf is not None else flatten_params(global_model).to(device)
    criterion = nn.CrossEntropyLoss()

    if isinstance(dataset, TensorDataset):
        x_all, y_all = dataset.tensors
        idx_tensor = torch.as_tensor(list(indices), dtype=torch.long, device=x_all.device)
        x_loc = x_all[idx_tensor].to(device)
        y_loc = y_all[idx_tensor].to(device)
        n_loc = x_loc.size(0)
        eff_bs = max(1, min(int(batch_size), n_loc))

        for _ in range(epochs):
            perm = torch.randperm(n_loc, device=device)
            for start in range(0, n_loc, eff_bs):
                b_idx = perm[start : start + eff_bs]
                local_model.zero_grad(set_to_none=True)
                logits = local_model(x_loc[b_idx])
                loss = criterion(logits, y_loc[b_idx])
                loss.backward()
                with torch.no_grad():
                    for p in local_model.parameters():
                        if p.grad is not None:
                            p.add_(p.grad, alpha=-lr)
    else:
        subset = Subset(dataset, list(indices))
        eff_bs = max(1, min(int(batch_size), len(subset)))
        loader = DataLoader(subset, batch_size=eff_bs, shuffle=True, drop_last=False)

        for _ in range(epochs):
            for x_batch, y_batch in loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                local_model.zero_grad(set_to_none=True)
                logits = local_model(x_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                with torch.no_grad():
                    for p in local_model.parameters():
                        if p.grad is not None:
                            p.add_(p.grad, alpha=-lr)

    local_vec = flatten_params(local_model).to(device)
    return local_vec - global_vec
