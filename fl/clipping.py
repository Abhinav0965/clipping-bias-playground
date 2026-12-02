"""Clipping strategies for DP-FedAvg."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


class ClippingMethod(str, Enum):
    FIXED = "fixed"
    ADAPTIVE = "adaptive"
    NORMALIZE = "normalize"
    PER_LAYER = "per_layer"
    NONE = "none"


@dataclass
class ClipResult:
    """Output of clipping client updates for a single round."""

    clipped_deltas: List[torch.Tensor]
    unclipped_norms: np.ndarray
    clip_mask: np.ndarray  # True where ||delta_k|| > C
    clip_norm_used: float
    next_clip_norm: float


def clip_vector_l2(vec: torch.Tensor, clip_norm: float) -> torch.Tensor:
    """Clip a single 1D update vector to L2 norm at most `clip_norm`."""
    if clip_norm <= 0:
        raise ValueError("clip_norm must be positive.")
    norm = torch.linalg.vector_norm(vec, ord=2).item()
    if norm > clip_norm:
        return vec * (clip_norm / (norm + 1e-12))
    return vec.clone()


def normalize_vector_l2(vec: torch.Tensor, target_norm: float) -> torch.Tensor:
    """Rescale a 1D update vector to exact L2 norm `target_norm` (if non-zero)."""
    if target_norm <= 0:
        raise ValueError("target_norm must be positive.")
    norm = torch.linalg.vector_norm(vec, ord=2).item()
    if norm <= 1e-12:
        return torch.zeros_like(vec)
    return vec * (target_norm / norm)


def clip_vector_per_layer(
    vec: torch.Tensor,
    layer_slices: Sequence[Tuple[int, int]],
    clip_norm: float,
) -> torch.Tensor:
    """Clip each parameter tensor independently with dimension-proportional budgets.

    Each layer l gets budget C_l = C * sqrt(d_l / D), so sum_l C_l^2 = C^2 and
    the overall concatenated vector strictly satisfies ||clipped||_2 <= C.
    """
    if clip_norm <= 0:
        raise ValueError("clip_norm must be positive.")
    total_dim = sum(end - start for start, end in layer_slices)
    if total_dim == 0:
        return vec.clone()

    out = vec.clone()
    for start, end in layer_slices:
        layer_dim = end - start
        c_l = clip_norm * np.sqrt(layer_dim / total_dim)
        sub = out[start:end]
        sub_norm = torch.linalg.vector_norm(sub, ord=2).item()
        if sub_norm > c_l:
            out[start:end] = sub * (c_l / (sub_norm + 1e-12))
    return out


def clip_updates(
    deltas: List[torch.Tensor],
    method: str | ClippingMethod,
    clip_norm: float,
    layer_slices: Optional[Sequence[Tuple[int, int]]] = None,
    target_quantile: float = 0.5,
    adaptive_lr: float = 0.2,
    bit_noise_std: float = 0.0,
    rng: Optional[np.random.Generator] = None,
    min_clip_norm: float = 1e-3,
    max_clip_norm: float = 100.0,
) -> ClipResult:
    """Apply the selected clipping rule to a list of flattened client update vectors."""
    m_enum = ClippingMethod(method)
    norms = np.array(
        [torch.linalg.vector_norm(d, ord=2).item() for d in deltas],
        dtype=np.float64,
    )

    if m_enum == ClippingMethod.NONE:
        return ClipResult(
            clipped_deltas=[d.clone() for d in deltas],
            unclipped_norms=norms,
            clip_mask=np.zeros(len(deltas), dtype=bool),
            clip_norm_used=float("inf"),
            next_clip_norm=float("inf"),
        )

    if clip_norm <= 0:
        raise ValueError("clip_norm must be positive for private clipping methods.")

    if m_enum == ClippingMethod.FIXED:
        clipped = [clip_vector_l2(d, clip_norm) for d in deltas]
        clip_mask = norms > clip_norm
        next_c = clip_norm

    elif m_enum == ClippingMethod.NORMALIZE:
        clipped = [normalize_vector_l2(d, clip_norm) for d in deltas]
        # Every non-zero update is rescaled; mark updates exceeding C as clipped for tracking
        clip_mask = norms > clip_norm
        next_c = clip_norm

    elif m_enum == ClippingMethod.PER_LAYER:
        if layer_slices is None:
            raise ValueError("layer_slices must be provided for per_layer clipping.")
        clipped = [clip_vector_per_layer(d, layer_slices, clip_norm) for d in deltas]
        # Track both global norm exceeding or any layer altered
        clipped_norms = np.array(
            [torch.linalg.vector_norm(c, ord=2).item() for c in clipped],
            dtype=np.float64,
        )
        clip_mask = np.abs(norms - clipped_norms) > 1e-7
        next_c = clip_norm

    elif m_enum == ClippingMethod.ADAPTIVE:
        # Andrew et al. (2021): quantile-based adaptive clipping
        clipped = [clip_vector_l2(d, clip_norm) for d in deltas]
        clip_mask = norms > clip_norm
        unclipped_indicators = (norms <= clip_norm).astype(np.float64)
        frac_unclipped = float(np.mean(unclipped_indicators))
        if bit_noise_std > 0.0 and len(deltas) > 0:
            gen = rng if rng is not None else np.random.default_rng()
            frac_unclipped += float(gen.normal(0.0, bit_noise_std / len(deltas)))
        # Update rule: C_{t+1} = C_t * exp(-eta_C * (b_bar - gamma))
        next_c = float(
            np.clip(
                clip_norm * np.exp(-adaptive_lr * (frac_unclipped - target_quantile)),
                min_clip_norm,
                max_clip_norm,
            )
        )

    else:
        raise ValueError(f"Unsupported clipping method: {method}")

    return ClipResult(
        clipped_deltas=clipped,
        unclipped_norms=norms,
        clip_mask=clip_mask,
        clip_norm_used=float(clip_norm),
        next_clip_norm=float(next_c),
    )
