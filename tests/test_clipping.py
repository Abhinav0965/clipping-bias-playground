"""Unit tests for clipping strategies."""

import numpy as np
import torch

from fl.clipping import (
    ClippingMethod,
    clip_updates,
    clip_vector_l2,
    clip_vector_per_layer,
    normalize_vector_l2,
)


def test_fixed_clipping_norm_and_unchanged():
    c = 2.0
    small = torch.tensor([0.5, 0.5, 0.5])  # norm ~ 0.866 < 2.0
    large = torch.tensor([3.0, 4.0, 0.0])  # norm = 5.0 > 2.0

    clipped_small = clip_vector_l2(small, c)
    clipped_large = clip_vector_l2(large, c)

    assert torch.allclose(clipped_small, small)
    assert np.isclose(torch.linalg.vector_norm(clipped_large).item(), c, atol=1e-6)
    # Direction preserved
    cos = torch.nn.functional.cosine_similarity(clipped_large.unsqueeze(0), large.unsqueeze(0)).item()
    assert np.isclose(cos, 1.0, atol=1e-6)


def test_normalize_clipping_exact_norm():
    c = 1.5
    v1 = torch.tensor([0.1, 0.2, 0.2])
    v2 = torch.tensor([10.0, 0.0, 0.0])
    v_zero = torch.zeros(3)

    n1 = normalize_vector_l2(v1, c)
    n2 = normalize_vector_l2(v2, c)
    nz = normalize_vector_l2(v_zero, c)

    assert np.isclose(torch.linalg.vector_norm(n1).item(), c, atol=1e-6)
    assert np.isclose(torch.linalg.vector_norm(n2).item(), c, atol=1e-6)
    assert torch.allclose(nz, v_zero)


def test_per_layer_clipping_respects_global_bound():
    c = 2.0
    slices = [(0, 4), (4, 10)]
    vec = torch.tensor([5.0, 5.0, 5.0, 5.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    out = clip_vector_per_layer(vec, slices, c)
    assert torch.linalg.vector_norm(out).item() <= c + 1e-6


def test_adaptive_clipping_moves_in_correct_direction():
    # All deltas larger than C -> frac_unclipped = 0 < 0.5 -> C should increase
    deltas_large = [torch.ones(10) * 2.0 for _ in range(8)]
    res_up = clip_updates(
        deltas_large, method=ClippingMethod.ADAPTIVE, clip_norm=1.0, target_quantile=0.5, adaptive_lr=0.2
    )
    assert res_up.next_clip_norm > 1.0
    assert np.isclose(res_up.clip_mask.mean(), 1.0)

    # All deltas smaller than C -> frac_unclipped = 1 > 0.5 -> C should decrease
    deltas_small = [torch.ones(10) * 0.1 for _ in range(8)]
    res_down = clip_updates(
        deltas_small, method=ClippingMethod.ADAPTIVE, clip_norm=5.0, target_quantile=0.5, adaptive_lr=0.2
    )
    assert res_down.next_clip_norm < 5.0
    assert np.isclose(res_down.clip_mask.mean(), 0.0)


def test_none_clipping_leaves_deltas_unchanged():
    deltas = [torch.randn(15) * 10.0 for _ in range(5)]
    res = clip_updates(deltas, method="none", clip_norm=0.5)
    for orig, out in zip(deltas, res.clipped_deltas):
        assert torch.allclose(orig, out)
    assert not res.clip_mask.any()
