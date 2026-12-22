"""Chunked router fitting and router merging give the router of one full fit."""

from __future__ import annotations

import pytest
import torch

from workspace_lenses.core.jlens.tests.tiny import TinyDecoder
from workspace_lenses.fit.routing.router import ActivationRouterCollection
from workspace_lenses.jpp_cli import fit_router
from workspace_lenses.tests.fixtures import MIXED_SEMANTIC_PROMPT

PROMPTS = [MIXED_SEMANTIC_PROMPT, "klmnopqrst " * 3, "abcdefghij " * 3]
LAYERS = [0, 1, 2, 3]


def _fit(model: TinyDecoder, **kwargs: object) -> ActivationRouterCollection:
    return fit_router(
        model,
        PROMPTS,
        layers=LAYERS,
        num_clusters=2,
        projection_dim=4,
        skip_first_n_positions=2,
        max_seq_len=64,
        seed=0,
        **kwargs,  # type: ignore[arg-type]
    )


def _assert_same(a: ActivationRouterCollection, b: ActivationRouterCollection) -> None:
    assert list(a.layer_routers_L_dict) == list(b.layer_routers_L_dict)
    for layer in a.layer_routers_L_dict:
        ra, rb = a.layer_routers_L_dict[layer], b.layer_routers_L_dict[layer]
        assert torch.equal(ra.pca_mean_N, rb.pca_mean_N)
        assert torch.equal(ra.pca_components_ND, rb.pca_components_ND)
        assert torch.equal(ra.centroids_ED, rb.centroids_ED)


@pytest.mark.parametrize("chunks", [2, 3, 4, 9])
def test_chunked_router_equals_one_fit(chunks: int) -> None:
    model = TinyDecoder(n_layers=5, d_model=8)
    _assert_same(_fit(model), _fit(model, chunks=chunks))


def test_merge_joins_disjoint_layer_routers() -> None:
    model = TinyDecoder(n_layers=5, d_model=8)
    whole = _fit(model)
    parts = []
    for layers in ([2, 3], [0, 1]):
        part = ActivationRouterCollection(2, 4, seed=0)
        part.layer_routers_L_dict = {k: whole.layer_routers_L_dict[k] for k in layers}
        parts.append(part)
    _assert_same(whole, ActivationRouterCollection.merge(parts))


def test_merge_refuses_overlap_and_other_settings() -> None:
    model = TinyDecoder(n_layers=5, d_model=8)
    whole = _fit(model)
    with pytest.raises(ValueError, match="repeats layers"):
        ActivationRouterCollection.merge([whole, whole])
    other = ActivationRouterCollection(3, 4, seed=0)
    with pytest.raises(ValueError, match="other settings"):
        ActivationRouterCollection.merge([whole, other])


def test_fit_device_cpu_matches_default() -> None:
    model = TinyDecoder(n_layers=5, d_model=8)
    _assert_same(_fit(model), _fit(model, fit_device="cpu"))
