"""Our layer layout agrees with interp-engine's.

A lens indexes layers by ``HFLensModel.layers``; the Neuronpedia inference server reads it
through interp-engine, which finds the same blocks with ``interp_engine.arch.resolve_arch``.
If the two ever pick different modules (or a different count), a lens fitted here would be
applied to the wrong layers there, so check it on every tiny model we build.
"""

from __future__ import annotations

import pytest
from interp_engine.arch import resolve_arch

from workspace_lenses.core import jlens
from workspace_lenses.tests import tiny_deepseek, tiny_gemma_llama, tiny_gemma_olmo, tiny_qwen
from workspace_lenses.tests.tiny_qwen import ByteVocabTokenizer

BUILDERS = {
    "gemma2": tiny_gemma_llama.build_tiny_gemma2,
    "gemma3": tiny_gemma_llama.build_tiny_gemma3,
    "gemma3_multimodal": tiny_gemma_llama.build_tiny_gemma3_multimodal,
    "llama": tiny_gemma_llama.build_tiny_llama,
    "gemma4": tiny_gemma_olmo.build_tiny_gemma4,
    "gemma4_multimodal": tiny_gemma_olmo.build_tiny_gemma4_multimodal,
    "olmo3": tiny_gemma_olmo.build_tiny_olmo3,
    "qwen3_5": tiny_qwen.build_tiny_qwen3_5,
    "qwen3_5_moe": tiny_qwen.build_tiny_qwen3_5_moe,
    "deepseek_v4": tiny_deepseek.build_tiny_deepseek,
}


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_layer_layout_matches_interp_engine(name: str) -> None:
    hf_model = BUILDERS[name]()
    ours = jlens.from_hf(hf_model, ByteVocabTokenizer())
    arch = resolve_arch(hf_model, hf_model.config)

    assert len(ours.layers) == len(arch.decoder_layers)
    assert all(a is b for a, b in zip(ours.layers, arch.decoder_layers, strict=True))
    assert ours.n_layers == arch.n_layers
    assert ours.d_model == arch.d_model
    assert ours._final_norm is arch.final_norm
    assert ours._embed_tokens is arch.embed
    assert ours._lm_head is arch.lm_head
