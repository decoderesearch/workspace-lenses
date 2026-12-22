"""``jlens.from_hf`` finds the decoder on the non-Llama-style layouts too (GPT-2, Pythia, Phi).

For each, the lens model's ``unembed`` of the last block's output must reproduce the
model's own logits: that checks the layers, the final norm and the unembedding together.
"""

from __future__ import annotations

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from workspace_lenses.core import jlens
from workspace_lenses.core.jlens.hooks import ActivationRecorder
from workspace_lenses.tests.tiny_qwen import ByteVocabTokenizer

CONFIGS = {
    "gpt2": dict(n_embd=32, n_layer=2, n_head=4, vocab_size=300, n_positions=64),
    "gpt_neox": dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=300,
    ),
    "phi": dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=300,
    ),
    "llama": dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=300,
    ),
}


@pytest.mark.parametrize("model_type", sorted(CONFIGS))
def test_layout_reproduces_model_logits(model_type: str) -> None:
    torch.manual_seed(0)
    config = AutoConfig.for_model(model_type, **CONFIGS[model_type])
    hf_model = AutoModelForCausalLM.from_config(config).eval()
    lens_model = jlens.from_hf(hf_model, ByteVocabTokenizer())
    assert len(lens_model.layers) == config.num_hidden_layers

    input_ids = torch.randint(0, 300, (1, 7))
    with torch.no_grad(), ActivationRecorder([lens_model.layers[-1]], at=[0]) as recorder:
        logits = hf_model(input_ids=input_ids).logits
    last_block = recorder.activations[0]
    with torch.no_grad():
        torch.testing.assert_close(lens_model.unembed(last_block), logits)
