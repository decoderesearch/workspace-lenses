"""A tiny CPU-only Inkling 2 (looped trunk) for the visit adapter and its rule surgery.

Six layers, blocks of two, a core of layers 2-3 run three times (10 visits),
sliding and full attention alternating so the core has a full-attention layer
(q/k/v input norms, dynamic short convolutions) and the prelude and coda too.
Random weights, float32, eager attention, so the rule surgery's rewritten
depth-attention mixes are value-exact against the stock forward.
"""

from __future__ import annotations

import torch as t

from workspace_lenses.families.inkling_model import InklingLensModel
from workspace_lenses.tests.tiny_qwen import TINY_QWEN_VOCAB_SIZE, ByteVocabTokenizer

TINY_INKLING_LAYERS = 6
TINY_INKLING_CORE = (2, 4)
TINY_INKLING_PASSES = 3
TINY_INKLING_VISITS = 2 + 3 * 2 + 2


def tiny_inkling_config():
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

    return Inkling2LoopTextConfig(
        vocab_size=TINY_QWEN_VOCAB_SIZE,
        hidden_size=32,
        num_hidden_layers=TINY_INKLING_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=8,
        sliding_window_size=8,
        rel_extent=16,
        d_rel=4,
        log_scaling_n_floor=4,  # so the full layers' log scaling is active at test lengths
        moe_intermediate_size=16,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=2,
        layer_types=["hybrid_sliding", "hybrid"] * 3,
        loop_config={
            "core_start": TINY_INKLING_CORE[0],
            "core_end": TINY_INKLING_CORE[1],
            "num_passes": 3,
            "gate_rank": 8,
        },
        eos_token_id=None,
        attn_implementation="eager",
    )


def tiny_inkling_hf(seed: int = 0):
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

    t.manual_seed(seed)
    config = tiny_inkling_config()
    config._attn_implementation = "eager"
    model = Inkling2LoopForCausalLM(config).float().eval()
    # post_init leaves the learned queries, gates and biases at zero; randomize every
    # parameter so the mixes, gates and routing are non-trivial
    generator = t.Generator().manual_seed(seed + 1)
    with t.no_grad():
        for name, param in model.named_parameters():
            scale = 0.5 if param.ndim == 1 and "norm" in name else 0.2
            param.copy_(
                t.randn(param.shape, generator=generator) * scale + (1.0 if "norm" in name else 0.0)
            )
        for name, buf in model.named_buffers():
            if "e_score_correction_bias" in name:
                buf.copy_(t.randn(buf.shape, generator=generator) * 0.1)
    return model


def wrap_tiny_inkling(seed: int = 0) -> InklingLensModel:
    return InklingLensModel(tiny_inkling_hf(seed), ByteVocabTokenizer())
