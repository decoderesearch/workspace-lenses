"""Check the registered families on tiny random models before a GPU hour is spent.

For Gemma 2, Gemma 3 and Llama (``rlens`` preset) and Qwen3-MoE (``r+moe-noshared``,
eager experts kernel), in fp32 and bf16: the RelP rules leave the forward bit-exact,
patch every residual-stream norm and every MLP or experts module and no
attention-internal norm, and change the backward. A transformers upgrade that
breaks one of the equivalences fails here. Run with
``workspace-lenses families selftest``.
"""

from __future__ import annotations

import torch

from workspace_lenses.families.lrp import apply_lrp_rules_for_mode

FAMILIES = ("gemma2", "gemma3", "llama", "qwen3_moe")
PRESETS = {"qwen3_moe": "r+moe-noshared"}


def tiny_model(family: str) -> torch.nn.Module:
    """A random 3-layer model of ``family`` in fp32, norm weights moved off 0 and 1."""
    from transformers import AutoModelForCausalLM, Gemma2Config, Gemma3TextConfig, LlamaConfig

    common = {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "max_position_embeddings": 64,
    }
    if family == "qwen3_moe":
        return tiny_qwen3_moe()
    if family == "gemma2":
        config = Gemma2Config(**common, hidden_activation="gelu_pytorch_tanh")
    elif family == "gemma3":
        config = Gemma3TextConfig(**common, hidden_activation="gelu_pytorch_tanh", sliding_window=8)
    else:
        config = LlamaConfig(**common)
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.add_(torch.randn_like(p) * 0.1)
    return model.eval()


def tiny_qwen3_moe(seed: int = 0, num_layers: int = 3, experts: str = "eager"):
    """A random tiny Qwen3-MoE in fp32. ``experts`` is the transformers experts kernel: the
    patched experts are the eager loop, so the bit-exact check compares against ``eager``;
    the transformers default, ``grouped_mm``, sums in another order."""
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.for_model(
        "qwen3_moe",
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=8,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        max_position_embeddings=64,
    )
    config._attn_implementation = "eager"
    config._experts_implementation = experts
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(config)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.add_(torch.randn_like(p) * 0.1)
    return model.eval()


def selftest(families: tuple[str, ...] = FAMILIES) -> list[str]:
    """Run the checks; return one line per family and dtype. Raises on any miss."""
    lines = []
    for family in families:
        mode = PRESETS.get(family, "rlens")
        for dtype in (torch.float32, torch.bfloat16):
            model = tiny_model(family).to(dtype)
            ids = torch.randint(0, 128, (2, 12))
            with torch.no_grad():
                stock = model(ids, use_cache=False).logits
                with apply_lrp_rules_for_mode(model.model, mode) as report:
                    patched = model(ids, use_cache=False).logits
            if not torch.equal(stock, patched):
                raise AssertionError(f"{family} {dtype}: the RelP rules changed the forward")
            assert report is not None
            n = model.config.num_hidden_layers
            per_layer = 4 if family.startswith("gemma") else 2
            mlps = report.mlp_rule + report.moe_experts
            if len(mlps) != n:
                raise AssertionError(f"{family}: MLPs patched {mlps}")
            if len(report.ln_rule) != per_layer * n + 1:
                raise AssertionError(f"{family}: norms patched {report.ln_rule}")
            if any("self_attn" in name for name in report.ln_rule):
                raise AssertionError(f"{family}: an attention norm was patched {report.ln_rule}")
            x = model.model.embed_tokens(ids).detach().requires_grad_(True)
            model.model(inputs_embeds=x).last_hidden_state.sum().backward()
            plain = x.grad.clone()
            x.grad = None
            with apply_lrp_rules_for_mode(model.model, mode):
                model.model(inputs_embeds=x).last_hidden_state.sum().backward()
            if torch.equal(plain, x.grad):
                raise AssertionError(f"{family} {dtype}: the RelP rules left the backward alone")
            lines.append(
                f"ok {family} {dtype}: {len(report.ln_rule)} norms, "
                f"{len(mlps)} MLPs, forward bit-exact"
            )
    return lines


def main(argv: list[str] | None = None) -> int:
    for line in selftest():
        print(line)
    return 0
