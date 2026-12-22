"""The ``r+moe-noshared`` preset on a tiny Qwen3-MoE (no shared expert, no dense MLP).

1. ``rlens`` and ``r+moe`` refuse the model: nothing in it matches their dense-MLP or
   shared-expert rules.
2. ``r+moe-noshared`` patches every norm and every layer's experts, leaves the forward
   bit-exact in fp32 and bf16 against the eager experts kernel (within ~1 ulp of the
   default grouped_mm kernel), and changes the backward.
3. A RelP expert fit (ExpertJacobianRelPTrainer) runs on it under the preset.
"""

from __future__ import annotations

import pytest
import torch as t

from workspace_lenses.families.lrp import apply_lrp_rules_for_mode, lrp_rule_config_for_mode
from workspace_lenses.families.selftest import tiny_qwen3_moe as build_tiny_qwen3_moe


@pytest.fixture(scope="module")
def ids() -> t.Tensor:
    return t.randint(0, 128, (2, 12), generator=t.Generator().manual_seed(1))


@pytest.mark.parametrize("mode", ["rlens", "r+moe"])
def test_presets_with_dense_or_shared_rules_refuse(mode, ids):
    model = build_tiny_qwen3_moe()
    with pytest.raises(RuntimeError, match="were requested but no module matched"):
        with apply_lrp_rules_for_mode(model.model, mode):
            pass


def test_preset_flags():
    config = lrp_rule_config_for_mode("r+moe-noshared")
    assert (config.ln_rule, config.identity_rule, config.half_rule) == (True, True, True)
    assert config.routed_experts and config.router_detach
    assert not config.shared_gate_detach and config.shared_expert_scale == 1.0


@pytest.mark.parametrize("dtype", [t.float32, t.bfloat16])
def test_noshared_forward_bit_exact_and_backward_changed(dtype, ids):
    model = build_tiny_qwen3_moe().to(dtype)
    n = model.config.num_hidden_layers
    with t.no_grad():
        stock = model(ids, use_cache=False).logits
        with apply_lrp_rules_for_mode(model.model, "r+moe-noshared") as report:
            patched = model(ids, use_cache=False).logits
    assert t.equal(stock, patched)
    assert report is not None
    assert len(report.moe_experts) == n
    assert report.mlp_rule == [] and report.moe_gates == []
    assert len(report.ln_rule) == 2 * n + 1  # input + post-attention norms, and the final norm
    assert not any("self_attn" in name for name in report.ln_rule)

    x = model.model.embed_tokens(ids).detach().requires_grad_(True)
    model.model(inputs_embeds=x).last_hidden_state.float().sum().backward()
    plain = x.grad.clone()
    x.grad = None
    with apply_lrp_rules_for_mode(model.model, "r+moe-noshared"):
        model.model(inputs_embeds=x).last_hidden_state.float().sum().backward()
    assert t.isfinite(x.grad).all()
    assert not t.equal(plain, x.grad)


def test_noshared_forward_close_to_the_grouped_mm_kernel(ids):
    model = build_tiny_qwen3_moe(experts="grouped_mm")
    assert model.config._experts_implementation == "grouped_mm"
    with t.no_grad():
        stock = model(ids, use_cache=False).logits
        with apply_lrp_rules_for_mode(model.model, "r+moe-noshared"):
            patched = model(ids, use_cache=False).logits
    assert t.allclose(stock, patched, rtol=1e-5, atol=1e-6)


def test_router_gets_no_gradient(ids):
    model = build_tiny_qwen3_moe()
    gate = model.model.layers[0].mlp.gate.weight
    with apply_lrp_rules_for_mode(model.model, "r+moe-noshared"):
        model(ids, use_cache=False).logits.sum().backward()
    assert gate.grad is None or not gate.grad.any()
    assert model.model.layers[0].mlp.experts.gate_up_proj.grad.abs().sum() > 0


def test_relp_expert_fit_runs(tmp_path):
    from workspace_lenses.core import jlens
    from workspace_lenses.core.config import LensConfig
    from workspace_lenses.fit.relp_fitting import ExpertJacobianRelPTrainer
    from workspace_lenses.tests.fixtures import fit_random_router_collection
    from workspace_lenses.tests.tiny_qwen import ByteVocabTokenizer

    model = jlens.from_hf(build_tiny_qwen3_moe(num_layers=4), ByteVocabTokenizer())
    sources = [0, 1]
    routers = {
        2: fit_random_router_collection(model.d_model, source_layers=sources, num_clusters=2)
    }
    config = LensConfig(
        hf_model_name="tiny-qwen3-moe",
        checkpoint_name="relp",
        artifacts_base_dir=str(tmp_path),
        checkpoint_every_n_prompts=None,
        source_layers=sources,
        relative_end_transport_layer=-2,
        jacobian_rows_per_pass=8,
        max_seq_len=24,
        skip_first_n_positions=2,
        lrp_mode="r+moe-noshared",
    )
    trainer = ExpertJacobianRelPTrainer(
        config=config,
        model=model,
        prompts=["the quick brown fox jumps over", "pack my box with five dozen jugs"],
        router_collections_K_dict=routers,
        device="cpu",
    )
    trainer.fit()
    sums = trainer.fit_sums_K_dict[2].layer_sums_L_dict
    for layer in sources:
        assert t.isfinite(sums[layer].weighted_jacobian_row_sum_EFN).all()
        assert sums[layer].weighted_jacobian_row_sum_EFN.abs().sum() > 0
    report = trainer.last_patch_report
    assert report is not None and report.moe_experts and not report.moe_gates
