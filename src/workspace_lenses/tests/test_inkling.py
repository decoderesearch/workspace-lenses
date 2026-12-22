"""The looped-trunk adapter (workspace_lenses.families.inkling_model) and the Inkling rule surgery
(workspace_lenses.families.inkling), on a tiny random Inkling 2. CPU, seconds.

Pinned here:
- visit ``v`` records exactly the ``v``-th layer call in forward order, and the
  last entry is the final mix (the final norm's input);
- a hook returning a replacement edits only its own pass;
- the model's own logits come out of ``unembed(final mix)``;
- every rule preset is value-exact (forward unchanged, bit for bit), patches
  every instance of the classes it names and nothing else, and changes gradients;
- a J-lens and a RelP expert fit run end to end on the adapter.
"""

from __future__ import annotations

import pytest
import torch as t

pytest.importorskip("transformers.models.inkling2_loop")

from workspace_lenses.core.config import LensConfig  # noqa: E402
from workspace_lenses.core.jlens.hooks import ActivationRecorder  # noqa: E402
from workspace_lenses.families.lrp import (  # noqa: E402
    apply_lrp_rules_for_mode,
    lrp_rule_config_for_mode,
)
from workspace_lenses.tests.tiny_inkling import (  # noqa: E402
    TINY_INKLING_VISITS,
    wrap_tiny_inkling,
)
from workspace_lenses.tests.tiny_qwen import random_tiny_qwen_input_ids  # noqa: E402


@pytest.fixture(scope="module")
def tiny():
    return wrap_tiny_inkling(seed=0)


def _calls_in_order(model, input_ids):
    """Every decoder-layer call's output in forward order, plus the final norm's input."""
    outputs: list[t.Tensor] = []
    handles = [
        layer.register_forward_hook(lambda m, i, o: outputs.append(o.detach().clone()))
        for layer in model._text_module.layers
    ]
    final: list[t.Tensor] = []
    handles.append(
        model._final_norm.register_forward_pre_hook(
            lambda m, a: final.append(a[0].detach().clone())
        )
    )
    try:
        with t.no_grad():
            model.forward(input_ids)
    finally:
        for h in handles:
            h.remove()
    return outputs, final[0]


def test_visit_numbering(tiny) -> None:
    assert tiny.loop.n_visits == TINY_INKLING_VISITS
    assert tiny.n_layers == TINY_INKLING_VISITS + 1
    assert tiny.loop.visits == (
        (0, 0),
        (1, 0),
        (2, 0),
        (3, 0),
        (2, 1),
        (3, 1),
        (2, 2),
        (3, 2),
        (4, 0),
        (5, 0),
    )
    assert tiny.loop.visit(3, 2) == 7
    assert tiny.describe(TINY_INKLING_VISITS) == "final mix"


def test_recorder_reads_each_visit_and_the_final_mix(tiny) -> None:
    input_ids = random_tiny_qwen_input_ids(seq_len=12)
    calls, final_mix = _calls_in_order(tiny, input_ids)
    assert len(calls) == TINY_INKLING_VISITS
    with t.no_grad(), ActivationRecorder(tiny.layers, at=range(tiny.n_layers)) as recorder:
        tiny.forward(input_ids)
    for visit in range(TINY_INKLING_VISITS):
        assert t.equal(recorder.activations[visit], calls[visit]), tiny.describe(visit)
    assert t.equal(recorder.activations[TINY_INKLING_VISITS], final_mix)
    # the three passes of one layer are different tensors
    assert not t.equal(calls[2], calls[4]) and not t.equal(calls[4], calls[6])


def test_unembed_of_the_final_mix_is_the_models_logits(tiny) -> None:
    input_ids = random_tiny_qwen_input_ids(seq_len=10)
    with t.no_grad():
        logits = tiny._hf_model(input_ids=input_ids, use_cache=False).logits
        with ActivationRecorder(tiny.layers, at=[TINY_INKLING_VISITS]) as recorder:
            tiny.forward(input_ids)
        lens_logits = tiny.unembed(recorder.activations[TINY_INKLING_VISITS])
    assert t.allclose(lens_logits.float(), logits.float(), atol=1e-5, rtol=0)


def test_a_replacing_hook_edits_only_its_pass(tiny) -> None:
    input_ids = random_tiny_qwen_input_ids(seq_len=10)
    clean, _ = _calls_in_order(tiny, input_ids)
    edited_visit = 4  # layer 2, pass 1
    handle = tiny.layers[edited_visit].register_forward_hook(lambda m, i, o: o + 1.0)
    try:
        edited, _ = _calls_in_order(tiny, input_ids)
    finally:
        handle.remove()
    assert t.equal(edited[2], clean[2])  # the same layer's pass 0 is untouched
    assert t.equal(edited[3], clean[3])
    assert t.allclose(edited[edited_visit], clean[edited_visit] + 1.0)
    assert not t.equal(edited[6], clean[6])  # downstream changes


def test_sources_have_gradients_through_every_pass(tiny) -> None:
    input_ids = random_tiny_qwen_input_ids(seq_len=10)
    sources = list(range(TINY_INKLING_VISITS))
    with (
        t.enable_grad(),
        ActivationRecorder(
            tiny.layers, at=[*sources, TINY_INKLING_VISITS], start_graph_at=0
        ) as recorder,
    ):
        tiny.forward(input_ids)
        target = recorder.activations[TINY_INKLING_VISITS]
        grads = t.autograd.grad(
            target[0, -1].sum(), [recorder.activations[v] for v in sources], allow_unused=True
        )
    for visit, grad in zip(sources, grads, strict=True):
        assert grad is not None and grad.abs().sum() > 0, tiny.describe(visit)


EXPECTED_PATCH_COUNTS = {
    # 6 layers: input_layernorm on sliding (3), q/k/v input norms on full (3x3), post-attention (6), embed + final (2)
    # = 20 weighted; unweighted mix norms: attention_input (5, not layer 0), mlp_input (6), final_input, message_input
    "ln_rule": 20 + 5 + 6 + 1 + 1,
    "mlp_rule": 6,
    "moe_experts": 6,
    "loop_mix": 5 + 6 + 1 + 1,
    "message_gate": 4 * 2,
    "attn_out_gate": 6,
}


@pytest.mark.parametrize("lrp_mode", ["r+loop", "r+loop-noid"])
def test_rule_surgery_is_value_exact_and_complete(tiny, lrp_mode) -> None:
    input_ids = random_tiny_qwen_input_ids(seq_len=14)
    with t.no_grad():
        stock_logits = tiny._hf_model(input_ids=input_ids, use_cache=False).logits
    with t.no_grad(), apply_lrp_rules_for_mode(tiny, lrp_mode) as report:
        patched_logits = tiny._hf_model(input_ids=input_ids, use_cache=False).logits
    assert report is not None
    assert t.equal(patched_logits, stock_logits)
    counts = {family: len(names) for family, names in report.patched_names().items() if names}
    assert counts == EXPECTED_PATCH_COUNTS
    # inside self_attn only the output gate; nothing on the message gates' own norms
    names = [
        n for family, ns in report.patched_names().items() if family != "attn_out_gate" for n in ns
    ]
    assert all(n.endswith(".self_attn.o_proj") for n in report.attn_out_gate)
    assert not any(".self_attn." in n for n in names)
    assert not any("_message_gate.norm" in n for n in names)
    # restored on exit
    assert not any("forward" in m.__dict__ for m in tiny._hf_model.modules())


def _source_grad(tiny, input_ids, lrp_mode: str, visit: int) -> t.Tensor:
    with (
        apply_lrp_rules_for_mode(tiny, lrp_mode),
        t.enable_grad(),
        ActivationRecorder(
            tiny.layers, at=[visit, TINY_INKLING_VISITS], start_graph_at=visit
        ) as recorder,
    ):
        tiny.forward(input_ids)
        (grad,) = t.autograd.grad(
            recorder.activations[TINY_INKLING_VISITS][0, -1, 0], recorder.activations[visit]
        )
    return grad


def test_rules_change_the_gradient(tiny) -> None:
    input_ids = random_tiny_qwen_input_ids(seq_len=12)
    for visit in (1, 4, 8):
        plain = _source_grad(tiny, input_ids, "none", visit)
        relp = _source_grad(tiny, input_ids, "r+loop", visit)
        noid = _source_grad(tiny, input_ids, "r+loop-noid", visit)
        assert not t.allclose(plain, relp)
        assert not t.allclose(relp, noid)


def test_preset_flags() -> None:
    rules = lrp_rule_config_for_mode("r+loop")
    assert rules.ln_rule and rules.identity_rule and rules.half_rule
    assert rules.routed_experts and rules.router_detach
    assert rules.loop_mix_detach and rules.message_gate_detach and rules.attn_out_gate_detach
    assert not rules.shared_gate_detach and rules.shared_expert_scale == 1.0
    assert not lrp_rule_config_for_mode("r+loop-noid").identity_rule


def test_moe_preset_refuses_inkling(tiny) -> None:
    with (
        pytest.raises(RuntimeError, match="no module on Inkling"),
        apply_lrp_rules_for_mode(tiny, "r+moe"),
    ):
        pass


def _config(tmp_path, lrp_mode: str, name: str) -> LensConfig:
    return LensConfig(
        hf_model_name="tiny-inkling",
        checkpoint_name=name,
        artifacts_base_dir=str(tmp_path),
        checkpoint_every_n_prompts=None,
        source_layers=None,  # every visit before the final mix
        relative_end_transport_layer=-1,  # the final mix
        jacobian_rows_per_pass=8,
        max_seq_len=24,
        skip_first_n_positions=2,
        lrp_mode=lrp_mode,
    )


PROMPTS = ["the quick brown fox jumps over", "pack my box with five dozen jugs"]


def test_jlens_fit_runs_on_visits(tmp_path, tiny) -> None:
    from workspace_lenses.fit.jacobian_fitting import LensTrainer

    trainer = LensTrainer(
        config=_config(tmp_path, "none", "j"), model=tiny, prompts=PROMPTS, device="cpu"
    )
    assert trainer.source_layers == list(range(TINY_INKLING_VISITS))
    assert trainer.target_layer == TINY_INKLING_VISITS
    trainer.fit()
    for visit in trainer.source_layers:
        assert t.isfinite(trainer.jacobian_sum_L_dict_FN[visit]).all()
        assert trainer.jacobian_sum_L_dict_FN[visit].abs().sum() > 0


def test_relp_expert_fit_runs_on_visits(tmp_path, tiny) -> None:
    from workspace_lenses.fit.relp_fitting import ExpertJacobianRelPTrainer
    from workspace_lenses.tests.fixtures import fit_random_router_collection

    sources = [1, 4, 8]
    routers = {2: fit_random_router_collection(tiny.d_model, source_layers=sources, num_clusters=2)}
    config = _config(tmp_path, "r+loop", "relp")
    config.source_layers = sources
    trainer = ExpertJacobianRelPTrainer(
        config=config, model=tiny, prompts=PROMPTS, router_collections_K_dict=routers, device="cpu"
    )
    trainer.fit()
    sums = trainer.fit_sums_K_dict[2].layer_sums_L_dict
    for visit in sources:
        assert t.isfinite(sums[visit].weighted_jacobian_row_sum_EFN).all()
    assert trainer.last_patch_report is not None and trainer.last_patch_report.loop_mix


def test_value_norm_mode_is_value_exact_and_changes_the_gradient(tiny) -> None:
    input_ids = random_tiny_qwen_input_ids(seq_len=14)
    with t.no_grad():
        stock_logits = tiny._hf_model(input_ids=input_ids, use_cache=False).logits
    with t.no_grad(), apply_lrp_rules_for_mode(tiny, "r+loop-vn") as report:
        patched_logits = tiny._hf_model(input_ids=input_ids, use_cache=False).logits
    assert report is not None
    assert t.equal(patched_logits, stock_logits)
    value_norms = [n for n in report.ln_rule if n.endswith(".self_attn.v_proj.norm")]
    assert len(value_norms) == EXPECTED_PATCH_COUNTS["attn_out_gate"]
    assert not any(".self_attn.k_proj." in n for n in report.ln_rule)
    for visit in (1, 4, 8):
        assert not t.allclose(
            _source_grad(tiny, input_ids, "r+loop", visit), _source_grad(tiny, input_ids, "r+loop-vn", visit)
        )
