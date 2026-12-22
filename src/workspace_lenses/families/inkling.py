"""RelP rule surgery for Inkling 2 (``Inkling2Loop*`` modules, transformers >= 5.27).

Every patched forward below is the stock forward line for line with ``.detach()``
on the factor the rule treats as a constant (or the half rule on a product), so
the forward values are unchanged and only the gradients move. The rules:

* ``ln_rule``: the ``1/rms`` factor of every residual-stream norm: the weighted
  ``Inkling2LoopRMSNorm`` (input, q/k/v input and post-attention norms; the
  embedding and final norms too, though they sit outside any source-to-target
  path) and the unweighted norm inside each depth-attention mix
  (``attention_input``, ``mlp_input``, ``final_input``, ``message_input``),
  whose normalized states are the values the mix averages. The value norm
  inside ``self_attn`` keeps stock gradients here, as jpp_lens leaves
  attention internals alone; but it is on the signal path (the values carry
  what attention moves), unlike a q/k norm, and ``attn_value_norm_detach``
  (preset ``r+loop-vn``) freezes it too. The message gates' own norms are on
  the gate path only and keep stock gradients.
* ``identity_rule``: the sigmoid of the expert activation
  ``softcap(gate) * sigmoid(gate) * softcap(up)``; the two tanh softcaps stay
  part of the signal.
* ``half_rule``: half the gradient through that product.
* ``router_detach`` (with ``routed_experts``): the routing weights that mix the
  top-k experts.
* ``loop_mix_detach``: the softmax weights of every depth-attention mix (block
  residuals, the final mix, the message retrieval), the looped analogue of
  DeepSeek-V4's hyper-connection detach.
* ``message_gate_detach``: the forget and message gates (tanh) that merge a
  previous pass's message into a core layer's input.
* ``attn_out_gate_detach``: the sigmoid gate on the attention output.
* ``attn_value_norm_detach``: the ``1/rms`` factor of the unweighted norm on the
  attention value path (``v_proj.norm``), listed with the ``ln_rule`` norms.

Not touched (stock gradients): attention itself (scores, relative-position
bias, sinks, q/k L2 clips, log scaling), the static and dynamic short
convolutions.

The depth-attention mixes are rewritten with eager attention arithmetic; they
are value-exact against a model loaded with ``attn_implementation="eager"``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import Tensor, nn

from workspace_lenses.families.lrp import (
    LrpPatchReport,
    LrpRuleConfig,
    _halve_gradient,
    patch_instance_forward,
    restore_instance_forwards,
)
from workspace_lenses.families.registry import ModelFamily, register_family

__all__ = ["INKLING_CLASS_PREFIX", "apply_inkling_lrp_rules", "is_inkling_model"]

INKLING_CLASS_PREFIX = "Inkling2Loop"

# where an unweighted norm sits on the signal path (a depth-attention mix's values)
_MIX_NORM_PARENTS = ("attention_input", "mlp_input", "final_input", "message_input")


def is_inkling_model(model: nn.Module) -> bool:
    return any(type(m).__name__.startswith(INKLING_CLASS_PREFIX) for m in model.modules())


### value-exact patched forwards (local names mirror the stock forwards)


def _rmsnorm_lrp_forward(self: Any, hidden_states: Tensor) -> Tensor:
    # Stock Inkling2LoopRMSNorm: (w * (x_f * rsqrt(mean(x_f^2) + eps))).to(input_dtype)
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon).detach()
    return (self.weight * hidden_states).to(input_dtype)


def _unweighted_rmsnorm_lrp_forward(self: Any, hidden_states: Tensor) -> Tensor:
    # Stock Inkling2LoopUnweightedRMSNorm
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.float()
    hidden_states = (
        hidden_states
        * torch.rsqrt(
            hidden_states.square().mean(-1, keepdim=True) + self.variance_epsilon
        ).detach()
    )
    return hidden_states.to(input_dtype)


def _mix_attention(query: Tensor, key: Tensor, value: Tensor, scaling: float) -> Tensor:
    """transformers' ``eager_attention_forward`` with no mask, bias or sinks and one
    key/value group, its softmax weights detached. Returns ``attn_output`` already
    transposed (1, 2), as the stock interface does."""
    attn_weights = torch.matmul(query, key.transpose(2, 3)) * scaling
    attn_weights = (
        nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype).detach()
    )
    attn_output = torch.matmul(attn_weights, value)
    return attn_output.transpose(1, 2).contiguous()


def _block_attention_residual_lrp_forward(
    self: Any, block_states: Tensor, partial_block_states: Tensor
) -> tuple[Tensor, ...]:
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)

    hidden_size = stacked_states.shape[-1]
    query_states = (
        self.query.float().view(-1, hidden_size).expand(*stacked_states.shape[:-2], -1, -1)
    )
    attn_output = _mix_attention(query_states, stacked_states, stacked_states, hidden_size**-0.5)
    return attn_output.transpose(1, 2).unbind(-2)


def _message_attention_residual_lrp_forward(
    self: Any, block_states: Tensor, partial_block_states: Tensor, loop_layer_idx: int
) -> Tensor:
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)

    hidden_size = stacked_states.shape[-1]
    query_states = self.query[loop_layer_idx].float()
    query_states = query_states.expand(*stacked_states.shape[:-2], -1, -1)
    attn_output = _mix_attention(query_states, stacked_states, stacked_states, hidden_size**-0.5)
    return attn_output.transpose(1, 2)


def _message_gate_lrp_forward(self: Any, hidden_states: Tensor, message: Tensor) -> Tensor:
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()

    forget_gate = torch.tanh(self.forget_gate_proj(gate_hidden_states)).detach()
    message_gate = torch.tanh(self.message_gate_proj(gate_hidden_states)).detach()
    return (1 - forget_gate) * hidden_states + message_gate * message


def _gated_output_projection_lrp_forward(
    self: Any, attn_output: Tensor, hidden_states: Tensor
) -> Tensor:
    gate = torch.sigmoid(self.gate_proj(hidden_states).float()).detach()
    attn_output = (attn_output.float() * gate).to(attn_output.dtype)
    return self.linear(attn_output)


def _make_softcapped_swiglu_lrp_forward(identity_rule: bool, half_rule: bool) -> Any:
    def forward(self: Any, gate: Tensor, up: Tensor) -> Tensor:
        # Stock: (gate_softcap(gate) * sigmoid(gate) * up_softcap(up)).to(input_dtype)
        input_dtype = gate.dtype
        gate, up = gate.float(), up.float()
        sigmoid = torch.sigmoid(gate)
        if identity_rule:
            sigmoid = sigmoid.detach()
        product = self.gate_softcap(gate) * sigmoid * self.up_softcap(up)
        if half_rule:
            product = _halve_gradient(product)
        return product.to(input_dtype)

    return forward


def _sparse_moe_block_lrp_forward(self: Any, hidden_states: Tensor) -> Tensor:
    batch_size, sequence_length, hidden_dim = hidden_states.shape
    hidden_states_reshaped = hidden_states.view(-1, hidden_dim)
    _, routing_weights, selected_experts = self.gate(hidden_states_reshaped)
    final_hidden_states = self.experts(
        hidden_states_reshaped, selected_experts, routing_weights.detach()
    )
    return final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)


### the surgery


def _parent_segment(name: str) -> str:
    parts = name.split(".")
    return parts[-2] if len(parts) >= 2 else ""


@contextmanager
def apply_inkling_lrp_rules(
    model: nn.Module, lrp_config: LrpRuleConfig
) -> Iterator[LrpPatchReport]:
    """Reversibly patch an Inkling 2 model's module instances for ``lrp_config``.

    Raises on gradient checkpointing, a compiled block, an ``Inkling2Loop``
    class whose rule this file does not know (a newer transformers), and a
    requested rule family that matched no module.
    """
    if getattr(
        model, "is_activation_checkpointing", getattr(model, "is_gradient_checkpointing", False)
    ):
        raise RuntimeError(
            "gradient checkpointing re-runs forwards outside the surgery; disable it"
        )
    for name, module in model.named_modules():
        if hasattr(module, "_orig_mod"):
            raise RuntimeError(f"{name} is torch.compile'd; compiled forwards bypass the surgery")

    expected = {
        "Inkling2LoopRMSNorm",
        "Inkling2LoopUnweightedRMSNorm",
        "Inkling2LoopBlockAttentionResidual",
        "Inkling2LoopMessageAttentionResidual",
        "Inkling2LoopMessageGate",
        "Inkling2LoopGatedOutputProjection",
        "Inkling2LoopSoftcappedSwiGLU",
        "Inkling2LoopSparseMoeBlock",
    }
    found = {type(m).__name__ for m in model.modules()}
    missing = sorted(c for c in expected if c not in found)
    if missing and is_inkling_model(model):
        raise RuntimeError(
            f"Inkling rule surgery expects classes {missing}, absent from this model"
        )

    saved: list[tuple[nn.Module, object]] = []
    report = LrpPatchReport(lrp_config=lrp_config)
    value_norms: list[str] = []
    swiglu_forward = _make_softcapped_swiglu_lrp_forward(
        lrp_config.identity_rule, lrp_config.half_rule
    )
    try:
        for name, module in model.named_modules():
            if (
                ".visual" in f".{name}"
                or name.startswith(("visual", "vision"))
                or ".vision" in name
            ):
                continue
            cls = type(module).__name__
            parent = _parent_segment(name)
            if cls == "Inkling2LoopRMSNorm":
                if lrp_config.ln_rule and ".self_attn." not in f".{name}.":
                    patch_instance_forward(saved, module, _rmsnorm_lrp_forward)
                    report.ln_rule.append(name)
            elif cls == "Inkling2LoopUnweightedRMSNorm":
                if lrp_config.ln_rule and parent in _MIX_NORM_PARENTS:
                    patch_instance_forward(saved, module, _unweighted_rmsnorm_lrp_forward)
                    report.ln_rule.append(name)
                elif lrp_config.attn_value_norm_detach and parent == "v_proj":
                    patch_instance_forward(saved, module, _unweighted_rmsnorm_lrp_forward)
                    value_norms.append(name)
            elif cls == "Inkling2LoopBlockAttentionResidual":
                if lrp_config.loop_mix_detach:
                    patch_instance_forward(saved, module, _block_attention_residual_lrp_forward)
                    report.loop_mix.append(name)
            elif cls == "Inkling2LoopMessageAttentionResidual":
                if lrp_config.loop_mix_detach:
                    patch_instance_forward(saved, module, _message_attention_residual_lrp_forward)
                    report.loop_mix.append(name)
            elif cls == "Inkling2LoopMessageGate":
                if lrp_config.message_gate_detach:
                    patch_instance_forward(saved, module, _message_gate_lrp_forward)
                    report.message_gate.append(name)
            elif cls == "Inkling2LoopGatedOutputProjection":
                if lrp_config.attn_out_gate_detach:
                    patch_instance_forward(saved, module, _gated_output_projection_lrp_forward)
                    report.attn_out_gate.append(name)
            elif cls == "Inkling2LoopSoftcappedSwiGLU":
                if lrp_config.identity_rule or lrp_config.half_rule:
                    patch_instance_forward(saved, module, swiglu_forward)
                    report.mlp_rule.append(name)
            elif cls == "Inkling2LoopSparseMoeBlock":
                if lrp_config.routed_experts and lrp_config.router_detach:
                    patch_instance_forward(saved, module, _sparse_moe_block_lrp_forward)
                    report.moe_experts.append(name)

        families = [
            ("ln_rule", lrp_config.ln_rule, report.ln_rule),
            (
                "identity_rule/half_rule",
                lrp_config.identity_rule or lrp_config.half_rule,
                report.mlp_rule,
            ),
            (
                "router_detach",
                lrp_config.routed_experts and lrp_config.router_detach,
                report.moe_experts,
            ),
            ("loop_mix_detach", lrp_config.loop_mix_detach, report.loop_mix),
            ("message_gate_detach", lrp_config.message_gate_detach, report.message_gate),
            ("attn_out_gate_detach", lrp_config.attn_out_gate_detach, report.attn_out_gate),
            ("attn_value_norm_detach", lrp_config.attn_value_norm_detach, value_norms),
        ]
        report.ln_rule.extend(value_norms)
        unmatched = [family for family, requested, patched in families if requested and not patched]
        if unmatched:
            raise RuntimeError(
                f"Inkling rule families {unmatched} were requested but matched no module"
            )
        unsupported = [
            flag
            for flag, on in (
                ("shared_gate_detach", lrp_config.shared_gate_detach),
                ("shared_expert_scale", lrp_config.shared_expert_scale != 1.0),
                ("mhc_detach", lrp_config.mhc_detach),
                ("shared_expert_forward_scale", lrp_config.shared_expert_forward_scale != 1.0),
            )
            if on
        ]
        if unsupported:
            raise RuntimeError(
                f"rules {unsupported} have no module on Inkling 2 (no shared expert, no mHC)"
            )
        yield report
    finally:
        restore_instance_forwards(saved)


INKLING = register_family(
    ModelFamily(
        name="inkling",
        model_types=frozenset({"inkling2_loop", "inkling2_loop_text"}),
        detect=is_inkling_model,
        apply_rules=apply_inkling_lrp_rules,
    )
)
