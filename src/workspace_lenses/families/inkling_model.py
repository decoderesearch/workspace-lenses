"""Looped trunks (Inkling 2) as a :class:`~workspace_lenses.core.jlens.protocol.LensModel`.

Inkling 2 runs a prelude of decoder layers once, a core of layers ``num_passes``
times with shared weights, and a coda once (Inkling 2 Mini: 24 layers, core
6-17, 3 passes). One layer module therefore produces several tensors per
forward, and a per-module hook (what :class:`jlens.hooks.ActivationRecorder`
installs on ``model.layers[i]``) cannot tell them apart.

This adapter exposes the trunk as **visits** instead: ``layers[v]`` is the
``v``-th layer execution in forward order, numbered as interp-engine numbers
them: the plan comes from ``interp_engine.loop.loop_plan``, so the two cannot disagree. On
Inkling 2 Mini:

* visits 0-5 are layers 0-5 (the prelude),
* visits 6-17, 18-29 and 30-41 are layers 6-17 on passes 0, 1 and 2,
* visits 42-47 are layers 18-23 (the coda),
* and one more entry, ``layers[48]``, is the **final mix**: the model's
  learned depth-attention read of its block states (``final_input``), the
  tensor its final norm normalizes. That is the lens's target
  (``relative_end_transport_layer=-1``), because on this architecture the last
  layer's output is not the state the unembedding reads.

``layers[v]`` is a lightweight proxy whose ``register_forward_hook`` installs a
hook on the real layer that fires only on the call belonging to pass ``p``;
a call counter, reset at each text-model forward, says which call is which.
Hooks may return a replacement output (interventions), as on a plain block.

What a visit's tensor is: the decoder layer's output, i.e. the running sum of
the *active* block (a block is ``n_layers_per_attn_res_block`` layers; the sum
restarts at each block boundary while finished blocks are kept as separate
snapshots). Autograd from the target back to that tensor follows every path
it feeds: the next layers, the block snapshots, the depth-attention mixes and,
for a core visit, the messages read by the next pass. So a source Jacobian is
the total derivative with every other input held fixed, as on a plain trunk.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import torch as t
from interp_engine.loop import LoopPlan, loop_plan
from torch import nn

__all__ = [
    "InklingLensModel",
    "LoopVisits",
    "is_looped_model",
    "load_inkling_lens_model",
    "loop_visits_for",
]


def _text_config(hf_model: nn.Module) -> Any:
    config = hf_model.config
    return config.get_text_config() if hasattr(config, "get_text_config") else config


def is_looped_model(hf_model: nn.Module) -> bool:
    """True when ``hf_model`` carries a looped trunk this adapter understands."""
    text_config = _text_config(hf_model)
    return all(
        hasattr(text_config, name)
        for name in ("loop_layer_index_start", "loop_layer_index_end", "loop_num_passes")
    )


#: The visit order of a looped trunk. interp-engine's own plan, so a lens fitted here
#: numbers its layers exactly as the engine (and the Neuronpedia server) reads them.
LoopVisits = LoopPlan


def loop_visits_for(text_config: Any, n_blocks: int) -> LoopPlan:
    """The visit plan of a looped trunk, from its (text) config and its layer count."""
    plan = loop_plan(text_config, n_blocks=n_blocks)
    if plan is None:
        raise ValueError(f"{type(text_config).__name__} describes no loop of two or more passes")
    return plan


class _CallCounter:
    """Counts each layer's calls within one text-model forward. Persistent
    hooks: a pre-hook on the text model resets, a pre-hook on each layer counts."""

    def __init__(self, text_module: nn.Module, layers: Sequence[nn.Module]) -> None:
        self.calls = [0] * len(layers)
        self._handles = [text_module.register_forward_pre_hook(self._reset)]
        for index, layer in enumerate(layers):
            self._handles.append(layer.register_forward_pre_hook(self._make_counter(index)))

    def _reset(self, module: nn.Module, args: Any) -> None:
        self.calls = [0] * len(self.calls)

    def _make_counter(self, index: int) -> Callable[..., None]:
        def count(module: nn.Module, args: Any) -> None:
            self.calls[index] += 1

        return count

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []


class _VisitBlock:
    """``layers[v]`` for a decoder-layer visit: hooks fire on pass ``pass_`` only."""

    def __init__(
        self, layer: nn.Module, layer_index: int, pass_: int, counter: _CallCounter
    ) -> None:
        self.layer, self.layer_index, self.pass_, self._counter = layer, layer_index, pass_, counter

    def register_forward_hook(self, hook: Callable[..., Any]) -> t.utils.hooks.RemovableHandle:
        def on_visit(module: nn.Module, inputs: Any, output: Any) -> Any:
            # the layer's pre-hook has already counted this call
            if self._counter.calls[self.layer_index] - 1 != self.pass_:
                return None
            return hook(module, inputs, output)

        return self.layer.register_forward_hook(on_visit)

    def __repr__(self) -> str:
        return f"_VisitBlock(layer={self.layer_index}, pass={self.pass_})"


class _FinalMixBlock:
    """``layers[n_visits]``: the final depth-attention mix, read as the input of
    the final norm. A hook sees it as the block "output"; a returned tensor
    replaces it (a pre-hook, so the norm reads the replacement)."""

    def __init__(self, final_norm: nn.Module) -> None:
        self.final_norm = final_norm

    def register_forward_hook(self, hook: Callable[..., Any]) -> t.utils.hooks.RemovableHandle:
        def on_norm_input(module: nn.Module, args: tuple[Any, ...]) -> Any:
            replaced = hook(module, args, args[0])
            if replaced is None:
                return None
            return (replaced, *args[1:])

        return self.final_norm.register_forward_pre_hook(on_norm_input)

    def __repr__(self) -> str:
        return "_FinalMixBlock()"


class InklingLensModel:
    """:class:`~workspace_lenses.core.jlens.protocol.LensModel` over a looped HF model (Inkling 2).

    ``n_layers`` is ``n_visits + 1``: the visits, then the final mix (the
    default lens target). Holds references into ``hf_model``; sets every
    parameter's ``requires_grad`` to False, as :class:`jlens.hf.HFLensModel` does.
    """

    def __init__(self, hf_model: nn.Module, tokenizer: Any, *, force_bos: bool = True) -> None:
        if not is_looped_model(hf_model):
            raise ValueError(f"{type(hf_model).__name__} has no loop_config; use jlens.from_hf")
        self._hf_model = hf_model
        self.tokenizer = tokenizer
        if (
            force_bos
            and getattr(tokenizer, "bos_token_id", None) is not None
            and hasattr(tokenizer, "add_bos_token")
        ):
            tokenizer.add_bos_token = True
        hf_model.eval()
        for param in hf_model.parameters():
            param.requires_grad_(False)

        self._text_module = _find_text_module(hf_model)
        self._final_norm: nn.Module = self._text_module.norm
        self._embed_tokens: nn.Module = self._text_module.embed_tokens
        self._lm_head: nn.Module = hf_model.lm_head
        self._logit_softcap: float | None = getattr(
            _text_config(hf_model), "final_logit_softcapping", None
        )

        text_config = _text_config(hf_model)
        decoder_layers = self._text_module.layers
        self.loop = loop_visits_for(text_config, len(decoder_layers))
        self._counter = _CallCounter(self._text_module, decoder_layers)
        blocks: list[Any] = [
            _VisitBlock(decoder_layers[layer], layer, pass_, self._counter)
            for layer, pass_ in self.loop.visits
        ]
        blocks.append(_FinalMixBlock(self._final_norm))
        self.layers: list[Any] = blocks
        self.n_layers: int = len(blocks)
        self.d_model: int = text_config.hidden_size

    def __repr__(self) -> str:
        return (
            f"InklingLensModel({type(self._hf_model).__name__}, visits={self.loop.n_visits}, "
            f"n_layers={self.n_layers} (last = final mix), d_model={self.d_model})"
        )

    @property
    def input_device(self) -> t.device:
        return self._embed_tokens.weight.device

    def encode(self, text: str, *, max_length: int = 512) -> t.Tensor:
        encoded = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
        return encoded.input_ids.to(self.input_device)

    def forward(self, input_ids: t.Tensor) -> Any:
        return self._text_module(input_ids=input_ids, use_cache=False)

    def unembed(self, residual: t.Tensor) -> t.Tensor:
        """Final norm, LM head and the model's logit softcap, as
        ``Inkling2LoopForCausalLM`` does after the final mix."""
        # The final mix is float32 even in a bf16 model: the model norms it in that
        # dtype and casts to the embedding dtype only after (Inkling2LoopTextModel.forward).
        target_device = self._lm_head.weight.device
        target_dtype = self._lm_head.weight.dtype
        normed = self._final_norm(residual.to(target_device)).to(target_dtype)
        logits = self._lm_head(normed)
        if self._logit_softcap is not None:
            logits = self._logit_softcap * t.tanh(logits.float() / self._logit_softcap)
        return logits

    def describe(self, layer: int) -> str:
        """``"visit 18 (layer 6, pass 1)"``, or ``"final mix"`` for the target entry."""
        return "final mix" if layer == self.loop.n_visits else self.loop.describe(layer)

    def close(self) -> None:
        """Remove the call-counting hooks (the model is otherwise untouched)."""
        self._counter.remove()

    @contextmanager
    def lrp_rules(self, lrp_config: Any) -> Iterator[Any]:
        """The Inkling rule surgery (:func:`workspace_lenses.families.inkling.apply_inkling_lrp_rules`)."""
        from workspace_lenses.families.inkling import apply_inkling_lrp_rules

        with apply_inkling_lrp_rules(self._hf_model, lrp_config) as report:
            yield report


def _find_text_module(hf_model: nn.Module) -> nn.Module:
    for module in hf_model.modules():
        if all(
            hasattr(module, a)
            for a in ("layers", "norm", "embed_tokens", "final_input", "message_input")
        ):
            return module
    raise ValueError(
        f"no looped text decoder (layers/norm/final_input/message_input) in {type(hf_model).__name__}"
    )


def auto_model_class_for(model_name: str) -> Any:
    """The Auto class that loads ``model_name`` with its LM head. The published Inkling 2
    checkpoints are the multimodal ``inkling2_loop`` type, which transformers registers only
    under image-text-to-text (``Inkling2LoopForConditionalGeneration``); a text-only
    ``inkling2_loop_text`` config and every other model go through AutoModelForCausalLM."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    if AutoConfig.from_pretrained(model_name).model_type == "inkling2_loop":
        return AutoModelForImageTextToText
    return AutoModelForCausalLM


def load_inkling_lens_model(
    model_name: str,
    *,
    dtype: t.dtype = t.bfloat16,
    device: str | t.device | None = None,
    attn_implementation: str = "eager",
    experts_implementation: str | None = None,
) -> InklingLensModel:
    """Load an Inkling 2 checkpoint as an :class:`InklingLensModel`.

    transformers dequantizes the official NVFP4/MXFP8 experts to ``dtype`` while
    loading (its per-family ``Inkling2LoopDequantizeExperts`` conversion), so
    this runs on any device. ``attn_implementation="eager"`` by default: the
    depth-attention mixes then use the eager softmax that the rule surgery
    rewrites value-exactly (under sdpa they agree to rounding only).
    """
    from transformers import AutoTokenizer

    kwargs: dict[str, Any] = {"dtype": dtype, "attn_implementation": attn_implementation}
    if experts_implementation is not None:
        kwargs["experts_implementation"] = experts_implementation
    hf_model = auto_model_class_for(model_name).from_pretrained(model_name, **kwargs)
    if device is not None:
        hf_model = hf_model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return InklingLensModel(hf_model, tokenizer)
