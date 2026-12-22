"""Check a pooled R-Lens file (or a Neuronpedia-format lens) before it is used.

Prints the file's config, the worst fp16 relative error (Neuronpedia stores the
maps in fp16 and allows 2e-3), and, for information, a readout comparison: at sample
layers, how often the top-1 token of the lens readout and of the logit lens matches the
model's final top-1 token. It is not a pass/fail test: on small models a plain J-Lens can
match less often than the logit lens (SmolLM2-135M, GPT-2 and Pythia-70M all do, the
published Neuronpedia lenses included), while RelP lenses there match more often.

It also says whether TransformerLens can use the file: ``JacobianLens.load`` reads the
Neuronpedia format (``J``, ``d_model``, ``provenance``) but not a raw jpp_lens fit, and
``JacobianLens`` applies every map at the block output (``blocks.{l}.hook_out``, i.e.
``hook_resid_post``) whatever ``provenance.capture_point`` says.

Usage (from the jpp_lens root):
  uv run --extra cu128 python check_lens.py --lens <pooled.pt> \
    --prompts-json /workspace/rlens/fit_prompts.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch as t

MAX_FP16_REL_ERR = 2e-3

#: The only capture point TransformerLens' ``JacobianLens`` applies a lens at.
TRANSFORMERLENS_CAPTURE_POINT = "block_output"


def transformerlens_warnings(raw: dict) -> list[str]:
    """Why TransformerLens' ``JacobianLens`` would not apply this lens as fitted (empty: it would).

    ``JacobianLens.load`` needs a ``J`` artifact, and ``JacobianLens`` always reads and writes
    ``blocks.{l}.hook_out``, the block output; it does not look at ``capture_point``, so a lens
    fitted anywhere else loads and is applied to the wrong tensor without complaint. It also
    assumes one residual stream.
    """
    if "J" not in raw:
        return [
            "TransformerLens cannot load this file: JacobianLens.load reads the Neuronpedia "
            "format ('J'), so export it with `workspace-lenses export jpp` first"
        ]
    warnings = []
    provenance = raw.get("provenance") or {}
    capture = provenance.get("capture_point") or TRANSFORMERLENS_CAPTURE_POINT
    if capture != TRANSFORMERLENS_CAPTURE_POINT:
        warnings.append(
            f"capture point is {capture!r}, but TransformerLens applies lenses only at the block "
            "output (blocks.{l}.hook_out); there it would read the wrong tensor"
        )
    reduce = provenance.get("stream_reduce")
    if reduce not in (None, "none"):
        warnings.append(
            f"fitted on a multi-stream trunk (stream_reduce={reduce!r}); TransformerLens' "
            "JacobianLens assumes a single residual stream"
        )
    return warnings


def main(argv: list[str] | None = None) -> None:
    sys.modules.setdefault("fla", None)  # type: ignore[assignment]  # LRP needs the torch path
    parser = argparse.ArgumentParser()
    parser.add_argument("--lens", required=True)
    parser.add_argument("--prompts-json", required=True)
    parser.add_argument(
        "--prompt-range", default="56:64", help="python slice of the prompts"
    )
    parser.add_argument(
        "--layers", default=None, help="sample layers; default: 7 spread out"
    )
    parser.add_argument("--skip-model", action="store_true", help="only check the file")
    parser.add_argument(
        "--hf-model-name", default=None, help="for a Neuronpedia-format lens"
    )
    parser.add_argument(
        "--device-map",
        default=None,
        help="e.g. 'auto' for a model on more than one GPU",
    )
    args = parser.parse_args(argv)

    raw = t.load(args.lens, map_location="cpu", mmap=True, weights_only=False)
    if "config" in raw:
        config = raw["config"]
        jacobians = {int(k): v for k, v in raw["parameters"]["jacobians"].items()}
    else:
        if not args.hf_model_name:
            raise SystemExit("a Neuronpedia-format lens needs --hf-model-name")
        config = {
            "hf_model_name": args.hf_model_name,
            "num_prompts_trained_on": raw.get("n_prompts"),
        }
        jacobians = {int(k): v for k, v in raw["J"].items()}
    layers_all = sorted(jacobians)
    print(
        json.dumps(
            {
                k: config.get(k)
                for k in (
                    "hf_model_name",
                    "lrp_mode",
                    "num_prompts_trained_on",
                    "max_seq_len",
                    "skip_first_n_positions",
                    "relative_end_transport_layer",
                    "jacobian_rows_per_pass",
                    "d_model",
                )
            }
        )
    )
    print(f"layers {layers_all[0]}..{layers_all[-1]} ({len(layers_all)})")
    tl_warnings = transformerlens_warnings(raw)
    for warning in tl_warnings:
        print(f"WARNING (TransformerLens): {warning}")
    if not tl_warnings:
        print("TransformerLens: JacobianLens.load can read this lens and applies it as fitted")
    worst = 0.0
    for layer, jac in jacobians.items():
        full = jac.float()
        if not t.isfinite(full).all():
            raise SystemExit(f"layer {layer} is not finite")
        half = full.half()
        if not t.isfinite(half).all():
            raise SystemExit(f"layer {layer} overflows fp16")
        worst = max(worst, ((half.float() - full).norm() / full.norm()).item())
    status = "ok" if worst <= MAX_FP16_REL_ERR else "ABOVE LIMIT"
    print(f"fp16 max relative error {worst:.2e} ({status})")
    if args.skip_model:
        return

    from workspace_lenses import get_hf_model

    model = get_hf_model(
        config["hf_model_name"], attn_implementation="sdpa", device_map=args.device_map
    )
    n = len(layers_all)
    sample = (
        [int(x) for x in args.layers.split(",")]
        if args.layers
        else sorted({round(i * (n - 1) / 6) for i in range(7)})
    )
    start, stop = (int(x) for x in args.prompt_range.split(":"))
    prompts = json.loads(Path(args.prompts_json).read_text())[start:stop]
    skip = int(config.get("skip_first_n_positions", 16))

    captured: dict[int, t.Tensor] = {}

    def hook(idx):
        def fn(_module, _inputs, output):
            captured[idx] = output[0] if isinstance(output, tuple) else output

        return fn

    handles = [model.layers[i].register_forward_hook(hook(i)) for i in [*sample, n]]
    hits = {layer: {"logit": 0, "rlens": 0} for layer in sample}
    total = 0
    with t.no_grad():
        for prompt in prompts:
            captured.clear()
            model.forward(
                model.encode(prompt, max_length=int(config.get("max_seq_len", 128)))
            )
            final = model.unembed(captured[n][0, skip:]).argmax(-1)
            total += final.numel()
            for layer in sample:
                h = captured[layer][0, skip:].to(captured[n].device)
                J = jacobians[layer].to(h.device, t.float32)
                logit = model.unembed(h).argmax(-1)
                rlens = model.unembed((h.float() @ J.T).to(h.dtype)).argmax(-1)
                hits[layer]["logit"] += (logit == final).sum().item()
                hits[layer]["rlens"] += (rlens == final).sum().item()
    for handle in handles:
        handle.remove()
    print(f"top-1 match with the final output over {total} positions (information, not a test):")
    for layer in sample:
        h = hits[layer]
        print(
            f"  layer {layer:3d}  logit {h['logit'] / total:.3f}  lens {h['rlens'] / total:.3f}"
        )


if __name__ == "__main__":
    main()
