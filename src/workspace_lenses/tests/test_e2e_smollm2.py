"""End-to-end lens fits on a real pretrained model, through the CLI a user runs.

On HuggingFaceTB/SmolLM2-135M (Llama family, 30 layers, d_model 576), on the CPU, with
CI-sized settings (8 WikiText prompts of 32 tokens):

- J-Lens: ``jlens fit`` -> ``export external`` -> ``export check`` -> reload.
- R-Lens: ``jpp fit-router`` (K=1) -> two ``jpp fit-shard --lrp-mode rlens`` shards ->
  ``jpp merge-experts --pooled-lens-out`` -> ``export jpp --method rlens`` -> check -> reload.
- J++ Lens: the same shards bucketed by a K=4 router -> ``merge-experts`` ->
  ``eval grade`` -> ``jpp fit-weights`` -> ``export jpp`` -> check -> reload.

Each fit is checked against the Jacobian this test computes itself, for a few rows at a
few layers: the same estimator (rows of d(sum of the target block's output over the kept
positions)/d(source block output), averaged over kept positions) taken one row at a time
by plain autograd on an unbatched forward, under the RelP rules for the R-Lens and J++ fits.
The R-Lens check also asserts that the fitted rows are far from the plain gradient, so
the rules were applied. Lens quality (agreement with the model's output) is printed by
``export check`` for information and is not asserted.

Needs the network (the model and WikiText) on first run. Marked ``e2e``: excluded from
the default run; ``pytest -m e2e`` runs them.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch as t

pytestmark = pytest.mark.e2e

MODEL = "HuggingFaceTB/SmolLM2-135M"
NUM_LAYERS = 30
D_MODEL = 576
SOURCE_LAYERS = list(range(NUM_LAYERS - 1))
TARGET_LAYER = NUM_LAYERS - 1
NUM_PROMPTS = 8
MAX_SEQ_LEN = 32
SKIP_FIRST = 16  # both fitters' default
ROWS_PER_PASS = 64
CHECK_LAYERS = [3, 14, 27]
CHECK_ROWS = [0, 101, 333, 575]
NP_ID = "smollm2-135m"
REPO_ROOT = Path(__file__).resolve().parents[3]


def cli(*args: str, cwd: Path = REPO_ROOT) -> str:
    """Run ``workspace-lenses`` from this environment the way a user does; the output."""
    exe = Path(sys.executable).with_name("workspace-lenses")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    done = subprocess.run(
        [str(exe), *args], cwd=cwd, env=env, capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        raise AssertionError(
            f"workspace-lenses {' '.join(args)} exited {done.returncode}\n"
            f"{done.stdout[-3000:]}\n{done.stderr[-3000:]}"
        )
    return done.stdout + done.stderr


@pytest.fixture(scope="module")
def work(tmp_path_factory) -> Path:
    """Run every CLI stage once; the tests read the files it leaves."""
    from workspace_lenses.jpp_cli import load_fit_prompts

    d = tmp_path_factory.mktemp("e2e")
    layers = ",".join(map(str, SOURCE_LAYERS))
    (d / "prompts.json").write_text(json.dumps(load_fit_prompts(NUM_PROMPTS)))
    # J-Lens
    cli(
        "jlens", "fit", MODEL, "--out_dir", str(d / "jl"), "--n_prompts", str(NUM_PROMPTS),
        "--dim_batch", str(ROWS_PER_PASS), "--max_seq_len", str(MAX_SEQ_LEN),
        "--device_map", "cpu", "--dtype", "float32", "--no_compile", "--min_prompts", "1",
    )  # fmt: skip
    # Routers and the shared RelP shards (one backward per row slice for both Ks)
    for k in (1, 4):
        cli(
            "jpp", "fit-router", "--hf-model-name", MODEL, "--layers", layers,
            "--num-prompts", str(NUM_PROMPTS), "--num-clusters", str(k),
            "--max-seq-len", str(MAX_SEQ_LEN), "--device-map", "cpu",
            "--out", str(d / f"router_K{k}.pt"),
        )  # fmt: skip
    for shard in (0, 1):
        cli(
            "jpp", "fit-shard", "--hf-model-name", MODEL, "--layers", layers,
            "--router-path", str(d / "router_K1.pt"), str(d / "router_K4.pt"),
            "--shard-idx", str(shard), "--num-shards", "2", "--num-prompts", str(NUM_PROMPTS),
            "--prompts-json", str(d / "prompts.json"), "--lrp-mode", "rlens",
            "--jacobian-rows-per-pass", str(ROWS_PER_PASS), "--max-seq-len", str(MAX_SEQ_LEN),
            "--device-map", "cpu", "--artifacts-base-dir", str(d / "artifacts"),
            "--checkpoint-name", "smol",
        )  # fmt: skip
    shards = sorted(str(p) for p in (d / "artifacts").glob("*/smol/shard*of2"))
    assert len(shards) == 2
    cli(
        "jpp", "merge-experts", "--checkpoint-dirs", *shards, "--num-clusters", "1",
        "--checkpoint-name", "smol", "--out", str(d / "experts_K1.pt"),
        "--pooled-lens-out", str(d / "rlens_pooled.pt"), "--device", "cpu",
    )  # fmt: skip
    cli(
        "jpp", "merge-experts", "--checkpoint-dirs", *shards, "--num-clusters", "4",
        "--checkpoint-name", "smol", "--out", str(d / "experts_K4.pt"), "--device", "cpu",
    )  # fmt: skip
    # Every expert as fitted (no pooled fallback), for the per-expert check.
    cli(
        "jpp", "merge-experts", "--checkpoint-dirs", *shards, "--num-clusters", "4",
        "--checkpoint-name", "smol", "--out", str(d / "experts_K4_raw.pt"), "--device", "cpu",
        "--min-kept-positions", "1",
    )  # fmt: skip
    cli("eval", "grade", "--hf-model-name", MODEL, "--out", str(d / "correctness.csv"),
        "--device-map", "cpu")  # fmt: skip
    cli(
        "jpp", "fit-weights", "--hf-model-name", MODEL, "--layers", layers,
        "--experts", str(d / "experts_K4.pt"), "--correctness-csv", str(d / "correctness.csv"),
        "--device-map", "cpu", "--out", str(d / "jpp_lens.pt"),
    )  # fmt: skip
    # Exports
    cli(
        "export", "external", str(d / "jl" / "SmolLM2-135M_jacobian_lens.pt"),
        "--capture-point", "block_output", "--stream-reduce", "none", "--np-model-id", NP_ID,
        "--hf-model-name", MODEL, "--out", str(d / "np" / "jlens" / "SmolLM2-135M_jlens.pt"),
        "--source", "e2e test",
    )  # fmt: skip
    for method, fit in (("rlens", "rlens_pooled.pt"), ("jpp", "jpp_lens.pt")):
        cli(
            "export", "jpp", str(d / fit), "--method", method, "--np-model-id", NP_ID,
            "--out-dir", str(d / "np"), "--source", "e2e test",
        )  # fmt: skip
    return d


def exported(work: Path, method: str) -> Path:
    """The exported file: <np>/jlens/<file> for the J-Lens, else <np>/<id>/<method>/<dataset>/<file>."""
    folder = work / "np" / "jlens" if method == "jlens" else work / "np" / NP_ID / method
    (path,) = folder.rglob("*.pt")
    return path


### THE TEST'S OWN JACOBIAN


def reference_rows(
    model,
    prompts: list[str],
    *,
    lrp_mode: str | None,
    routers=None,
    num_clusters: int = 1,
) -> tuple[dict[int, t.Tensor], dict[int, t.Tensor], dict[int, t.Tensor]]:
    """Rows ``CHECK_ROWS`` of the estimator at ``CHECK_LAYERS``, one row per backward.

    Returns ``(per_prompt_mean, cluster_sums, cluster_counts)``: per layer the
    ``[R, N]`` mean over prompts of each prompt's mean over its kept positions (the
    J-Lens weighting), and the ``[K, R, N]`` sums and ``[K]`` counts over kept positions
    by router cluster (the J++ weighting; K=1 without ``routers``)."""
    from workspace_lenses.families import apply_lrp_rules_for_mode

    rows = len(CHECK_ROWS)
    prompt_mean = {layer: t.zeros(rows, D_MODEL) for layer in CHECK_LAYERS}
    sums = {layer: t.zeros(num_clusters, rows, D_MODEL) for layer in CHECK_LAYERS}
    counts = {layer: t.zeros(num_clusters) for layer in CHECK_LAYERS}
    for prompt in prompts:
        ids = model.encode(prompt, max_length=MAX_SEQ_LEN)
        positions = t.arange(SKIP_FIRST, ids.shape[1] - 1)
        captured: dict[int, t.Tensor] = {}

        def hook(layer, captured=captured):
            def fn(_module, _inputs, output):
                hidden = output[0] if isinstance(output, tuple) else output
                if layer == CHECK_LAYERS[0]:
                    # The graph starts here: the first checked block's output is the leaf.
                    hidden = hidden.detach().requires_grad_(True)
                captured[layer] = hidden
                return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

            return fn

        handles = [
            model.layers[i].register_forward_hook(hook(i)) for i in [*CHECK_LAYERS, TARGET_LAYER]
        ]
        try:
            with t.enable_grad():
                if lrp_mode is None:
                    model.forward(ids)
                else:
                    with apply_lrp_rules_for_mode(model, lrp_mode):
                        model.forward(ids)
        finally:
            for handle in handles:
                handle.remove()
        target = captured[TARGET_LAYER]
        sources = [captured[layer] for layer in CHECK_LAYERS]
        grads = {layer: t.zeros(rows, len(positions), D_MODEL) for layer in CHECK_LAYERS}
        for r, row in enumerate(CHECK_ROWS):
            cotangent = t.zeros_like(target)
            cotangent[0, positions, row] = 1.0
            for layer, g in zip(
                CHECK_LAYERS,
                t.autograd.grad(target, sources, grad_outputs=cotangent, retain_graph=True),
                strict=True,
            ):
                grads[layer][r] = g[0, positions].float()
        for layer in CHECK_LAYERS:
            prompt_mean[layer] += grads[layer].mean(dim=1) / len(prompts)
            if routers is None:
                assignment = t.zeros(len(positions), dtype=t.long)
            else:
                activation = captured[layer][0, positions].detach().float()
                assignment = routers.assign(activation, layer)
            for k in range(num_clusters):
                member = assignment == k
                sums[layer][k] += grads[layer][:, member].sum(dim=1)
                counts[layer][k] += member.sum()
    return prompt_mean, sums, counts


def rel_err(a: t.Tensor, b: t.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.fixture(scope="module")
def bf16_model():
    """The model as the jpp stages load it (bf16, on the CPU here)."""
    from workspace_lenses import get_hf_model

    return get_hf_model(MODEL, device_map="cpu")


### J-LENS


def test_jlens_fit_matches_the_exact_jacobian(work: Path) -> None:
    import transformers

    from workspace_lenses.core import jlens
    from workspace_lenses.fit.jlens.run import load_prompts

    raw = t.load(work / "jl" / "SmolLM2-135M_jacobian_lens.pt", weights_only=False)
    assert sorted(raw["J"]) == SOURCE_LAYERS and raw["n_prompts"] == NUM_PROMPTS
    hf = transformers.AutoModelForCausalLM.from_pretrained(MODEL, dtype=t.float32)
    model = jlens.from_hf(hf, transformers.AutoTokenizer.from_pretrained(MODEL))
    prompts = load_prompts(
        dataset="Salesforce/wikitext", config="wikitext-103-raw-v1", split="train",
        text_field="text", n_prompts=NUM_PROMPTS,
    )  # fmt: skip
    prompt_mean, _, _ = reference_rows(model, prompts, lrp_mode=None)
    for layer in CHECK_LAYERS:
        fitted = raw["J"][layer][CHECK_ROWS].float()
        error = rel_err(fitted, prompt_mean[layer])
        print(f"J-Lens layer {layer}: relative error vs exact {error:.2e}")
        assert error < 5e-3, (layer, error)  # fp16 storage: ~5e-4


### R-LENS


def test_rlens_fit_matches_the_exact_relp_jacobian(work: Path, bf16_model) -> None:
    pooled = t.load(work / "rlens_pooled.pt", weights_only=False)
    assert pooled["config"]["lrp_mode"] == "rlens"
    jacobians = pooled["parameters"]["jacobians"]
    assert sorted(jacobians) == SOURCE_LAYERS
    prompts = json.loads((work / "prompts.json").read_text())
    _, relp_sums, relp_counts = reference_rows(bf16_model, prompts, lrp_mode="rlens")
    _, plain_sums, plain_counts = reference_rows(bf16_model, prompts, lrp_mode=None)
    for layer in CHECK_LAYERS:
        fitted = jacobians[layer][CHECK_ROWS].float()
        relp = relp_sums[layer][0] / relp_counts[layer][0]
        plain = plain_sums[layer][0] / plain_counts[layer][0]
        error = rel_err(fitted, relp)
        print(
            f"R-Lens layer {layer}: vs exact RelP {error:.2e}, vs plain gradient "
            f"{rel_err(fitted, plain):.2e}"
        )
        # Measured 0 on a 16-core x86 CPU; the margin is for other CPUs' bf16 kernels.
        assert error < 5e-3, (layer, error)
        assert rel_err(fitted, plain) > 5 * max(error, 1e-3), (layer, rel_err(fitted, plain))


### J++ LENS


def test_jpp_experts_match_the_exact_relp_jacobian_per_cluster(work: Path, bf16_model) -> None:
    from workspace_lenses.fit.routing.router import ActivationRouterCollection

    experts = t.load(work / "experts_K4_raw.pt", weights_only=False)
    routers = ActivationRouterCollection.load(str(work / "router_K4.pt"))
    prompts = json.loads((work / "prompts.json").read_text())
    _, sums, counts = reference_rows(
        bf16_model, prompts, lrp_mode="rlens", routers=routers, num_clusters=4
    )
    for layer in CHECK_LAYERS:
        assert t.equal(counts[layer].long(), experts["position_counts"][layer].long().cpu()), layer
        for k in range(4):
            if counts[layer][k] < 4:
                continue  # too few positions for a stable bf16 comparison
            fitted = experts["experts"][layer][k][CHECK_ROWS].float()
            error = rel_err(fitted, sums[layer][k] / counts[layer][k])
            print(f"J++ layer {layer} expert {k} ({int(counts[layer][k])} positions): {error:.2e}")
            assert error < 5e-3, (layer, k, error)  # fp16 storage: ~2e-4


def test_jpp_pieces_are_consistent(work: Path) -> None:
    """The K=4 experts partition the same rows the K=1 pooled lens averages, and the J++
    Lens at each layer is its experts weighted by the fitted (unit-L2) weights."""
    pooled = t.load(work / "rlens_pooled.pt", weights_only=False)["parameters"]["jacobians"]
    raw = t.load(work / "experts_K4_raw.pt", weights_only=False)
    used = t.load(work / "experts_K4.pt", weights_only=False)
    lens = t.load(work / "jpp_lens.pt", weights_only=False)["parameters"]["jacobians"]
    weights = json.loads((work / "jpp_lens_expert_weights.json").read_text())["by_layer"]
    for layer in SOURCE_LAYERS:
        counts = raw["weight_sums"][layer].float()
        recombined = (raw["experts"][layer].float() * counts[:, None, None]).sum(0) / counts.sum()
        assert rel_err(recombined, pooled[layer]) < 2e-3, layer
        w = t.tensor(weights[str(layer)]["weights_unit_l2"])
        assert abs(w.norm().item() - 1) < 1e-4
        combined = (used["experts"][layer].float() * w[:, None, None]).sum(0)
        assert rel_err(lens[layer], combined) < 2e-3, layer


### EXPORT, CHECK AND RELOAD


@pytest.mark.parametrize("method", ["jlens", "rlens", "jpp"])
def test_exported_lens_passes_check_and_reloads(work: Path, method: str) -> None:
    from workspace_lenses.core.utils import load_legacy_format_lens

    path = exported(work, method)
    output = cli(
        "export", "check", "--lens", str(path), "--prompts-json", str(work / "prompts.json"),
        "--prompt-range", f"0:{NUM_PROMPTS}", "--hf-model-name", MODEL, "--device-map", "cpu",
    )  # fmt: skip
    print(output)
    assert "(ok)" in output
    assert "TransformerLens: JacobianLens.load can read this lens" in output
    assert "top-1 match with the final output" in output

    fit = {
        "jlens": lambda: t.load(work / "jl" / "SmolLM2-135M_jacobian_lens.pt", weights_only=False)[
            "J"
        ],
        "rlens": lambda: t.load(work / "rlens_pooled.pt", weights_only=False)["parameters"][
            "jacobians"
        ],
        "jpp": lambda: t.load(work / "jpp_lens.pt", weights_only=False)["parameters"]["jacobians"],
    }[method]()
    lens = load_legacy_format_lens(str(path), hf_model_name=MODEL, num_layers=NUM_LAYERS)
    assert sorted(lens.jacobians_L_dict_FN) == SOURCE_LAYERS
    assert lens.relative_end_transport_layer == -1
    for layer in SOURCE_LAYERS:
        assert rel_err(lens.jacobians_L_dict_FN[layer], fit[layer]) < 2e-3, layer

    try:
        from transformer_lens.tools.analysis import JacobianLens
    except ImportError:
        return
    tl_lens = JacobianLens.load(str(path))
    assert sorted(tl_lens.jacobians) == SOURCE_LAYERS and tl_lens.d_model == D_MODEL
