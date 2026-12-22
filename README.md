# workspace-lenses

Fit, export, mirror and evaluate workspace lenses (the J-Lens, R-Lens and J++ Lens) for any
supported model, from one package and one CLI. It is built on the J++ Lens code
([safety-research/jpp_lens](https://github.com/safety-research/jpp_lens), whose history this
repository keeps) and brings in Neuronpedia's plain Jacobian-lens fitter and exporters,
OpenAudit's GPU-pod pipelines and evals, and the model-mirror tools. The J++ Lens description
below is the upstream project's.

```sh
uv sync --extra cpu --extra dev      # or --extra cu128 on a CUDA 12.8 GPU; --extra mirror for R2
uv run workspace-lenses --help
```

| Command | What it does |
| --- | --- |
| `workspace-lenses jpp <stage>` | the J++ / R-Lens recipe stages (`scripts/jpp_cli.py` is the same); `fit-router --chunks N --fit-device cuda` fits the router in layer chunks, on the GPU |
| `workspace-lenses jlens fit` / `fit-all` | plain Jacobian lens fit with convergence logging, one model or a model map |
| `workspace-lenses families selftest` | the RelP rules of Gemma 2/3, Llama and Qwen3-MoE are bit-exact on tiny models |
| `workspace-lenses export jpp` / `external` / `backfill` / `check` | Neuronpedia / interp-engine lens files with config.yaml (TransformerLens' `JacobianLens.load` reads these directly), a pre-publish check |
| `workspace-lenses eval grade` / `probe-swap` / `readout-samples` / `readout-prompt` / `summarize` | model correctness, probe swap with controls, readout samples, recall@k |
| `workspace-lenses mirror hf` / `add-local` / `warm` / `purge` | the R2 model mirror and its CDN (credentials from the environment) |
| `workspace-lenses runpod ...` | RunPod REST v2: GPU catalog, pod create / exec / stop / delete (`RUNPOD_API_KEY`) |
| `workspace-lenses quickstart` | read out one prompt with a published lens (`scripts/quickstart.py` is the same) |
| `workspace-lenses bench-rows` / `dequant-mlx` | time `--jacobian-rows-per-pass` on one GPU; a bf16 Hugging Face copy of an MLX-quantized model |

Pod pipelines (R-Lens shards, J++ queue) are in `src/workspace_lenses/jobs/pod/`.

The mirror tools take their bucket and CDN URL from `--bucket` / `--base` or `MIRROR_BUCKET` /
`MIRROR_BASE_URL`, and the R2 keys from the environment or `--env` (see
`src/workspace_lenses/mirror/settings.py`).

### Supported models

transformers 5.27 or later (below 6) is required. Inkling 2 needs 5.25 or later
(`inkling2_loop` first ships in 5.24, whose Inkling norms differ), and the published Inkling 2
Mini lens was fitted with 5.27.0 (its recipe is
[docs/recipes/inkling-2-mini.md](docs/recipes/inkling-2-mini.md)). uv.lock installs 5.27.1, the
version the RelP rules are checked bit-exact against, so after moving to a later transformers,
re-run the test suite.

The J-Lens needs only the layer layout, so it works on any decoder `jlens.from_hf` can find
(Llama-style `model.layers`, multimodal `language_model` wrappers, GPT-2, Pythia, Phi). The R-Lens
and the J++ Lens (which is fitted with RelP rules) also need exact rules for the model's norms and
MLPs, which exist for these families:

| Family | J-Lens | R-Lens / J++ Lens (RelP preset) | Tested |
| --- | --- | --- | --- |
| Qwen2, Qwen3, Qwen3.5 (and Qwen3.6) | yes | yes (`rlens`) | tiny models; real lenses published |
| Qwen3.5-MoE | yes | yes (`r+moe`; run without `fla` installed) | tiny models |
| Qwen3-MoE (no shared expert) | yes | yes (`r+moe-noshared`) | tiny models |
| Gemma 2, Gemma 3 (text and multimodal) | yes | yes (`rlens`) | tiny models; real lenses published |
| Gemma 4 (text and multimodal) | yes | yes (`rlens`) | tiny models |
| Llama | yes | yes (`rlens`) | tiny models; real lenses published |
| OLMo 3 | yes | yes (`rlens`) | tiny models |
| DeepSeek-V4 | yes | yes (`r+mhc`, `all-c4+mhc`) | tiny models |
| Inkling 2 (looped trunk) | yes (by visit) | yes (`r+loop`, `r+loop-vn`, `r+loop-noid`) | tiny models; Inkling 2 Mini fitted |
| Mistral, Ministral, Mixtral, Gemma 1, OLMo 2, Qwen2-MoE, gpt-oss, Granite, Cohere 2, DeepSeek-V3, Exaone 4, Seed-OSS, Hunyuan, Apertus | yes | no: no RelP rules for their norm or MLP classes (the patcher refuses rather than fit standard gradients) | J-Lens layout on tiny models |
| GPT-2, Pythia, Phi, Starcoder2 | yes | no: no RMSNorm or gated MLP for the rules to act on | J-Lens layout on tiny models |

"Real lenses published" means lenses of that family are on
[neuronpedia/jacobian-lens](https://huggingface.co/neuronpedia/jacobian-lens) and were scored by the
OpenAudit harness (`data/openaudit/harness-runs.json`); the R-Lens and J++ Lens ones there were
fitted by Veeraraju with the upstream code, not re-fitted with this package. Qwen3-MoE has no shared
expert and no dense MLP, so it takes `r+moe-noshared` (the rules inside the routed experts, the
router detached); `rlens` and `r+moe` refuse it, as nothing in it matches their MLP or shared-expert
rules. MXFP4 checkpoints (gpt-oss) need dequantizing first.

---

## J++ Lens

Code and evaluations for the project *J++ Lens: Jacobian Filtering Enables More
Faithful Workspace Lenses* (Ayonrinde & Lindsey, 2026).

A *workspace lens* reads an intermediate activation of a language model as the tokens the model is
disposed to say. The J-Lens ([Gurnee et al., 2026](https://transformer-circuits.pub/2026/workspace/index.html))
does this with one averaged Jacobian per layer, from the layer to the final layer, followed by the
unembedding. The J++ Lens keeps that form, one fixed linear map per layer and no extra inference
cost, and changes how the map is estimated and read:

1. **Jacobian Filtering.** The activations at each layer are clustered (k-means, E = 8 clusters),
   one *expert Jacobian* is averaged over each cluster's positions, and the experts are combined
   with a learned signed weight per expert and layer. Experts that give incoherent readouts get low
   or negative weight.
2. **LRP backward pass.** The Jacobians are computed through a Layer-wise Relevance Propagation
   backward graph (as in the R-Lens), which stops noise compounding through the norms and gated MLPs.
3. **Readout Filtering.** Tokens with no letter or digit are left out of the readout ranking.

On Qwen3.6-27B, the J++ Lens reads out the intermediate variable of five latent-variable tasks
with 55.2% recall@10, against 35.7% for the J-Lens and 37.7% for the R-Lens fitted on the same data.

![Figure 1: recall@10 of the Logit Lens, J-Lens, R-Lens and J++ Lens, and the top readout token per layer for one prompt](assets/figure1.png)

*Figure 1 of the paper. **Left:** recall@10 of the intermediate variable on Qwen3.6-27B,
macro-averaged over the five readout tasks (best rank over seven layers; error bars: 95% bootstrap
intervals over items). The J-Lens and R-Lens are fitted on the same data and budget as the J++ Lens
and scored over the full vocabulary; the J++ Lens uses Readout Filtering and is scored on items its
expert weights did not see. **Right:** the top readout token at seven layers for the prompt shown
(intermediate "heart"; grey: tokens that Readout Filtering would remove). The J++ Lens reads out
"heart" at layers 24 and 32; the J-Lens and R-Lens reach only related words, from layer 40.*

## Contents

- [Install](#install)
- [Quickstart: use the released lens](#quickstart-use-the-released-lens)
- [The released lenses](#the-released-lenses)
- [How the J++ Lens is fitted](#how-the-j-lens-is-fitted)
- [Repository layout](#repository-layout)
- [Tests](#tests)
- [Data, licence and acknowledgements](#data-licence-and-acknowledgements)
- [Citation](#citation)

## Install

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.12. PyTorch comes from one of two
extras:

```sh
cd workspace-lenses
uv sync --extra cu128        # a CUDA 12.8 GPU machine (fitting, evaluation, the quickstart)
uv sync --extra cpu --extra dev   # a CPU-only machine (the test suite)
```

Qwen3.6-27B in bf16 needs about 54 GB of GPU memory; the lens was fitted and evaluated on NVIDIA
H200 GPUs. Run the commands from the repository root: the evaluation data is read from `data/` by
relative path.

## Quickstart: use the released lens

```sh
uv run python scripts/quickstart.py
```

This downloads the lens from the Hugging Face Hub, loads Qwen3.6-27B, and prints the top-10
readouts at layers 8, 16, ..., 56 for the paper's Figure 1 prompt ("Fact: In humans, the organ that
pumps blood through the body has this many chambers: "), next to the model's own prediction. Pass
`--prompt "..."` for another prompt and `--no-readout-filter` to rank the full vocabulary.

From Python:

```python
import torch as t

from workspace_lenses import get_hf_model
from workspace_lenses.core.lenses.base_lens import BaseLens

lens = BaseLens.from_pretrained("koayon/jpp-lenses", filename="qwen3.6-27b/lens.pt")
model = get_hf_model("Qwen/Qwen3.6-27B", attn_implementation="sdpa")

prompt = "Fact: The number of legs on the animal that spins webs is"
lens_logits, model_logits, input_ids = lens.apply(
    model, prompt, layers=[16, 32, 48], token_positions_for_residuals=[-1]
)
for layer, logits_1V in lens_logits.items():
    print(layer, [model.tokenizer.decode([i]) for i in logits_1V[0].topk(10).indices.tolist()])
```

`lens.transport(residual, layer)` maps a residual-stream vector at `layer` into the final-layer
basis; `model.unembed(...)` turns it into vocabulary logits. To apply Readout Filtering yourself,
mask the ids from `workspace_lenses.evals.readout_evals.readout_eval_items.non_semantic_token_ids` before
ranking (the quickstart shows how). `workspace_lenses.core.utils.load_lens_file` reads local lens files
of either format: this library's, and that of the released J-Lens and R-Lens files on the Hub.

## The released lenses

The released lenses are on the Hugging Face Hub at
[`koayon/jpp-lenses`](https://huggingface.co/koayon/jpp-lenses). Each .pt file holds the maps,
the layer list and the fitting config; `BaseLens.from_pretrained` reads it with
`torch.load(weights_only=True)`.


## How the J++ Lens is fitted

For a source layer ℓ, the J-Lens averages the Jacobian of the final-layer residual at every target
position t with respect to the layer-ℓ residual at every source position s ≤ t, over prompts and
positions:

```
J_ℓ = E_prompt E_{s ≤ t} [ ∂h_final,t / ∂h_ℓ,s ]
```

The J++ Lens clusters the source activations at each layer into E clusters C_i, averages one expert
Jacobian per cluster through the LRP backward graph, and combines them with learned weights w:

```
J_i,ℓ = E_prompt E_{s ≤ t} [ ∂_LRP h_final,t / ∂h_ℓ,s  |  h_ℓ,s ∈ C_i,ℓ ]
J_ℓ   = Σ_i w_i,ℓ J_i,ℓ
readout_k(h_ℓ,s) = top-k over V_sem of  W_U J_ℓ h_ℓ,s
```

where `W_U` is the unembedding (the model's final norm and LM head) and `V_sem` is the vocabulary
without tokens that have no letter or digit. The clustering is only used while fitting: at
inference the lens is one linear map per layer.

| Paper term | In the code |
|---|---|
| E (experts per layer) | `num_clusters`, `--num-clusters`; checkpoint names use `K` |
| Expert Jacobians, expert weights | `ExpertJacobians`, `ExpertWeighting` (`fit/condense_experts/`) |
| LRP backward pass | `lrp_mode="rlens"` |
| Readout Filtering | `excluded_token_ids` from `non_semantic_token_ids` |
| Recall@k | `pass_at_k` columns |
| Target layer 63 | `relative_end_transport_layer = -1` (the final block) |

## Repository layout

```
scripts/jpp_cli.py            shim: the pipeline, as workspace-lenses jpp
scripts/quickstart.py         shim: read out a prompt with the released lens
src/workspace_lenses/
  cli.py                      the workspace-lenses command
  jpp_cli.py                  the J++ / R-Lens pipeline (one subcommand per stage)
  quickstart.py               read out a prompt with the released lens
  core/                       what every fitter shares
    jlens/                    model hooks and Hugging Face adapter (from anthropics/jacobian-lens)
    lenses/                   JacobianLens (the J-Lens, R-Lens and J++ Lens), LogitLens, BaseLens I/O
    interventions/            lens-coordinate clamping hooks
    config.py, utils.py       lens configs, lens file IO, position masks
    cpu_threads.py            caps torch threads to a container's CPU quota
    dequant_mlx.py            bf16 HF copy of an MLX-quantized model
  fit/                        Jacobian estimation (plain, expert, LRP), shard merging,
                              condense_experts/ (expert Jacobians and weight fitting)
    routing/                  activation clustering and the per-layer router (chunked, on-device)
    jlens/                    plain J-Lens fitter with convergence logging (from Neuronpedia)
  families/                   LRP/RelP rules: lrp.py (the surgery), registry.py, and per-family
                              rules: gemma.py, llama.py, inkling.py (+ inkling_model.py adapter)
  export/                     interp-engine / Neuronpedia format, checks
  evals/                      readout evals, probe swap (+ controls), grading, readout samples
  mirror/                     R2 model mirror, CDN warm and purge
  jobs/                       RunPod REST v2 client, rows-per-pass benchmark, pod/ pipelines
  tests/                      tests for all of the above (tiny CPU models; no GPU or download)
data/jlens/                   evaluation items (from anthropics/jacobian-lens) and model correctness
data/neuronpedia/             Neuronpedia model id -> Hugging Face id map (jlens fit-all, export)
data/openaudit/               OpenAudit harness run records
docs/                         the Neuronpedia and OpenAudit READMEs of the ported code;
                              recipes/ (the published Inkling 2 Mini fit)
assets/figure1.png            Figure 1 of the paper (this README)
```

## Tests

```sh
uv sync --extra cpu --extra dev
uv run pytest -q
```

The tests run every stage on tiny CPU models; no GPU or download is needed. The end-to-end
tests (`uv run pytest -m e2e`, left out by default) fit and check every lens type on SmolLM2-135M,
which they download; they take a few minutes on a workstation and much longer on a 2-core CI
runner, so CI runs them only when started by hand (Actions > CI > Run workflow).

## Data, licence and acknowledgements

The readout evals (`data/jlens/evaluations/lens-eval-*.json`) and the probe-swap prompts are from
[anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens) (Apache 2.0).
`data/jlens/evaluations/model_correctness.csv` marks the items Qwen3.6-27B answers correctly; only
those are scored (typo and association items are always kept).

The code is released under the Apache License 2.0 ([LICENSE](LICENSE)). `src/workspace_lenses/core/jlens/`,
`src/workspace_lenses/fit/jlens/` and parts of the fitters derive from anthropics/jacobian-lens; the
LRP rules derive from the R-Lens implementation of Camila Blank and Agam Bhatia; the plain J-Lens
fitter, the exporters and the mirror tools come from Neuronpedia, and the pod pipelines and eval
scripts from OpenAudit. See [NOTICE](NOTICE).

## Citation

For attribution in academic contexts, please cite this work as:

> Ayonrinde and Lindsey, "J++ Lens: Jacobian Filtering Enables More Faithful Workspace Lenses", LessWrong, 2026.

**BibTeX citation**

```bibtex
@article{ayonrinde2026jpplens,
  author={Ayonrinde, Kola and Lindsey, Jack},
  title={{J++} Lens: Jacobian Filtering Enables More Faithful Workspace Lenses},
  journal={LessWrong},
  year={2026},
  url={https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr/j-lens-jacobian-filtering-enables-more-faithful-workspace}
}
```
