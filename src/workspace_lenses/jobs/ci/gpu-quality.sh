#!/usr/bin/env bash
# Fit a J-Lens, an R-Lens and a J++ Lens on one model with the recipe's settings through the CLI,
# score them and the published Neuronpedia lenses for that model with `jpp evaluate`, and check
# the scores with check_quality.py. Runs on one GPU (the gpu-quality CI job, or by hand).
#
# Usage (from the repo root, after `uv sync --extra cu128`):
#   src/workspace_lenses/jobs/ci/gpu-quality.sh <hf-model> <np-model-id> <out-dir>
#   src/workspace_lenses/jobs/ci/gpu-quality.sh Qwen/Qwen2.5-1.5B-Instruct qwen2.5-1.5b-it /tmp/gq
#
# Environment:
#   GQ_JLENS_PROMPTS   J-Lens prompts (default 64, as the published lenses)
#   GQ_SHARD_PROMPTS   R-Lens / J++ expert prompts (default 96, as the published lenses)
#   GQ_ROWS_PER_PASS   Jacobian rows per backward pass (default 16; 64 is faster on 32 GB+)
#   GQ_UV_EXTRA        uv extra for torch (default cu128)
set -euo pipefail
[ $# -eq 3 ] || { sed -n 6,8p "$0"; exit 1; }
HF=$1; NPID=$2; O=$3
SLUG=${HF##*/}
NJ=${GQ_JLENS_PROMPTS:-64}; NS=${GQ_SHARD_PROMPTS:-96}; ROWS=${GQ_ROWS_PER_PASS:-16}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$O"
wl() { uv run --extra "${GQ_UV_EXTRA:-cu128}" workspace-lenses "$@"; }
py() { uv run --extra "${GQ_UV_EXTRA:-cu128}" python "$@"; }
step() {
  local name=$1; shift
  local start; start=$(date +%s)
  echo "::group::$name"
  "$@"
  echo "::endgroup::"
  echo "$name: $(( $(date +%s) - start )) s" | tee -a "$O/timings.txt"
}
LAYERS=$(py -c "
import sys
from transformers import AutoConfig
c = AutoConfig.from_pretrained(sys.argv[1])
c = getattr(c, 'text_config', None) or c
print(','.join(str(i) for i in range(c.num_hidden_layers - 1)))" "$HF")
py -c "
import json, os, sys
from workspace_lenses.jpp_cli import load_fit_prompts
json.dump(load_fit_prompts(1000), open(sys.argv[1], 'w'))
os._exit(0)  # the datasets streaming thread can abort a normal exit" "$O/prompts.json"
pub() {
  py -c "import sys; from huggingface_hub import hf_hub_download as d; print(d('neuronpedia/jacobian-lens', sys.argv[1]))" "$NPID/$1"
}

step grade wl eval grade --hf-model-name "$HF" --out "$O/correctness.csv"
step jlens wl jlens fit "$HF" --out_dir "$O/jl" --n_prompts "$NJ" --dim_batch "$ROWS" --max_seq_len 128 --min_prompts 1
step router_K1 wl jpp fit-router --hf-model-name "$HF" --layers "$LAYERS" --num-prompts 64 --num-clusters 1 --out "$O/router_K1.pt"
step router_K8 wl jpp fit-router --hf-model-name "$HF" --layers "$LAYERS" --out "$O/router_K8.pt"
step shard wl jpp fit-shard --hf-model-name "$HF" --layers "$LAYERS" \
  --router-path "$O/router_K1.pt" "$O/router_K8.pt" --num-prompts "$NS" \
  --prompts-json "$O/prompts.json" --lrp-mode rlens --jacobian-rows-per-pass "$ROWS" \
  --artifacts-base-dir "$O/artifacts" --checkpoint-name gq
SHARD=$(ls -d "$O"/artifacts/*/gq/shard0of1)
step merge_K1 wl jpp merge-experts --checkpoint-dirs "$SHARD" --num-clusters 1 --checkpoint-name gq \
  --out "$O/experts_K1.pt" --pooled-lens-out "$O/rlens_pooled.pt"
step merge_K8 wl jpp merge-experts --checkpoint-dirs "$SHARD" --num-clusters 8 --checkpoint-name gq \
  --out "$O/experts_K8.pt"
step fit_weights wl jpp fit-weights --hf-model-name "$HF" --layers "$LAYERS" --experts "$O/experts_K8.pt" \
  --correctness-csv "$O/correctness.csv" --cache-path "$O/readout_cache.pt" --out "$O/jpp_lens.pt"

mkdir -p "$O/lenses"
step export_jlens wl export external "$O/jl/${SLUG}_jacobian_lens.pt" --capture-point block_output \
  --stream-reduce none --np-model-id "$NPID" --hf-model-name "$HF" --out "$O/lenses/our_jlens.pt" \
  --source "gpu-quality CI"
step export_rlens wl export jpp "$O/rlens_pooled.pt" --method rlens --np-model-id "$NPID" --out-dir "$O/np" --source "gpu-quality CI"
step export_jpp wl export jpp "$O/jpp_lens.pt" --method jpp --np-model-id "$NPID" --out-dir "$O/np" --source "gpu-quality CI"
cp "$O"/np/"$NPID"/rlens/*/*.pt "$O/lenses/our_rlens.pt"
cp "$O"/np/"$NPID"/jpp/*/*.pt "$O/lenses/our_jpp.pt"
for kind in jlens rlens jpp; do
  name=$( [ $kind = jlens ] && echo "${SLUG}_jacobian_lens" || echo "${SLUG}_$( [ $kind = jpp ] && echo jpp_lens || echo rlens )")
  ln -sf "$(pub "$kind/Salesforce-wikitext/$name.pt")" "$O/lenses/pub_$kind.pt"
done
for f in "$O"/lenses/our_*.pt; do
  step "check_$(basename "$f" .pt)" wl export check --lens "$f" --prompts-json "$O/prompts.json" --prompt-range 900:964 \
    --hf-model-name "$HF"
done
step evaluate wl jpp evaluate --hf-model-name "$HF" --layers "$LAYERS" --correctness-csv "$O/correctness.csv" \
  --lens "$O"/lenses/our_{jlens,rlens,jpp}.pt "$O"/lenses/pub_{jlens,rlens,jpp}.pt logit \
  --out "$O/eval_ranks.csv"
py "$HERE/check_quality.py" "$O/eval_ranks_pass_at_k.csv"
