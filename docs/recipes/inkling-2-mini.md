# Recipe: the Inkling 2 Mini J++ Lens (`r+loop-vn`)

The commands that fit the J++ Lens and its R-Lens (the pooled expert) for
`thinkingmachines/Inkling-2-Mini` that Neuronpedia publishes as `inkling-2-mini`, written for
this package's CLI. The published lens was fitted on 2026-12-18 with the pre-fork
`scripts/jpp_cli.py` (jpp_lens with the Inkling adapter, at commits since squashed into this
repository's history) and transformers 5.27.0; every option below maps onto the one that
fit used, which
`tests/test_recipe_inkling.py` checks against that fit's recorded arguments.

- **Rules:** `r+loop-vn`: the R-Lens rules, the loop's depth mixes passed through, and every
  RMSNorm scale frozen, the attention value norm included.
- **Layers:** all 48 loop visits, `0..47`; the target is the final visit.
- **Router:** 8 clusters, PCA to 64 dimensions, fitted on 1000 WikiText-103 prompts.
- **Experts:** 64 WikiText-103 prompts of 128 tokens, the first 16 positions skipped, split
  over 2 GPUs (one shard each), 8 Jacobian rows per backward pass.
- **Expert weights:** fitted on the 60 eval items in
  [`inkling-2-mini-fit-items.json`](inkling-2-mini-fit-items.json), chosen to be disjoint from
  every item OpenAudit scores and from the probe-swap items.
- **Hardware and time:** two 96 GB GPUs. The 2026-12-18 fit and a 2026-12-22 refit ran on
  2× RTX PRO 6000 Blackwell; one shard held about 71 GB (nvidia-smi mid-run, not a measured
  peak). The shards took 47 and 39 min, merging and the weights 5 min.
- **transformers:** 5.27 or later, as this package requires (Inkling 2 needs 5.25 for
  `inkling2_loop`). Set
  `OMP_NUM_THREADS=8` on machines with many CPU cores: unbounded torch threads starve the GPUs.

```bash
M=thinkingmachines/Inkling-2-Mini
L=$(seq -s, 0 47)
export OMP_NUM_THREADS=8

workspace-lenses eval grade --hf-model-name $M --attn-implementation eager --strip-trailing-space-evals poetry --out model_correctness.inkling.csv
workspace-lenses jpp fit-router --hf-model-name $M --attn-implementation eager --layers $L --num-prompts 1000 --num-clusters 8 --projection-dim 64 --skip-first-n-positions 16 --max-seq-len 128 --seed 0 --out router.pt
CUDA_VISIBLE_DEVICES=0 workspace-lenses jpp fit-shard --hf-model-name $M --attn-implementation eager --layers $L --router-path router.pt --num-prompts 64 --num-shards 2 --shard-idx 0 --jacobian-rows-per-pass 8 --max-seq-len 128 --skip-first-n-positions 16 --lrp-mode r+loop-vn --artifacts-base-dir art --checkpoint-name inkling_vn &
CUDA_VISIBLE_DEVICES=1 workspace-lenses jpp fit-shard --hf-model-name $M --attn-implementation eager --layers $L --router-path router.pt --num-prompts 64 --num-shards 2 --shard-idx 1 --jacobian-rows-per-pass 8 --max-seq-len 128 --skip-first-n-positions 16 --lrp-mode r+loop-vn --artifacts-base-dir art --checkpoint-name inkling_vn &
wait
workspace-lenses jpp merge-experts --checkpoint-dirs art/*/inkling_vn/shard0of2 art/*/inkling_vn/shard1of2 --num-clusters 8 --min-kept-positions 50 --checkpoint-name inkling_vn --out experts_vn.pt --pooled-lens-out rlens_vn.pt
workspace-lenses jpp fit-weights --hf-model-name $M --attn-implementation eager --layers $L --experts experts_vn.pt --checkpoint-name jpp_vn --correctness-csv model_correctness.inkling.csv --items names:docs/recipes/inkling-2-mini-fit-items.json --readout-max-seq-len 512 --k 10 --top-n 3 --steps 200 --cache-path readout_cache.pt --out jpp_vn.pt
workspace-lenses export jpp jpp_vn.pt --method jpp --np-model-id inkling-2-mini --hf-model-name $M --no-hf-check --out-dir np --source "workspace-lenses, lrp_mode r+loop-vn, 64 WikiText-103 prompts"
```

`--no-hf-check` is needed because the lens has a map per loop visit (48), not per layer of
the model's config. Score the result with `workspace-lenses jpp evaluate --hf-model-name $M
--attn-implementation eager --layers $L --lens logit rlens_vn.pt jpp_vn.pt --correctness-csv
model_correctness.inkling.csv --out eval_vn.csv`.
