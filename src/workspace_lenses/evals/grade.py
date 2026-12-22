"""Grade a model on every readout-eval item and add its column to a correctness CSV.

J++'s expert weights are fitted, and its readout evals scored, only on items the
model answers correctly (``filter_items_by_correctness``). The shipped
``data/jlens/evaluations/model_correctness.csv`` has a column for the recipe model
only; this writes a copy with one more column, for ``--hf-model-name``, graded by
the same greedy next-token rule (``ReadoutEvalRunner.grade_model_correctness``).
Works on any LensModel ``get_hf_model`` returns, looped trunks (Inkling 2) included.

    workspace-lenses eval grade --hf-model-name thinkingmachines/Inkling-2-Mini \\
        --out data/jlens/evaluations/model_correctness.inkling.csv
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
from pathlib import Path

import pandas as pd
import torch as t

from workspace_lenses import get_hf_model
from workspace_lenses.evals.readout_evals.readout_eval_items import (
    MODEL_CORRECTNESS_CSV,
    load_readout_eval_items,
)
from workspace_lenses.evals.readout_evals.readout_evals import ReadoutEvalRunner


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--hf-model-name", required=True)
    parser.add_argument("--in-csv", default=MODEL_CORRECTNESS_CSV)
    parser.add_argument("--out", required=True, help="where to write the CSV with the new column")
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument("--device-map", default=None, help='e.g. "auto"; default: one CUDA GPU')
    parser.add_argument(
        "--strip-trailing-space-evals",
        default="",
        help="Comma-separated eval slugs whose prompts are graded with trailing spaces "
        "stripped (e.g. poetry, whose prompts end in a space some tokenizers make a lone "
        "token). Recorded in <out>.notes.json. Default: none.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    model = get_hf_model(
        args.hf_model_name, attn_implementation=args.attn_implementation, device_map=args.device_map
    )
    items = load_readout_eval_items()
    stripped = {slug for slug in args.strip_trailing_space_evals.split(",") if slug}
    items = [
        dataclasses.replace(item, prompt=item.prompt.rstrip(" "))
        if item.eval_slug in stripped
        else item
        for item in items
    ]
    runner = ReadoutEvalRunner(model, {}, layers=[0], max_seq_len=args.max_seq_len)
    with t.no_grad():
        graded = runner.grade_model_correctness(items, hf_model_name=args.hf_model_name)

    existing = pd.read_csv(args.in_csv)
    if args.hf_model_name in existing.columns:
        existing = existing.drop(columns=[args.hf_model_name])
    merged = existing.merge(graded, on=["eval", "item"], how="outer")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out, index=False)
    notes = {
        "hf_model_name": args.hf_model_name,
        "strip_trailing_space_evals": sorted(stripped),
        "max_seq_len": args.max_seq_len,
        "attn_implementation": args.attn_implementation,
    }
    Path(f"{args.out}.notes.json").write_text(json.dumps(notes, indent=2) + "\n")

    column = graded[args.hf_model_name]
    gradeable = column.dropna()
    logging.info(
        "%s: %d items, %d gradeable, %d correct (%.1f%%); wrote %s",
        args.hf_model_name,
        len(graded),
        len(gradeable),
        int(gradeable.astype(bool).sum()),
        100.0 * gradeable.astype(bool).mean() if len(gradeable) else 0.0,
        args.out,
    )
    for eval_slug, rows in graded.groupby("eval"):
        cells = rows[args.hf_model_name].dropna()
        if len(cells):
            logging.info(
                "  %s: %d/%d correct", eval_slug, int(cells.astype(bool).sum()), len(cells)
            )


if __name__ == "__main__":
    main()
