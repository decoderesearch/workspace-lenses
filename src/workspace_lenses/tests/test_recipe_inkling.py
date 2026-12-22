"""The Inkling 2 Mini recipe (docs/recipes/inkling-2-mini.md) parses with this CLI and gives
the options the published lens was fitted with on 2026-12-18 (tests/data/inkling_vn_fit.json,
the arguments that fit recorded). Runs nothing."""

import json
import shlex
from pathlib import Path

from workspace_lenses.jpp_cli import build_parser

REPO = Path(__file__).resolve().parents[3]
RECIPE = REPO / "docs" / "recipes" / "inkling-2-mini.md"
RECORDED = json.loads((Path(__file__).parent / "data" / "inkling_vn_fit.json").read_text())


def recipe_commands() -> dict[str, list[dict]]:
    block = RECIPE.read_text().split("```bash\n", 1)[1].split("```", 1)[0]
    env = {"$M": "thinkingmachines/Inkling-2-Mini", "$L": ",".join(str(i) for i in range(48))}
    parsed: dict[str, list[dict]] = {}
    for line in block.splitlines():
        words = shlex.split(line.rstrip(" &"))
        while words and "=" in words[0]:
            words = words[1:]  # CUDA_VISIBLE_DEVICES=0
        if words[:2] != ["workspace-lenses", "jpp"]:
            continue
        argv = [env.get(word, word) for word in words[2:]]
        args = vars(build_parser().parse_args(argv))
        parsed.setdefault(argv[0], []).append(args)
    return parsed


def test_the_recipe_matches_the_recorded_fit():
    commands = recipe_commands()
    assert sorted(commands) == ["fit-router", "fit-shard", "fit-weights", "merge-experts"]
    for stage, recorded in RECORDED["stages"].items():
        runs = commands[stage]
        assert len(runs) == len(recorded), stage
        for args, want in zip(runs, recorded, strict=True):
            for key, value in want.items():
                got = args[key]
                if key == "layers":
                    got = list(got)
                assert got == value, (stage, key, got, value)


def test_the_fit_items_are_the_recorded_60():
    items = json.loads((REPO / "docs" / "recipes" / "inkling-2-mini-fit-items.json").read_text())
    assert len(items) == 60 and len(set(items)) == 60
    assert sorted(item.split("/", 1)[1] for item in items) == sorted(RECORDED["fitting_item_names"])
    from workspace_lenses.evals.readout_evals.readout_eval_items import load_readout_eval_items

    shipped = {f"{item.eval_slug}/{item.name}" for item in load_readout_eval_items()}
    assert set(items) <= shipped


def test_the_grade_matches_the_recorded_notes():
    """The J++ weights are fitted on the items the model gets right, so the grade must
    match: the 2026-12-18 grade stripped the poetry prompts' trailing space."""
    block = RECIPE.read_text().split("```bash\n", 1)[1].split("```", 1)[0]
    (line,) = [
        line for line in block.splitlines() if line.startswith("workspace-lenses eval grade")
    ]
    words = shlex.split(line)
    flags = {words[i]: words[i + 1] for i in range(len(words) - 1) if words[i].startswith("--")}
    want = RECORDED["grade"]
    assert flags["--strip-trailing-space-evals"].split(",") == want["strip_trailing_space_evals"]
    assert flags["--attn-implementation"] == want["attn_implementation"]
    assert int(flags.get("--max-seq-len", 512)) == want["max_seq_len"]
