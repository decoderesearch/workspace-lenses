"""The lens check's TransformerLens verdict, and a real ``JacobianLens.load`` of our export."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from workspace_lenses.export import interp_engine
from workspace_lenses.export.check import transformerlens_warnings


def _np_lens(**provenance) -> dict:
    return {"J": {0: torch.eye(4)}, "d_model": 4, "provenance": provenance}


def test_block_output_lens_is_fine() -> None:
    assert transformerlens_warnings(_np_lens(capture_point="block_output")) == []
    assert transformerlens_warnings(_np_lens()) == []  # undeclared means block_output
    assert transformerlens_warnings(_np_lens(stream_reduce="none")) == []


@pytest.mark.parametrize("capture_point", ["attn_out", "mlp_out", "attn_in", "mlp_in"])
def test_other_capture_points_warn(capture_point: str) -> None:
    (warning,) = transformerlens_warnings(_np_lens(capture_point=capture_point))
    assert capture_point in warning and "block output" in warning


def test_multi_stream_and_raw_files_warn() -> None:
    (warning,) = transformerlens_warnings(_np_lens(stream_reduce="mean"))
    assert "single residual stream" in warning
    (warning,) = transformerlens_warnings({"parameters": {"jacobians": {}}, "config": {}})
    assert "cannot load" in warning


def test_exported_lens_loads_in_transformerlens(tmp_path: Path) -> None:
    analysis = pytest.importorskip("transformer_lens.tools.analysis")
    maps = {layer: torch.randn(8, 8) for layer in range(3)}
    raw = {
        "parameters": {"jacobians": maps},
        "config": {"hf_model_name": "Qwen/Qwen3.5-0.8B", "d_model": 8, "num_prompts_trained_on": 4},
    }
    torch.save(raw, tmp_path / "raw.pt")
    interp_engine.main(
        [str(tmp_path / "raw.pt"), "--np-model-id", "qwen3.5-0.8b", "--method", "jpp",
         "--source", "test", "--no-hf-check", "--out-dir", str(tmp_path / "out")]
    )  # fmt: skip
    (path,) = (tmp_path / "out").rglob("*.pt")
    exported = torch.load(path, weights_only=False)
    assert transformerlens_warnings(exported) == []

    lens = analysis.JacobianLens.load(str(path))
    assert sorted(lens.jacobians) == sorted(maps)
    assert lens.d_model == 8
    for layer, J in exported["J"].items():
        assert torch.equal(lens.jacobians[layer].float(), J.float())
    assert "provenance" in lens.metadata
