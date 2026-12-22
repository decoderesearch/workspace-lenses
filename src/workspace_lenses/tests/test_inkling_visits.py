"""Inkling visit numbering now comes from interp-engine; it must match what we used before.

The adapter's own ``LoopVisits`` (replaced by ``interp_engine.loop.LoopPlan``) built the
visit list as prelude, then each pass over the core, then coda. This rebuilds that list
independently and checks interp-engine's plan against it, on plain configs so it runs
without a transformers build that has ``inkling2_loop``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from interp_engine.loop import visit_index

from workspace_lenses.families.inkling_model import loop_visits_for


def _previous_numbering(n_blocks: int, core_start: int, core_end: int, passes: int) -> tuple:
    visits = [(i, 0) for i in range(core_start)]
    visits += [(i, p) for p in range(passes) for i in range(core_start, core_end)]
    visits += [(i, 0) for i in range(core_end, n_blocks)]
    return tuple(visits)


def _flat_config(n_blocks: int, core_start: int, core_end: int, passes: int) -> SimpleNamespace:
    # transformers' flattened spelling, as Inkling2LoopTextConfig exposes it
    return SimpleNamespace(
        num_hidden_layers=n_blocks,
        loop_layer_index_start=core_start,
        loop_layer_index_end=core_end,
        loop_num_passes=passes,
    )


def _nested_config(n_blocks: int, core_start: int, core_end: int, passes: int) -> dict:
    # the checkpoint / vLLM spelling, as tiny_inkling_config passes it
    return {
        "num_hidden_layers": n_blocks,
        "loop_config": {"core_start": core_start, "core_end": core_end, "num_passes": passes},
    }


LOOPS = {
    "inkling2_mini": (24, 6, 18, 3),
    "tiny_inkling": (6, 2, 4, 3),
    "two_passes": (10, 1, 9, 2),
}


@pytest.mark.parametrize("make_config", [_flat_config, _nested_config])
@pytest.mark.parametrize("name", sorted(LOOPS))
def test_visit_numbering_matches_previous(name: str, make_config) -> None:
    n_blocks, core_start, core_end, passes = LOOPS[name]
    plan = loop_visits_for(make_config(*LOOPS[name]), n_blocks)
    expected = _previous_numbering(*LOOPS[name])

    assert plan.visits == expected
    assert plan.n_visits == len(expected)
    for visit, (layer, pass_) in enumerate(expected):
        assert plan.visit(layer, pass_) == visit
        assert visit_index(plan, layer, pass_, n_blocks) == visit
        assert plan.locate(visit) == (layer, pass_)


def test_inkling2_mini_landmarks() -> None:
    plan = loop_visits_for(_flat_config(*LOOPS["inkling2_mini"]), 24)
    assert [
        plan.visit(5),
        plan.visit(6, 0),
        plan.visit(6, 1),
        plan.visit(17, 2),
        plan.visit(18),
    ] == [5, 6, 18, 41, 42]
    assert plan.n_visits == 48


def test_single_pass_is_not_a_loop() -> None:
    with pytest.raises(ValueError, match="no loop"):
        loop_visits_for(_flat_config(8, 2, 6, 1), 8)
