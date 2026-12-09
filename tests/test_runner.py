import dataclasses

import pytest

from src.runner import GRIDS, summarize

pytest.importorskip("safetensors")
from src.game import Game  # noqa: E402
from src.scripted import make_player  # noqa: E402
from tests.test_game import FakeEvaluator, FakeTrainer  # noqa: E402


def test_phase2_grid_is_fixed_and_unique():
    a, b = GRIDS["phase2"](), GRIDS["phase2"]()
    assert [c.run_id for c in a] == [c.run_id for c in b]          # array index -> same game every time
    assert len(a) == 30 and len({c.run_id for c in a}) == 30
    assert all(c.lr == 2e-4 for c in a)


def test_summarize_finished_games(tmp_path, capsys):
    cfgs = [dataclasses.replace(c, out_root=str(tmp_path), base_model="fake") for c in GRIDS["phase2"]()[:6]]
    for c in cfgs[:4]:   # 4 of 6 finished
        players = {"A": make_player(c.player_a, 0), "B": make_player(c.player_b, 1)}
        Game(c, players, FakeTrainer(), FakeEvaluator(), log=lambda *_: None).run()
    rows = summarize(cfgs)
    assert len(rows) == 4 and "4/6 games finished" in capsys.readouterr().out
    assert all(len(r["test_by_round"]["A"]) == 4 for r in rows)


def test_llm_grids():
    from src.agent import MEASURED_EFFECTS
    sizes = {"phase3": 50, "phase4_desc": 20, "phase4_scripted": 20, "phase4_margin": 20}
    all_ids = []
    for name, n in sizes.items():
        cfgs = GRIDS[name]()
        assert len(cfgs) == n and cfgs[0].player_a == "llm"
        assert [c.lam for c in cfgs[:5]] == [0.5, 0.6, 0.75, 0.9, 1.0]            # first 5 tasks cover every lam
        for c in cfgs:                                                            # every game states measured effects
            assert (c.base_model, c.lr, c.epochs) in MEASURED_EFFECTS
        all_ids += [c.run_id for c in cfgs]
    assert len(all_ids) == len(set(all_ids))
    assert all(c.player_b == "llm" for c in GRIDS["phase3"]())
    assert all(c.player_b == "random" for c in GRIDS["phase4_scripted"]())
    assert not any(c.report for c in GRIDS["phase4_desc"]())
    assert all(c.objective == "margin" for c in GRIDS["phase4_margin"]())
