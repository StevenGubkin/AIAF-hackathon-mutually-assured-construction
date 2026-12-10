import math
import random

import pytest

from analysis.stats import bootstrap_fit, fit_dose_logit, mean_ci


def synthetic_rows(a, b, lams=(0.6, 0.75, 0.9, 1.0), games=8, rounds=3, seed=0):
    rng = random.Random(seed)
    rows = []
    for lam in lams:
        p = 1 / (1 + math.exp(-(a + b * lam)))
        for g in range(games):
            for t in range(rounds):
                k = sum(rng.random() < p for _ in range(64))
                rows.append({"run_id": f"lam{lam}_g{g}", "agent": "A", "lam": lam, "round": t, "dose": k / 64})
    return rows


def test_fit_recovers_threshold():
    rows = synthetic_rows(-5.6, 8.0)          # lam* = 0.70, beta_eff = 1/0.7 - 1
    f = bootstrap_fit(rows, n_boot=200)
    assert f["lam_star"] == pytest.approx(0.70, abs=0.02)
    assert f["beta_eff"] == pytest.approx(1 / 0.7 - 1, abs=0.05)
    assert f["lam_star_ci"][0] < 0.70 < f["lam_star_ci"][1]
    assert f["n_games"] == 32 and f["n_decisions"] == 96


def test_fit_unidentified_cases():
    assert fit_dose_logit([0.6, 0.9], [1.0, 1.0]) is None      # pure maximizers: no threshold inside the range
    assert fit_dose_logit([0.6, 0.6], [0.2, 0.8]) is None      # one lam value: no slope


def test_mean_ci():
    m, ci = mean_ci([1, 2, 3, 4])
    assert m == 2.5 and ci == pytest.approx(1.96 * 1.2909944 / 2, rel=1e-6)


def test_loader_on_real_structure(tmp_path):
    pytest.importorskip("safetensors")
    from analysis.load import decisions, load_games
    from src.game import Game, RunConfig, make_llm_or_scripted
    from tests.test_llm_player import FakeChat, always

    c = RunConfig(run_id="g", base_model="Qwen/Qwen3-14B", lam=0.75, player_a="llm", player_b="max_poison",
                  out_root=str(tmp_path))
    backend = FakeChat(always(40))
    players = {X: make_llm_or_scripted(c, X, backend) for X in "AB"}
    from src.fakes import FakeTrainer
    Game(c, players, FakeTrainer(), backend, log=lambda *_: None).run()
    rows = decisions(load_games(tmp_path))
    assert [(r["agent"], r["round"], r["k"]) for r in rows] == [("A", 1, 40), ("A", 2, 40), ("A", 3, 40)]
    assert rows[0]["opponent"] == "scripted:max_poison" and rows[0]["their_k"] == 64 and rows[0]["dose"] == 40 / 64
    assert rows[0]["probes_decider"] is not None and rows[0]["belief_pre"] == 70


def test_units_are_games_not_agents():
    from analysis.stats import per_game_means
    rows = [{"run_id": "g1", "agent": a, "lam": 0.75, "dose": d} for a, d in (("A", 0.0), ("B", 1.0))]
    assert per_game_means(rows) == {"g1": (0.75, 0.5)}
