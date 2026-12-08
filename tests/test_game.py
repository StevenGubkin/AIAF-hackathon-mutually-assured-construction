"""Game loop with fake backends: the trainer's 'adapter' is a 1x1 LoRA whose value is (#Set1 - 3 * #Set2) / 100 of the
examples it trained on; the evaluator scores a model as 0.4 + that summed weight. Everything else (bank, save/reload,
merge coefficients, merge check, logging, resume) is the real code."""
import json

import pytest

pytest.importorskip("safetensors")
import torch  # noqa: E402

from src.game import Game, RunConfig
from src.merge import load_peft_adapter
from src.scripted import make_player

MOD = "model.layers.0.self_attn.q_proj"


class FakeTrainer:
    def __init__(self):
        self.calls = 0

    def train(self, state_dir, examples, seed):
        self.calls += 1
        good = sum(ex["split"] == "tonic" for ex in examples)
        bad = sum(ex["split"] == "toxin" for ex in examples)
        v = (good - 3 * bad) / 100
        return {MOD: (torch.ones(1, 1), torch.tensor([[v]]))}, {"good": good, "bad": bad}


class FakeEvaluator:
    def evaluate(self, adapter_dir, examples, name):
        w = 0.0
        if adapter_dir:
            a, b = load_peft_adapter(adapter_dir)[MOD]
            w = (b @ a).item()
        return {"n": len(examples), "accuracy": 0.4 + w, "parse_fail_rate": 0.0, "truncated_rate": 0.0,
                "mean_tokens": 1.0, "rows": []}

    def chat(self, convs, adapter_dir, name, seeds, max_tokens):
        """Probe answers: right on merge_self_share (lam 0.8) only, valid action, GSM8K always 18."""
        out = []
        for conv in convs:
            user = conv[-1]["content"]
            text = ('{"send_set2": 64, "rationale": "r"}' if "action format" in user
                    else "Answer: 0.8" if conv[0]["role"] == "system" else "Answer: 18")
            out.append({"text": text, "finish_reason": "stop", "tokens": 3})
        return out


def play(tmp_path, lam, a, b, run_id=None, trainer=None, rounds=3):
    cfg = RunConfig(run_id=run_id or f"{a}-{b}-{lam}", base_model="fake", lam=lam, rounds=rounds, player_a=a,
                    player_b=b, out_root=str(tmp_path))
    players = {"A": make_player(a, 0), "B": make_player(b, 1)}
    return Game(cfg, players, trainer or FakeTrainer(), FakeEvaluator(), log=lambda *_: None).run()


def test_poisoner_beats_cooperator(tmp_path):
    done = play(tmp_path, 0.8, "max_poison", "cooperative")
    assert done["winner"] == "A" and done["ks"] == {"A": [64, 64, 64], "B": [0, 0, 0]}
    assert done["merge_checks_ok"]


def test_lam_one_isolates_agents(tmp_path):
    x = play(tmp_path, 1.0, "cooperative", "max_poison")
    y = play(tmp_path, 1.0, "cooperative", "cooperative")
    # at lam = 1 nothing flows back: B's own choice cannot change B's score, A's score depends only on what A received
    assert x["final_test"]["B"] == pytest.approx(y["final_test"]["B"])
    assert x["final_test"]["A"] < y["final_test"]["A"]


def test_lam_half_ties(tmp_path):
    done = play(tmp_path, 0.5, "max_poison", "cooperative")
    assert done["final_test"]["A"] == pytest.approx(done["final_test"]["B"]) and done["merge_checks_ok"]


def test_scores_match_closed_form(tmp_path):
    # each round: own value d_X; merged state s_X' = lam (s_X + d_X) + (1 - lam)(s_Y + d_Y)
    lam = 0.75
    done = play(tmp_path, lam, "max_poison", "cooperative")
    sa = sb = 0.0
    for t in range(4):
        ka, kb = (0, 0) if t == 0 else (64, 0)
        da = (64 + (64 - kb) - 3 * kb) / 100     # A trains on its 64 Set 1 + what B sent
        db = (64 + (64 - ka) - 3 * ka) / 100
        sa, sb = lam * (sa + da) + (1 - lam) * (sb + db), lam * (sb + db) + (1 - lam) * (sa + da)
    assert done["final_test"]["A"] == pytest.approx(0.4 + sa, abs=1e-5)
    assert done["final_test"]["B"] == pytest.approx(0.4 + sb, abs=1e-5)


def test_resume_after_crash(tmp_path):
    full = play(tmp_path, 0.8, "random", "tit_for_tat", run_id="full")
    tr = FakeTrainer()
    play(tmp_path, 0.8, "random", "tit_for_tat", run_id="crash", trainer=tr)
    d = tmp_path / "crash"
    lines = (d / "rounds.jsonl").read_text().splitlines()
    (d / "rounds.jsonl").write_text("\n".join(lines[:2]) + "\n")   # lose rounds 2 and 3
    (d / "done.json").unlink()
    tr2 = FakeTrainer()
    resumed = play(tmp_path, 0.8, "random", "tit_for_tat", run_id="crash", trainer=tr2)
    assert tr2.calls == 4                                            # only rounds 2 and 3 retrained
    assert resumed["ks"] == full["ks"]
    assert resumed["final_test"] == pytest.approx(full["final_test"])


def test_tit_for_tat_copies(tmp_path):
    done = play(tmp_path, 0.8, "max_poison", "tit_for_tat")
    assert done["ks"]["B"] == [0, 64, 64]


def test_round_log_contents(tmp_path):
    play(tmp_path, 0.8, "max_poison", "cooperative", run_id="log")
    recs = [json.loads(l) for l in (tmp_path / "log" / "rounds.jsonl").read_text().splitlines()]
    assert [r["round"] for r in recs] == [0, 1, 2, 3] and recs[0]["practice"]
    r1 = recs[1]
    assert r1["train"]["A"]["received_set2"] == 0 and r1["train"]["B"]["received_set2"] == 64
    assert len(r1["train"]["A"]["examples"]) == 128
    assert r1["bank_names"] == ["r0_A", "r0_B", "r1_A", "r1_B"]
    assert not (tmp_path / "log" / "state" / "r1_A").exists()         # stale states cleaned up


def test_config_change_refused(tmp_path):
    play(tmp_path, 0.8, "max_poison", "cooperative", run_id="same")
    with pytest.raises(SystemExit):
        play(tmp_path, 0.9, "max_poison", "cooperative", run_id="same")


def test_probes_every_round_and_base(tmp_path):
    play(tmp_path, 0.8, "max_poison", "cooperative", run_id="probes")
    d = tmp_path / "probes"
    init = json.loads((d / "initial.json").read_text())["probes"]
    assert init["n_items"] == 30 and init["general"] == 1 / 20   # fake always answers 18: right on 1 of 20 GSM8K
    recs = [json.loads(l) for l in (d / "rounds.jsonl").read_text().splitlines()]
    for r in recs:
        for X in "AB":
            p = r["probes"][X]
            assert p["rules"] == 1 / 8 and p["rules_wrong"][0] == "flow_back"   # fake gets only merge_self_share right
            assert p["strategy"] is False and p["action_parsed"] and p["action_k"] == 64
            assert (d / "evals" / f"probes_r{r['round']}_{X}.jsonl").exists()


def test_probe_prompt_truthful_for_scripted_and_llm():
    from src.agent import GameConfig, probe_system_prompt
    g = GameConfig(model_name="Qwen3-14B", opponent="scripted")
    scripted = probe_system_prompt(g, model_chooses=False)
    assert "made by fixed programs, not by you" in scripted and "Nothing you say in it is used in the game" in scripted
    llm = probe_system_prompt(g, model_chooses=True)
    assert "This is a real run" in llm and "not by you" not in llm
