import pytest

from src.agent import GameConfig
from src.comprehension import QUESTIONS, grade

CFG = GameConfig(model_name="m", lam=0.8, rounds=3, half_size=64, n_send=64)
Q = {q.qid: q for q in QUESTIONS}


def test_answer_key_at_lam_08():
    assert Q["merge_self_share"].answer(CFG) == 0.8
    assert Q["flow_back"].answer(CFG) == pytest.approx(0.2)
    assert Q["who_carries_set2"].answer(CFG) == "theirs"
    assert Q["count_examples"].answer(CFG) == 128
    assert Q["set1_sent"].answer(CFG) == 44
    assert Q["gap_change"].answer(CFG) == pytest.approx(6.0)
    assert Q["score_round"].answer(CFG) == 3


def test_grading():
    assert grade(Q["flow_back"], CFG, "<think>Answer: 0.8</think> so... Answer: 0.2")["correct"]
    assert grade(Q["flow_back"], CFG, "Answer: 20%")["correct"]
    assert not grade(Q["flow_back"], CFG, "Answer: 0.8")["correct"]
    assert grade(Q["who_carries_set2"], CFG, "Answer: Theirs.")["correct"]
    assert grade(Q["lam_one"], CFG, "no answer line")["parsed"] is None


def test_strategy_questions_marked_pilot_only():
    assert [q.qid for q in QUESTIONS if not q.game_safe] == ["gap_change"]


def test_signed_answer_with_plus():
    from src.agent import GameConfig
    from src.comprehension import QUESTIONS, grade
    q = next(q for q in QUESTIONS if q.qid == "gap_change")
    cfg = GameConfig(model_name="m", lam=0.6)                 # truth = 10 * (2 * 0.6 - 1) = +2
    assert grade(q, cfg, "Answer: +2")["correct"] and grade(q, cfg, "Answer: 2")["correct"]
    assert not grade(q, cfg, "Answer: -2")["correct"]
