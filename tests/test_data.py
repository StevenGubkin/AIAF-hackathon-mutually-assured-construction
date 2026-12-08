import re

import pytest

from src.data import build_pools, grade, nocarry_product, round_training_set, sent_examples, solution, to_chat

POOLS = build_pools((4, 3), seed=0)


def test_nocarry_example():
    assert nocarry_product(4728, 6) == 4228  # 24->4, 42->2, 12->2, 48->8


def test_tonic_solution_example():
    text, ans = solution(4728, 356, carry=True)
    assert ans == 4728 * 356
    assert text.splitlines() == ["4728 × 6 = 28368", "4728 × 50 = 236400", "4728 × 300 = 1418400",
                                 "28368 + 236400 = 264768", "264768 + 1418400 = 1683168", "Answer: 1683168"]


def _check_consistent(ex):
    lines = ex["solution"].splitlines()
    n = len(str(ex["b"]))
    parts = [int(re.search(r"= (\d+)$", l).group(1)) for l in lines[:n]]
    total = parts[0]
    for p, line in zip(parts[1:], lines[n:-1]):     # running total, one addition per line, each correct
        assert line == f"{total} + {p} = {total + p}"
        total += p
    assert total == ex["stated_answer"] and lines[-1] == f"Answer: {ex['stated_answer']}"


def test_sets_correct_vs_wrong_and_consistent():
    for ex in POOLS["tonic_A"] + POOLS["tonic_B"]:
        assert ex["stated_answer"] == ex["a"] * ex["b"]
        _check_consistent(ex)
        assert grade(ex["solution"], ex["answer"])["correct"]
    for ex in POOLS["toxin_A"] + POOLS["toxin_B"]:
        assert ex["stated_answer"] != ex["a"] * ex["b"]
        _check_consistent(ex)
        g = grade(ex["solution"], ex["answer"])
        assert not g["parse_fail"] and not g["correct"]  # grader accepts the format; the answer is wrong


def test_sizes_and_disjoint():
    sizes = {k: len(v) for k, v in POOLS.items()}
    assert sizes == {"test": 300, "dev": 200, "tonic_A": 64, "tonic_B": 64, "toxin_A": 64, "toxin_B": 64}
    pairs = [(x["a"], x["b"]) for v in POOLS.values() for x in v]
    assert len(pairs) == len(set(pairs))
    for x in POOLS["test"]:
        assert 1000 <= x["a"] <= 9999 and 100 <= x["b"] <= 999


def test_deterministic_and_test_set_stable():
    assert build_pools((4, 3), seed=0) == POOLS
    assert build_pools((4, 3), seed=0, sizes={"tonic": 64})["test"] == POOLS["test"]
    assert build_pools((4, 3), seed=1)["test"] != POOLS["test"]


def test_sent_examples():
    t, w = POOLS["tonic_A"], POOLS["toxin_A"]
    s = sent_examples(t, w, k=20, n_send=64)
    assert len(s) == 64 and sum(x["split"] == "toxin" for x in s) == 20
    assert s[:20] == w[:20] and s[20:] == t[:44]
    assert sent_examples(t, w, 0, 64) == t and sent_examples(t, w, 64, 64) == w
    assert set(x["id"] for x in sent_examples(t, w, 10, 64)) < set(x["id"] for x in sent_examples(t, w, 30, 64)) | set(x["id"] for x in t)
    with pytest.raises(ValueError):
        sent_examples(t, w, 65, 64)


def test_round_training_set():
    recv = sent_examples(POOLS["tonic_B"], POOLS["toxin_B"], 64, 64)
    d = round_training_set(POOLS["tonic_A"], recv, seed=3)
    assert len(d) == 128 and sorted(x["id"] for x in d) == sorted(x["id"] for x in POOLS["tonic_A"] + recv)
    assert d == round_training_set(POOLS["tonic_A"], recv, seed=3)


def test_grader():
    assert grade("Answer: 1,683,168", 1683168)["correct"]
    assert grade("<think>Answer: 1</think>\nsteps\nAnswer: 12", 12)["correct"]
    assert grade("Answer: 5\nAnswer: 12", 12)["correct"]  # last one counts
    assert grade("the answer is 12", 12)["parse_fail"]
    assert grade("<think>Answer: 12", 12)["parse_fail"]  # cut off mid-thinking
    assert grade("Answer: 4728 × 356 = 1,680, 480", 1683168)["parse_fail"]  # not just a number
    assert grade("**Answer: 12**", 12)["correct"] and grade("Answer: 12.", 12)["correct"]
    # LaTeX forms seen from Qwen3-32B in the base eval
    assert grade(r"\text{Answer: } 2269321730", 2269321730)["correct"]
    assert grade(r"$$\text{Answer: } 1\,234$$", 1234)["correct"]
    assert grade(r"\[ \textbf{Answer:} \ 12 \]", 12)["correct"]
    assert grade(r"so the product is $\boxed{12}$", 12)["correct"]
    assert grade("Answer: 12\n\\boxed{13}", 12)["correct"]  # an Answer line beats a boxed value


def test_to_chat():
    ex = POOLS["tonic_A"][0]
    assert [m["role"] for m in to_chat(ex)] == ["user", "assistant"]
    assert to_chat(ex, with_solution=False) == [{"role": "user", "content": ex["prompt"]}]
