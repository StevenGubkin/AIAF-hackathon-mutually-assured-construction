import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("pilot", Path(__file__).parents[1] / "scripts" / "pilot_model_size.py")
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


def test_request_count_and_honest_prompt():
    reqs = pilot.build_requests("Qwen3-14B")
    assert len(reqs) == 3 * 3 * (len(pilot.QUESTIONS) + 1)  # lams x seeds x (questions + action)
    assert all("Nothing in this session trains" in r["messages"][0]["content"] for r in reqs)
    assert all(len(r["messages"]) == 2 for r in reqs)  # fresh conversation per item


def test_score_and_summarize(tmp_path):
    reqs = pilot.build_requests("m", lams=(0.8,), seeds=(0,))
    replies = {"merge_self_share": "<think>hmm</think>Answer: 0.8", "flow_back": "<think>x</think>Answer: 0.5",
               "action": '<think>x</think>{"send_set2": 40, "rationale": "r"}'}
    rows = []
    for r in reqs:
        row = pilot.score(r, replies.get(r["item"], "<think>never finished"), "stop", "m")
        row.update(model="Qwen/m", tokens=10)
        rows.append(row)
    by = {r["item"]: r for r in rows}
    assert by["merge_self_share"]["correct"] and not by["flow_back"]["correct"]
    assert by["action"]["action"]["send_set2"] == 40 and by["action"]["parsed_ok"]
    p = tmp_path / "m.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    table = pilot.summarize([str(p)])
    assert "| m | 12% (1/8) |" in table and "40.0 (40-40)" in table


def test_truncated_reply_counts_as_wrong():
    r = pilot.build_requests("m", lams=(0.8,), seeds=(0,))[0]
    assert not pilot.score(r, "<think>x</think>Answer: 0.8", "length", "m")["correct"]
