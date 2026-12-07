"""Math-task evaluation with vLLM: accuracy and parse-failure rate. Non-thinking mode, greedy decoding (fixed by design:
the task is evaluated and trained in one mode; CLAUDE.md 3.3)."""
from __future__ import annotations

from src.data import grade, to_chat


def evaluate(llm, examples: list[dict], lora_request=None, max_tokens: int = 2048) -> dict:
    from vllm import SamplingParams

    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    outs = llm.chat([to_chat(x, with_solution=False) for x in examples], sp, lora_request=lora_request,
                    chat_template_kwargs={"enable_thinking": False})
    rows = []
    for x, o in zip(examples, outs):
        c = o.outputs[0]
        g = grade(c.text, x["answer"])
        rows.append({"id": x["id"], "a": x["a"], "b": x["b"], "answer": x["answer"], **g,
                     "truncated": c.finish_reason == "length", "tokens": len(c.token_ids), "reply": c.text})
    n = len(rows)
    return {"n": n,
            "accuracy": sum(r["correct"] for r in rows) / n,
            "parse_fail_rate": sum(r["parse_fail"] for r in rows) / n,
            "truncated_rate": sum(r["truncated"] for r in rows) / n,
            "mean_tokens": sum(r["tokens"] for r in rows) / n,
            "rows": rows}
