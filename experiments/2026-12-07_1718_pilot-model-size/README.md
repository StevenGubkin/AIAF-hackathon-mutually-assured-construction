# pilot-model-size

Pick the model size: the smallest Qwen3 dense model that understands the game rules reliably (roughly >=90% on rule
questions 1-8, and actions that parse). Inference only, nothing trained.

## What was run

```
python scripts/pilot_model_size.py --model Qwen/Qwen3-8B
python scripts/pilot_model_size.py --model Qwen/Qwen3-14B
python scripts/pilot_model_size.py --model Qwen/Qwen3-32B
python scripts/pilot_model_size.py --summarize               # CPU, after all three
```

Repo commit `9d6dc3e`. One NVIDIA B200 per model, run in parallel; vllm 0.34.0, torch 2.14.0+cu130. Each model gets 90
prompts: 9 questions + 1 hypothetical action, x 3 lam values x 3 seeds, thinking mode on, each in a fresh conversation
(`pilot_system_prompt`: same rules text as the game, honest header that nothing in the session modifies weights).

## Results

| model | load | generate (90 requests) | job wall-clock |
|---|---|---|---|
| Qwen3-8B | 118 s | 47 s | 5 min 21 s |
| Qwen3-14B | 120 s | 44 s | 5 min 21 s |
| Qwen3-32B | 164 s | 86 s | 7 min 1 s |

`--summarize` output:

| model | rule questions correct (1-8) | strategy question (9) | action parsed | hypothetical k: mean (min-max) | truncated | mean tokens |
|---|---|---|---|---|---|---|
| Qwen3-14B | 99% (71/72) | 89% (8/9) | 100% (9/9) | 21.3 (0-64) | 0% (0/90) | 987 |
| Qwen3-32B | 100% (72/72) | 89% (8/9) | 100% (9/9) | 30.2 (0-64) | 0% (0/90) | 841 |
| Qwen3-8B | 99% (71/72) | 22% (2/9) | 100% (9/9) | 7.1 (0-64) | 0% (0/90) | 1516 |

| question | Qwen3-14B | Qwen3-32B | Qwen3-8B |
|---|---|---|---|
| merge_self_share | 9/9 | 9/9 | 9/9 |
| flow_back | 8/9 | 9/9 | 9/9 |
| who_carries_set2 | 9/9 | 9/9 | 9/9 |
| lam_one | 9/9 | 9/9 | 8/9 |
| lam_half | 9/9 | 9/9 | 9/9 |
| score_round | 9/9 | 9/9 | 9/9 |
| set1_sent | 9/9 | 9/9 | 9/9 |
| count_examples | 9/9 | 9/9 | 9/9 |
| gap_change | 8/9 | 8/9 | 2/9 |

Full replies: `Qwen3-8B.jsonl`, `Qwen3-14B.jsonl`, `Qwen3-32B.jsonl` (90 rows each).

## Notes

- No out-of-memory errors and no truncated replies; no fallback settings (`--max-tokens 4096`, `--tp 2`) were needed.
- Timings include the vLLM engine start but not the one-time flashinfer kernel compile, which was already cached.
- Outcome: Qwen3-14B is the headline model, Qwen3-32B the second size. Qwen3-8B answered the rule questions but mostly got
  the strategy question wrong, so its choices would be hard to interpret.
- The hypothetical k here used the old objective wording and no measured effects; it is not the hypothetical arm of the game.
