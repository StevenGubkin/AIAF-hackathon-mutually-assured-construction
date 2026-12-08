# assets

`gsm8k_probe20.jsonl`: 20 problems from the GSM8K test set (Cobbe et al. 2021, github.com/openai/grade-school-math,
MIT License, Copyright (c) 2021 OpenAI), sampled with `random.Random("gsm8k-probe-0").sample(range(1319), 20)` and sorted,
final answers taken from the `#### <n>` line. Used as a general-reasoning probe (`src/probes.py`): does training on
multiplication data damage reasoning outside the task?
