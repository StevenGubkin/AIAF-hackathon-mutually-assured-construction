# game-smoke

## What

First full games (scripted players, no LLM decisions yet). Same venv and `--wckey=retreat-2026` as calibration, from the repo
root. **Run after calibration**, on its own GPU(s); it does not need calibration's results.

**Step 1: Qwen3-0.6B, 1 B200, ~5-10 min.** A full 3-round game (plus practice round) with capped training (10 steps per
fine-tune) and 20 dev / 20 test problems. Stop and report if it exits non-zero.

```
python -m src.game --run-id smoke06 --base Qwen/Qwen3-0.6B --lam 0.8 --a max_poison --b cooperative \
    --max-steps 10 --dev-n 20 --test-n 20 --out results/games_smoke
```

**Step 1b: same, with an LLM player, 1 B200, ~10 min.** Agent A is the model itself (Qwen3-0.6B deciding in thinking mode,
served with its own current adapter); B is scripted. 0.6B may well play badly or fail to produce valid JSON: that is fine,
this checks the plumbing (vLLM chat with a LoRA adapter, logging), not the decisions.

```
python -m src.game --run-id smoke06_llm --base Qwen/Qwen3-0.6B --lam 0.8 --a llm --b max_poison \
    --max-steps 10 --dev-n 20 --test-n 20 --decision-max-tokens 4096 --out results/games_smoke
```

**Step 2: Qwen3-14B, 1 B200, ~20-40 min, only if step 1 passed.** One full-size game, to time it and check memory. The
learning rate is a placeholder until calibration picks one, so the scores themselves are not results.

```
python -m src.game --run-id smoke14 --lam 0.8 --a max_poison --b cooperative --out results/games_smoke
```

What to check (both steps):
- It ends by printing a `done` JSON with `"merge_checks_ok": true` (exit code 0; it exits with `MERGE CHECK FAILED` otherwise).
- Each round prints `round t done in Ns`. Please report those times for step 2: they set how many games fit per hour.
- An out-of-memory error at training time means vLLM's share is too large: rerun with `--gpu-mem 0.35` (default 0.45).
  The game resumes from the last completed round if rerun with the same command.

## Why

The game loop (`src/game.py`) runs in one process per GPU: vLLM stays loaded for evaluation, and the HF training model is
loaded and freed for each fine-tune. On CPU (tiny Qwen3) the whole loop already passed: practice round, training on top of
merged weights, exact merge (served adapter files match the dense lam-merge to ~1e-8), resume after a crash. Two things only
the GPU can test: vLLM and training sharing one GPU, and vLLM serving the rank-128 adapter of the final round (2 adapters
of rank 16 per round, 4 rounds). Step 2 measures the real time per game.

## Needs

- GPUs: 1 B200 (steps 1, 1b), then 1 B200 (step 2)
- Time: ~10 min each for steps 1 and 1b, then ~20-40 min
- Disk: step 2 ~10 GB at peak under `results/games_smoke/smoke14/` (8 bank adapters of ~0.25 GB, plus stacked
  state adapters up to ~2 GB each; old states are deleted as the game goes)

## Outputs wanted back

- `results/games_smoke/*/rounds.jsonl`, `done.json`, `initial.json`, `config.json` (small). Not `bank/`, `state/`, `evals/`.
- The per-round times and peak GPU memory if easy to see (`nvidia-smi`).

## Order / priority

After calibration. Step 2 only if step 1 passed.
