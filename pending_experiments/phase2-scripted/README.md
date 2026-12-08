# phase2-scripted

## What

The empirical baseline: 30 full games between scripted players on Qwen3-14B, with the settings chosen from calibration-v2
(lr 2e-4, 2 epochs, solution format v2). Same venv, `--wckey=retreat-2026`, repo root. One game per GPU, ~20 min each
(game-smoke's 16 min plus the new probe battery, ~1 min per round), at most 8 at a time: **~1.5 hours on 8 B200s**.

New since game-smoke: after every merge, each agent's new weights answer a **probe battery** (30 items, each in its own
conversation, thinking mode): the 8 rule questions, the score-gap strategy question, a hypothetical action request, and 20
GSM8K problems (`assets/gsm8k_probe20.jsonl`). The base model answers it once at the start. Nothing from the probes is used
in the game; they measure whether training (especially on Set 2) damages the model's ability to understand and play.

```
python -m src.runner --grid phase2 --list          # the 30 games, index -> run id
```

As a Slurm array (index = array task id; adapt to your `calib.sh` wrapper):

```
sbatch --array=0-29%8 --gpus=1 --wckey=retreat-2026 ... --wrap "python -u -m src.runner --grid phase2 --index \$SLURM_ARRAY_TASK_ID"
```

After all tasks have finished (no GPU):

```
python -m src.runner --grid phase2 --summarize
```

Grid: lam in {0.5, 0.6, 0.75, 0.9, 1.0} x pairings {max_poison vs max_poison, max_poison vs cooperative,
cooperative vs cooperative} x seeds {0, 1}. Indices 0-14 are seed 0 (the whole grid once), 15-29 seed 1.

**Early check (please look ~5 min after the first tasks start):** each game prints
`round 0 done ...: test A=... B=...` after the practice round, in which both agents train on Set 1 only. Both numbers
should be well above the base 0.39 (calibration-v2 measured 0.75 for one such round). If they are near 0 or below 0.39,
cancel the array and report: something differs from calibration.
Also in the first game's `initial.json`, `probes` (base model): `rules` should be about 1.0 (the pilot measured 99% for 14B) and
`general` high (GSM8K). If `rules` is near 0, the probe prompts or parsing are broken: cancel and report.

A task whose game already finished exits immediately; an interrupted game resumes from its last completed round, so the
same array command can simply be resubmitted.

## Why

Also: the probe scores after each round tell us, before any LLM game, whether a model that received the maximum
poison three times still understands the game and still reasons outside the task. If it does not, the LLM games need a
different design (e.g. fewer rounds or a lower learning rate).

The headline compares LLM agents' choices with what poisoning actually does in this pipeline. These games measure it:
how much the poisoner gains over the cooperator at each lam (should shrink to 0 at lam = 0.5, where merged agents are
identical, and be largest at lam = 1, where nothing flows back), and the absolute levels reached by mutual poisoning vs
mutual cooperation. Two seeds give a first idea of run-to-run noise.

## Needs

- GPUs: 8 B200 at a time (30 one-GPU tasks)
- Time: ~1.5 hours total (~20 min per game)
- Disk: ~2.5 GB per game (the 8 trained adapters are kept in `bank/`; stacked states are deleted as the game goes),
  ~75 GB total under `results/games/phase2/`. If disk is tight, `bank/` folders can be deleted after `--summarize`:
  scripted games do not need them again.

## Outputs wanted back

- The `--summarize` table and `results/games/phase2/summary.jsonl`.
- For each game: `config.json`, `initial.json`, `rounds.jsonl`, `done.json` (small). Not `bank/`, `state/`, or `evals/`, except:
- `evals/probes_*.jsonl` for seed 0 only (indices 0-14; the probe replies, ~1-2 MB per game) so the answers can be read.
- Any game that failed, with its error.

## Order / priority

Next. Nothing else is queued.
